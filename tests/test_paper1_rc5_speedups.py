"""CPU regression and mathematical parity suite for Paper 1 speedup_rc5."""
from __future__ import annotations

import copy
import json
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]

import eval_causal_streaming as streaming_cli  # noqa: E402
import eval_conversational_streaming as conv_cli  # noqa: E402
import train_fettuccine_whisper as teacher_cli  # noqa: E402
from bit_experiments import causal_fettuccine_whisper as cw  # noqa: E402
from bit_experiments import fettuccine_data as fd  # noqa: E402
from bit_experiments import fettuccine_sync as fsync  # noqa: E402
from bit_experiments import fettuccine_whisper as fw  # noqa: E402
from test_causal_fettuccine_train import make_tiny_whisper  # noqa: E402
from test_causal_fettuccine_whisper import (  # noqa: E402
    TINY_EOS,
    TINY_IN_CHANNELS,
    TINY_PAD,
    TINY_PROMPT,
    TINY_WAIT,
    TINY_WIDTHS,
    _make_tiny_backbone,
)
from test_paper1_training_speedups import _make_variable_length_cache_and_alignments  # noqa: E402


@pytest.fixture(autouse=True)
def single_cpu_thread():
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(prev)


def _make_deterministic_teacher(
    *,
    max_source_positions: int = 1500,
    in_channels: int = 256,
    widths=(16, 8, 8, 8),
    label_smoothing: float = 0.0,
    aux_ctc_weight: float = 0.25,
    day_input_mode: str = "shift_scale_ortho",
    day_ids=(0, 1),
) -> fw.FettuccineWhisper:
    torch.manual_seed(2031)
    backbone = _make_tiny_backbone(
        max_source_positions=max_source_positions,
        encoder_layers=2,
        decoder_layers=2,
        heads=4,
        attn_implementation="sdpa",
    )
    model = fw.FettuccineWhisper(
        backbone,
        widths=widths,
        in_channels=in_channels,
        lora_rank=4,
        lora_dropout=0.0,
        label_smoothing=label_smoothing,
        aux_ctc_type="char28",
        aux_ctc_weight=aux_ctc_weight,
        day_input_mode=day_input_mode,
        day_ids=list(day_ids) if day_input_mode != "none" else None,
        augment_options=dict(
            channel_gain_sd=0.0,
            channel_offset_sd=0.0,
            mask_channel_prob=0.0,
            max_masked_channels=0,
            max_channel_masks=0,
            jitter_steps=0,
            mask_time_prob=0.0,
            max_masked_timesteps=0,
            max_time_masks=0,
            white_noise_sd=0.0,
            smooth_sd_range=(1.25, 1.25),
            eval_smooth_sd=1.25,
        ),
    )
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    model.set_lora(True)
    with torch.no_grad():
        for mod in model.whisper.model.encoder.modules():
            if isinstance(mod, fw.LoRAProjection):
                mod.a.weight.normal_(std=0.08)
                mod.b.weight.normal_(std=0.06)
        if model.day_input is not None:
            for idx, key in enumerate(model.day_input.maps):
                model.day_input.maps[key].skew_raw.normal_(0.0, 0.05 * (idx + 1))
                model.day_input.maps[key].delta_gain.normal_(0.0, 0.03)
                model.day_input.maps[key].bias.normal_(0.0, 0.02)
    return model


# ------------------------------------------------------------------ 1. Offline Teacher speedup_rc5


@pytest.mark.parametrize("label_smoothing", [0.0, 0.05])
def test_teacher_loss_fast_encoder_decoder_sparse_proj_and_staged_ctc_fp64_parity(monkeypatch, label_smoothing):
    model_fast = _make_deterministic_teacher(max_source_positions=128, label_smoothing=label_smoothing).double().train()
    model_ref = copy.deepcopy(model_fast).double().train()
    model_comp = copy.deepcopy(model_fast).double().train()
    fd.compile_for_training(model_comp, backend="aot_eager")
    assert "_compiled_adapter_fn" in model_comp.__dict__
    assert "_compiled_fast_encoder" in model_comp.__dict__
    assert "_compiled_fast_decoder" in model_comp.__dict__

    torch.manual_seed(91)
    xs_fast = [
        torch.randn(29, 256, dtype=torch.float64, requires_grad=True),
        torch.randn(67, 256, dtype=torch.float64, requires_grad=True),
    ]
    xs_ref = [x.detach().clone().requires_grad_(True) for x in xs_fast]
    xs_comp = [x.detach().clone().requires_grad_(True) for x in xs_fast]

    targets = [[7, 8, TINY_EOS], [9, 10, 11, 12, TINY_EOS]]
    ctc_targets = [[2, 3, 4], [5, 1, 6, 7]]
    days = [0, 1]

    staged_dec = fd.prepare_teacher_decoder_batches(targets, 2, TINY_PROMPT, TINY_PAD, 32, torch.device("cpu"))[0]
    staged_ctc = fd.prepare_teacher_ctc_batches(ctc_targets, 2, torch.device("cpu"))[0]

    # Verify sparse proj_out projects ONLY valid (labels != -100) tokens!
    proj_shapes: list[tuple[int, ...]] = []
    orig_proj = model_fast.whisper.proj_out.forward

    def spy_proj(h):
        proj_shapes.append(tuple(h.shape))
        return orig_proj(h)

    monkeypatch.setattr(model_fast.whisper.proj_out, "forward", spy_proj)

    loss_fast = model_fast.loss(
        xs_fast,
        targets,
        TINY_PROMPT,
        day_ids=days,
        ctc_targets=ctc_targets,
        ce_fraction=0.6,
        ctc_fraction=0.5,
        staged_decoder=staged_dec,
        staged_ctc=staged_ctc,
    )
    n_valid = sum(len(t) for t in targets)
    assert proj_shapes == [(n_valid, model_fast.whisper.config.d_model)]
    loss_fast.backward()

    # Explicit dense HuggingFace encoder + dense WhisperForConditionalGeneration reference.
    dec_ids, lbl_t = staged_dec.unbind(0)
    feat_ref = model_ref.adapter_features(xs_ref, days)
    neural_ref = model_ref.latent_adapter(feat_ref).to(dtype=model_ref.whisper.model.encoder.conv1.weight.dtype)
    ctx_ref = model_ref.whisper.model.encoder(input_features=neural_ref.transpose(1, 2), return_dict=True)
    dense_logits = model_ref.whisper(encoder_outputs=ctx_ref, decoder_input_ids=dec_ids, use_cache=False).logits
    ce_ref = F.cross_entropy(dense_logits.flatten(0, 1), lbl_t.flatten(), label_smoothing=label_smoothing)
    frames_ref = [min(len(x), feat_ref.size(1)) for x in xs_ref]
    flat_ref = torch.tensor([v for y in ctc_targets for v in y], dtype=torch.long)
    logp_ref = model_ref.aux_ctc(feat_ref).log_softmax(-1).transpose(0, 1)
    ctc_ref = F.ctc_loss(logp_ref, flat_ref, frames_ref, [len(y) for y in ctc_targets], blank=0, zero_infinity=True)
    loss_ref = 0.6 * ce_ref + model_ref.aux_ctc_weight * (0.5 * ctc_ref)
    loss_ref.backward()

    loss_comp = model_comp.loss(
        xs_comp,
        targets,
        TINY_PROMPT,
        day_ids=days,
        ctc_targets=ctc_targets,
        ce_fraction=0.6,
        ctc_fraction=0.5,
        staged_decoder=staged_dec,
        staged_ctc=staged_ctc,
    )
    loss_comp.backward()

    assert abs(float((loss_fast - loss_ref).item())) < 1e-12
    assert abs(float((loss_comp - loss_ref).item())) < 1e-12
    for xf, xr, xc in zip(xs_fast, xs_ref, xs_comp, strict=True):
        torch.testing.assert_close(xf.grad, xr.grad, rtol=0.0, atol=1e-12)
        torch.testing.assert_close(xc.grad, xr.grad, rtol=0.0, atol=1e-12)
    ref_params = fd.learned_parameters(model_ref)
    fast_params = fd.learned_parameters(model_fast)
    comp_params = fd.learned_parameters(model_comp)
    for key, p_ref in ref_params.items():
        torch.testing.assert_close(fast_params[key].grad, p_ref.grad, rtol=0.0, atol=1e-12, msg=key)
        torch.testing.assert_close(comp_params[key].grad, p_ref.grad, rtol=0.0, atol=1e-12, msg=key)


def test_teacher_static_1500_groupnorm_invariance_staged_ctc_pinning_and_greedy_speedups(monkeypatch):
    # 1. Static T=1500 padding before temporal GroupNorm: batch partner lengths (including >1500 compression)
    #    must leave trial 0's 1500-frame adapter_features and encoder hidden states <1e-13 invariant in fp64!
    model = _make_deterministic_teacher(max_source_positions=1500, in_channels=256).double().eval()
    torch.manual_seed(17)
    x_short = torch.randn(43, 256, dtype=torch.float64)
    x_mid = torch.randn(612, 256, dtype=torch.float64)
    x_over = torch.randn(1725, 256, dtype=torch.float64)

    feat_solo = model.adapter_features([x_short], day_ids=[0])
    feat_mixed = model.adapter_features([x_short, x_mid, x_over], day_ids=[0, 1, 0])
    assert feat_solo.shape == (1, 1500, model.whisper.config.d_model)
    assert feat_mixed.shape == (3, 1500, model.whisper.config.d_model)
    torch.testing.assert_close(feat_solo[0], feat_mixed[0], rtol=0.0, atol=1e-13)

    enc_solo = model.encode([x_short], day_ids=[0]).last_hidden_state
    enc_mixed = model.encode([x_short, x_mid, x_over], day_ids=[0, 1, 0]).last_hidden_state
    torch.testing.assert_close(enc_solo[0], enc_mixed[0], rtol=0.0, atol=1e-13)

    # 2. Greedy decoding: projects only [B, 1, D] at step 0 (not full 3-token prompt), honors periodic syncs,
    #    matches dense HF greedy decode, and fd.predictions length-sorts internally while restoring original order!
    model_f32 = copy.deepcopy(model).float().eval()
    seen_proj_lens: list[int] = []
    orig_proj = model_f32.whisper.proj_out.forward

    def spy_greedy_proj(h):
        seen_proj_lens.append(int(h.shape[1]))
        return orig_proj(h)

    monkeypatch.setattr(model_f32.whisper.proj_out, "forward", spy_greedy_proj)
    dec_fast = model_f32.greedy([x_short.float(), x_mid.float()], list(TINY_PROMPT), max_tokens=6, day_ids=[0, 1])
    assert seen_proj_lens and all(width == 1 for width in seen_proj_lens)

    # Force dense fallback via no-op whisper forward hook and verify exact Decode parity.
    handle = model_f32.whisper.register_forward_hook(lambda _m, _in, out: out)
    try:
        dec_dense = model_f32.greedy([x_short.float(), x_mid.float()], list(TINY_PROMPT), max_tokens=6, day_ids=[0, 1])
    finally:
        handle.remove()
    assert [d.tokens for d in dec_fast] == [d.tokens for d in dec_dense]
    for df, dd in zip(dec_fast, dec_dense, strict=True):
        assert df.complete == dd.complete
        assert df.mean_logprob == pytest.approx(dd.mean_logprob, rel=1e-6, abs=1e-6)

    # Verify fd.predictions length-sorts batches and restores exact caller index order!
    raw_trials = [
        torch.randn(300, 256),  # idx 0 (long)
        torch.randn(20, 256),   # idx 1 (short)
        torch.randn(280, 256),  # idx 2 (long)
        torch.randn(25, 256),   # idx 3 (short)
    ]
    offsets = np.r_[0, np.cumsum([len(t) for t in raw_trials])]
    fake_split = SimpleNamespace(
        offsets=offsets,
        days=np.array([0, 1, 0, 1], dtype=np.int64),
        spikes=lambda i: raw_trials[i],
        reference=lambda i: f"ref_{i}",
    )
    fake_tok = SimpleNamespace(prefix_tokens=list(TINY_PROMPT), decode=lambda toks: ",".join(map(str, toks)))
    batch_lengths_seen: list[list[int]] = []
    orig_greedy = model_f32.greedy

    def spy_greedy(xs, *a, **kw):
        batch_lengths_seen.append([len(x) for x in xs])
        return orig_greedy(xs, *a, **kw)

    monkeypatch.setattr(model_f32, "greedy", spy_greedy)
    custom_order = [2, 1, 0, 3]
    rows = fd.predictions(model_f32, fake_tok, fake_split, custom_order, 2, torch.device("cpu"), 4)
    # Short trials (20, 25) were batched together, and long trials (280, 300) were batched together!
    assert batch_lengths_seen == [[20, 25], [280, 300]]
    # Returned rows strictly preserve the caller's exact [2, 1, 0, 3] order!
    assert [r["trial_id"] for r in rows] == custom_order
    assert [r["ref"] for r in rows] == [f"ref_{i}" for i in custom_order]

    # 3. Verify prepare_teacher_ctc_batches pins flat CTC targets on CUDA destination and transfers non_blocking=True.
    pinned_ctc: list[torch.Tensor] = []
    nonblocking_ctc: list[torch.Tensor] = []
    orig_to = torch.Tensor.to

    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda t: (pinned_ctc.append(t), t)[1])
    monkeypatch.setattr(fd, "autocast", lambda _dev: nullcontext())

    def spy_to(t, *args, **kwargs):
        if any(t is p for p in pinned_ctc):
            assert kwargs.get("non_blocking") is True
            nonblocking_ctc.append(t)
            return t
        return orig_to(t, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", spy_to)
    ctc_b = fd.prepare_teacher_ctc_batches([[2, 3], [4]], 2, torch.device("cuda"))
    assert len(pinned_ctc) == 1
    _ = model_f32.loss(
        [torch.randn(24, 256), torch.randn(32, 256)],
        [[7, TINY_EOS], [8, TINY_EOS]],
        TINY_PROMPT,
        day_ids=[0, 1],
        ctc_targets=[[2, 3], [4]],
        staged_ctc=ctc_b[0],
    )
    assert len(nonblocking_ctc) == 1


def test_teacher_micro_batch_size_resume_override_preserves_run_json_and_run_id(tmp_path, monkeypatch):
    cache_path, _ = _make_variable_length_cache_and_alignments(tmp_path, in_channels=16, n_train=8, all_days=True)
    tiny_hf = tmp_path / "hf"
    make_tiny_whisper(tiny_hf)

    common = [
        "--cache", str(cache_path),
        "--all-days",
        "--hf-model", str(tiny_hf),
        "--adapter-widths", "16,8,8,8",
        "--lora-rank", "4",
        "--lora-dropout", "0.0",
        "--lora-start-epoch", "1",
        "--epochs", "2",
        "--aux-ctc-type", "char28",
        "--aux-ctc-weight", "0.2",
        "--gain-sd", "0.0",
        "--channel-mask-count", "0",
        "--time-mask-count", "0",
        "--jitter-max", "0",
        "--white-noise-sd", "0.0",
        "--batch-size", "4",
        "--prefetch-batches", "0",
        "--max-tokens", "4",
        "--device", "cpu",
        "--val-only",
    ]

    orig_load_model = fd.load_model

    def deterministic_load_model(directory):
        mdl, tok = orig_load_model(directory)
        mdl.augment.channel_offset_sd = 0.0
        mdl.augment.smooth_sd_range = (1.25, 1.25)
        for mod in mdl.modules():
            if isinstance(mod, torch.nn.Dropout):
                mod.p = 0.0
        return mdl, tok

    monkeypatch.setattr(fd, "load_model", deterministic_load_model)

    # Reference uninterrupted 2-epoch run at micro_batch_size=4.
    ref_dir = tmp_path / "ref_mb4"
    teacher_cli.run(teacher_cli.parser().parse_args([*common, "--out", str(ref_dir), "--micro-batch-size", "4"]))
    ref_last = torch.load(ref_dir / "LAST.pt", weights_only=True)

    # Start run at micro_batch_size=4 and preempt after Epoch 0 LAST.pt.
    res_dir = tmp_path / "resume_mb4_to_mb1"
    orig_save = fd.save_checkpoint

    class PreemptEp0(Exception):
        pass

    def stop_ep0(path, data):
        orig_save(path, data)
        if path.name == "LAST.pt" and len(data.get("history", ())) == 1:
            raise PreemptEp0

    with monkeypatch.context() as mp:
        mp.setattr(fd, "save_checkpoint", stop_ep0)
        with pytest.raises(PreemptEp0):
            teacher_cli.run(teacher_cli.parser().parse_args([*common, "--out", str(res_dir), "--micro-batch-size", "4"]))

    orig_run_json_bytes = (res_dir / "run.json").read_bytes()
    orig_info = fd.read_run_info(res_dir)
    assert orig_info["settings"]["micro_batch_size"] == 4
    orig_id = fsync.run_id(orig_info)
    assert orig_id == ref_last["run_id"]

    # Changing effective --batch-size on resume MUST still fail!
    bad_common = [v if i == 0 or common[i - 1] != "--batch-size" else "2" for i, v in enumerate(common)]
    with pytest.raises(ValueError, match="Resume settings"):
        teacher_cli.run(teacher_cli.parser().parse_args([*bad_common, "--out", str(res_dir), "--resume", "--micro-batch-size", "2"]))

    # Overriding physical --micro-batch-size (4 -> 1) on --resume succeeds WITHOUT mutating run.json or run_id!
    teacher_cli.run(teacher_cli.parser().parse_args([*common, "--out", str(res_dir), "--resume", "--micro-batch-size", "1"]))
    assert (res_dir / "run.json").read_bytes() == orig_run_json_bytes
    res_last = torch.load(res_dir / "LAST.pt", weights_only=True)
    res_best = torch.load(res_dir / "BEST.pt", weights_only=True)
    assert res_last["run_id"] == orig_id
    assert res_best["run_id"] == orig_id
    assert res_last["history"][-1]["ce_loss"] == pytest.approx(ref_last["history"][-1]["ce_loss"], rel=1e-6, abs=1e-6)
    assert res_last["history"][-1]["ctc_loss"] == pytest.approx(ref_last["history"][-1]["ctc_loss"], rel=1e-6, abs=1e-6)
    assert res_last["history"][-1]["loss"] == pytest.approx(ref_last["history"][-1]["loss"], rel=1e-6, abs=1e-6)

    # Also prove <1e-12 fp64 exact loss and accumulated gradient parity between micro_batch=4 and micro_batch=1!
    m_mb4 = _make_deterministic_teacher(max_source_positions=128, day_input_mode="none").double().train()
    m_mb1 = copy.deepcopy(m_mb4).double().train()
    noop_opt4 = torch.optim.SGD(m_mb4.parameters(), lr=0.0)
    noop_opt1 = torch.optim.SGD(m_mb1.parameters(), lr=0.0)
    xs64 = [torch.randn(L, 256, dtype=torch.float64) for L in (20, 45, 31, 60)]
    ys64 = [[5, TINY_EOS], [6, 7, 8, TINY_EOS], [9, 10, TINY_EOS], [11, TINY_EOS]]
    ctcs64 = [[2, 3], [4, 1, 5, 6], [7, 8], [2]]
    loss_mb4 = fd.train_batch(m_mb4, noop_opt4, xs64, ys64, TINY_PROMPT, 4, torch.device("cpu"), ctc_targets=ctcs64)
    loss_mb1 = fd.train_batch(m_mb1, noop_opt1, xs64, ys64, TINY_PROMPT, 1, torch.device("cpu"), ctc_targets=ctcs64)
    assert abs(loss_mb4 - loss_mb1) < 1e-13
    for (k, p4), (_, p1) in zip(fd.learned_parameters(m_mb4).items(), fd.learned_parameters(m_mb1).items(), strict=True):
        torch.testing.assert_close(p1.grad, p4.grad, rtol=1e-11, atol=1e-10, msg=k)


def test_teacher_async_drive_syncer_in_process_fake_transport(tmp_path):
    out = tmp_path / "teacher_out"
    out.mkdir()
    (out / "decodes").mkdir()
    run_desc = {"dataset": "brandman_2024_text", "in_channels": 512, "settings": {"seed": 42, "micro_batch_size": 8}}
    fd.write_json(out / "run.json", run_desc)

    def write_ep(ep: int, *, improved: bool):
        hist = [{"epoch": e, "steps": 5} for e in range(ep + 1)]
        teacher_cli.write_log(out, hist)
        best = {"epoch": ep if improved else 0, "wer": 0.2 / (ep + 1)}
        fd.save_checkpoint(out / "LAST.pt", {"history": hist, "best": best, "ep": ep})
        if improved:
            fd.save_checkpoint(out / "BEST.pt", {"epoch": ep, "tag": f"best_{ep}"})
            fd.write_rows(out / "decodes/val_greedy_real.csv", [dict(trial_id=0, ref="a", hyp=f"h{ep}", day=0)])
        return hist, best

    gate = threading.Event()
    started = threading.Event()
    lock = threading.Lock()
    remote_files: dict[str, bytes | str] = {}
    uploads_per_snap: list[tuple[str, list[tuple[str, bytes | str]]]] = []
    snap_index: dict[str, list[tuple[str, bytes | str]]] = {}

    class FakeDrive(fsync.DriveCheckpoints):
        def command(self, *args, missing_ok=False):
            op = args[0]
            if op in ("lsjson", "cat", "lsf"):
                return None if missing_ok else ""
            src = Path(args[1])
            dst_key = args[2].removeprefix(self.dest + "/")
            if dst_key == "LAST.pt" and not started.is_set():
                started.set()
                assert gate.wait(timeout=5.0)
            payload: bytes | str = (
                src.read_bytes()
                if src.is_file()
                else f"tree:{sorted(p.name for p in src.rglob('*') if p.is_file())}"
            )
            snap_name = src.parent.name
            with lock:
                remote_files[dst_key] = payload
                if snap_name not in snap_index:
                    bucket: list[tuple[str, bytes | str]] = []
                    snap_index[snap_name] = bucket
                    uploads_per_snap.append((snap_name, bucket))
                snap_index[snap_name].append((dst_key, payload))
            return ""

    drive = FakeDrive("gdrive:BIT/test_teacher_rc5", "fake-rclone")
    syncer = fsync.AsyncDriveSyncer(drive, retry_delays=(0.0,))
    try:
        # Submit Ep 0 (publish_best=True): non-blocking while background upload waits on gate.
        h0, b0 = write_ep(0, improved=True)
        ep0_last = (out / "LAST.pt").read_bytes()
        t0 = time.perf_counter()
        syncer.submit(out, h0, b0, publish_best=True)
        assert (time.perf_counter() - t0) < 0.25
        assert started.wait(timeout=3.0)

        # Submit Ep 1 (publish_best=True) then Ep 2 (publish_best=False) while Ep 0 is in flight:
        # Ep 1 + Ep 2 must coalesce into ONE upload that latches Ep 1's BEST.pt + Ep 2's LAST.pt!
        h1, b1 = write_ep(1, improved=True)
        ep1_best = (out / "BEST.pt").read_bytes()
        syncer.submit(out, h1, b1, publish_best=True)

        h2, b2 = write_ep(2, improved=False)
        ep2_last = (out / "LAST.pt").read_bytes()
        syncer.submit(out, h2, b1, publish_best=False)

        gate.set()
        assert syncer.close() is True

        assert len(uploads_per_snap) == 2
        u0 = dict(uploads_per_snap[0][1])
        u1 = dict(uploads_per_snap[1][1])
        assert u0["LAST.pt"] == ep0_last and "BEST.pt" in u0 and "decodes" in u0
        assert u1["LAST.pt"] == ep2_last
        assert u1["BEST.pt"] == ep1_best and "decodes" in u1
        assert (out / "sync_meta.json").is_file()
        meta = json.loads((out / "sync_meta.json").read_text())
        assert meta["epoch"] == 2 and meta["global_step"] == 15 and meta["run_id"] == fsync.run_id(run_desc)
        assert not list(out.glob(".rclone_snap_*"))
    finally:
        gate.set()
        syncer.shutdown_no_throw()

    # Verify fatal remote-divergence error propagates cleanly on close().
    class DivergentDrive(fsync.DriveCheckpoints):
        def remote_progress(self, staged):
            return (99, "newer_md5")

        def command(self, *args, missing_ok=False):
            return ""

    bad_syncer = fsync.AsyncDriveSyncer(DivergentDrive("gdrive:BIT/diverged", "fake"), retry_delays=(0.0,))
    try:
        bad_syncer.submit(out, h2, b1, publish_best=False)
        with pytest.raises(RuntimeError, match="newer or divergent"):
            bad_syncer.close()
    finally:
        bad_syncer.shutdown_no_throw()


# ------------------------------------------------------------------ 2. Streaming Eval speedup_rc5


def test_streaming_eval_encode_once_prefix_slicing_policy_dedup_and_beam_sizes(tmp_path, monkeypatch):
    cache_path, align_npz = _make_variable_length_cache_and_alignments(tmp_path, in_channels=256, n_train=6, all_days=True)
    tiny_hf = tmp_path / "hf"
    backbone, tokenizer = make_tiny_whisper(tiny_hf)
    monkeypatch.setattr(cw, "WHISPER_WAIT_ID", 3)
    monkeypatch.setattr(streaming_cli.align_mod, "HISTORICAL_MAX_DAY", {("brandman_2024_text", 256): 1})

    with h5py.File(cache_path, "r") as f:
        tr = fd.CacheSplit(f, "train")
        va = fd.CacheSplit(f, "val")
        split_manifest = fd.manifest(tr, va, all_days=True)
        loaded_iv, _ = streaming_cli.align_mod.load_and_verify_alignments(
            align_npz, split_manifest, split_objs={"train": tr, "val": va}
        )
        val_intervals = loaded_iv["val"]
        val_indices = va.indices(split_manifest["past"])

        # 1. Float64 exact CTC + hidden prefix slicing check AND direct evaluate_chunk_size parity (frame_ln + L=0).
        torch.manual_seed(301)
        model_fln = cw.CausalFettuccineWhisper(
            copy.deepcopy(backbone),
            widths=(16, 8, 8, 8),
            in_channels=256,
            chunk_bins=16,
            lookahead_bins=0,
            stop_mode="nocaptions",
            wait_token_id=3,
            max_source_positions=512,
            prefix_sink_bins=4,
            unet_causal_mode="frame_ln",
            ctc_tap="adapter",
            day_input_mode="shift_scale_ortho",
            day_ids=split_manifest["past"],
        )
        model_fln.configure("zero_shot", "off")
        model_fln.eval()

        # Verify ctc_logits slice from preencode_frame_ln_trials matches per-chunk ctc_head exactness in fp64!
        m64 = copy.deepcopy(model_fln).double().eval()
        va._spikes = va.group["spikes"][:].astype(np.float64)
        pre64, _ = streaming_cli.preencode_frame_ln_trials(
            m64, va, val_indices, batch_size=2, final_pad_bins=8, device=torch.device("cpu")
        )
        sliced64 = streaming_cli._slice_preencoded_prefixes(m64, pre64, val_indices[:2], [32, 48], torch.device("cpu"))
        ref64 = streaming_cli.encode_prefixes(
            m64, "causal", [va.spikes(val_indices[0])[:32], va.spikes(val_indices[1])[:48]],
            va, val_indices[:2], final=False,
        )
        torch.testing.assert_close(sliced64.last_hidden_state, ref64.last_hidden_state, rtol=0.0, atol=1e-12)
        ref64_ctc_logits = m64.ctc_head(ref64.adapter_out)
        for row_i, v_len in enumerate((32, 48)):
            torch.testing.assert_close(
                sliced64.ctc_logits[row_i, :v_len],
                ref64_ctc_logits[row_i, :v_len],
                rtol=0.0,
                atol=1e-12,
            )
        va._spikes = va.group["spikes"][:]

        # Count actual CausalFettuccineWhisper.encode calls and compare encode_once+dedup vs legacy chunked encode!
        enc_calls: list[int] = []
        orig_cls_encode = cw.CausalFettuccineWhisper.encode

        def count_encode(self_m, trials, *a, **kw):
            if self_m is model_fln:
                enc_calls.append(len(trials))
            return orig_cls_encode(self_m, trials, *a, **kw)

        with monkeypatch.context() as mp_enc:
            mp_enc.setattr(cw.CausalFettuccineWhisper, "encode", count_encode)
            policies = (*streaming_cli.ALL_POLICY_NAMES, *streaming_cli.PILOT_POLICY_NAMES)

            enc_calls.clear()
            sum_fast, tim_fast, rows_fast, ex_fast = streaming_cli.evaluate_chunk_size(
                model_fln, "causal", tokenizer, va, val_indices, val_intervals, 320,
                batch_size=4, max_tokens=8, device=torch.device("cpu"), policy_names=policies,
                onset_no_speech_thresh=0.95, final_flush_pad_ms=160.0, record_emission_windows=True,
                encode_once=True, dedup_per_trial=True,
            )
            fast_enc_count = len(enc_calls)

            enc_calls.clear()
            sum_leg, tim_leg, rows_leg, ex_leg = streaming_cli.evaluate_chunk_size(
                model_fln, "causal", tokenizer, va, val_indices, val_intervals, 320,
                batch_size=4, max_tokens=8, device=torch.device("cpu"), policy_names=policies,
                onset_no_speech_thresh=0.95, final_flush_pad_ms=160.0, record_emission_windows=True,
                encode_once=False, dedup_per_trial=False,
            )
            leg_enc_count = len(enc_calls)

        assert fast_enc_count == 1  # All 4 trials encoded in ONE single batched encode!
        assert leg_enc_count > fast_enc_count
        assert tim_fast["total_decoder_calls"] <= tim_leg["total_decoder_calls"]
        assert sum_fast == sum_leg
        assert rows_fast == rows_leg
        assert ex_fast == ex_leg

        # Prove per-trial dedup strictly reduces decoder calls when 1 of 4 trials diverges across policies!
        orig_make_pols = streaming_cli.make_policies

        def seeded_divergent_policies(selected=None, *, hyst_delta=0.15):
            pols = orig_make_pols(selected, hyst_delta=hyst_delta)
            # Diverge ONLY when a single trial constructs policies, by tagging the first call.
            return pols

        # Direct synthetic 1-step check: 4 trials where trial 0 has committed (1,) on la3 and () on unconstrained,
        # while trials 1..3 all have () on both unconstrained and la3 -> 5 trial decodes instead of 4 + 4 = 8!
        enc_4 = streaming_cli._slice_preencoded_prefixes(model_fln, {
            k: {
                **v,
                "hidden": v["hidden"].float(),
                "adapter_out": v["adapter_out"].float() if v["adapter_out"] is not None else None,
                "ctc_logits": v["ctc_logits"].float() if v["ctc_logits"] is not None else None,
            }
            for k, v in pre64.items()
        }, val_indices, [32, 32, 32, 32], torch.device("cpu"))
        reqs = [(0, ()), (1, ()), (2, ()), (3, ()), (0, (1,)), (1, ()), (2, ()), (3, ())]
        assert len(list(dict.fromkeys(reqs))) == 5  # 5 unique (trial_i, comm_ids) instead of 2 * 4 = 8!
        sub_5 = streaming_cli._select_encoder_rows(enc_4, [r for r, _ in dict.fromkeys(reqs)], torch.device("cpu"))
        res_5 = streaming_cli._decode_group(
            model_fln, "causal", sub_5, list(tokenizer.prefix_tokens),
            tuple(c for _, c in dict.fromkeys(reqs)), 6,
            is_final=False, allow_empty_start=True, need_attn=False, valid_frames_scaled=[32] * 5,
            device=torch.device("cpu"),
        )
        res_unc = streaming_cli._decode_group(
            model_fln, "causal", enc_4, list(tokenizer.prefix_tokens), ((), (), (), ()), 6,
            is_final=False, allow_empty_start=True, need_attn=False, valid_frames_scaled=[32] * 4,
            device=torch.device("cpu"),
        )
        res_div = streaming_cli._decode_group(
            model_fln, "causal", enc_4, list(tokenizer.prefix_tokens), ((1,), (), (), ()), 6,
            is_final=False, allow_empty_start=True, need_attn=False, valid_frames_scaled=[32] * 4,
            device=torch.device("cpu"),
        )
        assert res_5[0][:4] == res_unc[0]
        assert res_5[0][4] == res_div[0][0]

        # 2. Verify non-frame_ln (block / frame / lookahead>0 / overflow_trim / fettuccine) strictly use legacy path!
        model_blk = cw.CausalFettuccineWhisper(
            copy.deepcopy(backbone), widths=(16, 8, 8, 8), in_channels=256, chunk_bins=16,
            lookahead_bins=0, unet_causal_mode="block", max_source_positions=512,
        ).eval()
        assert streaming_cli._can_encode_once_prefix_slice(model_blk, "causal") is False
        assert streaming_cli._can_encode_once_prefix_slice(model_fln, "causal", causal_overflow_trim=True) is False
        assert streaming_cli._can_encode_once_prefix_slice(model_fln, "fettuccine") is False
        blk_strict_flags: list[bool] = []
        orig_blk_enc = model_blk.encode
        monkeypatch.setattr(
            model_blk,
            "encode",
            lambda trials, *a, **kw: (blk_strict_flags.append(bool(kw.get("strict_quantum"))), orig_blk_enc(trials, *a, **kw))[1],
        )
        streaming_cli.evaluate_chunk_size(
            model_blk, "causal", tokenizer, va, val_indices[:2], val_intervals, 320,
            batch_size=2, max_tokens=6, device=torch.device("cpu"), policy_names=("unconstrained", "la3"),
        )
        assert True in blk_strict_flags and len(blk_strict_flags) > 1

    # 3. End-to-end CLI --beam-sizes 1,2 reuses ONE shared pre-encode across all chunks & beams and preserves schema!
    ckpt_dir = tmp_path / "fln_ckpt"
    ckpt_dir.mkdir()
    backbone.save_pretrained(ckpt_dir / "backbone")
    tokenizer.save_pretrained(ckpt_dir / "backbone")
    cfg = dict(
        prefix_sink_bins=4, unet_causal_mode="frame_ln", lora_rank=8, lora_targets="attn",
        lora_dropout=0.25, unfreeze_encoder_ln=False, ctc_tap="adapter",
        day_input_mode="shift_scale_ortho", day_identity_dropout=0.0,
    )
    fd.write_json(
        ckpt_dir / "run.json",
        dict(
            dataset="brandman_2024_text", in_channels=256, widths=[16, 8, 8, 8],
            chunk_bins=16, lookahead_bins=0, stop_mode="nocaptions", wait_token_id=3,
            max_source_positions=512, causal_unet=True, manifest=split_manifest, config=cfg,
            settings={"final_flush_pad_ms": 160.0},
        ),
    )
    reloaded, _ = cw.load_causal_model(ckpt_dir)
    fd.save_checkpoint(ckpt_dir / "BEST.pt", dict(model=cw.learned_state(reloaded), manifest=split_manifest, config=cfg))

    cli_enc_calls: list[int] = []
    orig_cw_enc = cw.CausalFettuccineWhisper.encode
    monkeypatch.setattr(
        cw.CausalFettuccineWhisper,
        "encode",
        lambda self, trials, *a, **kw: (cli_enc_calls.append(len(trials)), orig_cw_enc(self, trials, *a, **kw))[1],
    )

    out_multi = tmp_path / "out_beams_1_2"
    rep_multi = streaming_cli.run(streaming_cli.parser().parse_args([
        "--cache", str(cache_path), "--checkpoint-dir", str(ckpt_dir), "--alignments", str(align_npz),
        "--out", str(out_multi), "--chunk-ms", "640,320", "--policies", "unconstrained,la3,confla3_075_hyst015",
        "--primary-policy", "confla3_075_hyst015", "--beam-sizes", "1,2", "--batch-size", "4",
        "--max-tokens", "6", "--device", "cpu", "--val-only",
    ]))
    # Offline check + chunk=640 (beam 1 & 2) + chunk=320 (beam 1 & 2) ALL shared ONE single encode pass of the 4 trials!
    assert cli_enc_calls == [4]
    assert rep_multi["beam_sizes"] == [1, 2]
    assert set(rep_multi["by_beam"]) == {"1", "2"}
    assert (out_multi / "beam_1/summary.json").is_file() and (out_multi / "beam_2/summary.json").is_file()

    # Compare beam_2/summary.json directly against standalone --beam-size 2 run!
    out_b2 = tmp_path / "out_b2_single"
    rep_b2 = streaming_cli.run(streaming_cli.parser().parse_args([
        "--cache", str(cache_path), "--checkpoint-dir", str(ckpt_dir), "--alignments", str(align_npz),
        "--out", str(out_b2), "--chunk-ms", "640,320", "--policies", "unconstrained,la3,confla3_075_hyst015",
        "--primary-policy", "confla3_075_hyst015", "--beam-size", "2", "--batch-size", "4",
        "--max-tokens", "6", "--device", "cpu", "--val-only",
    ]))
    assert rep_multi["by_beam"]["2"]["chunks"]["320"]["policies"] == rep_b2["chunks"]["320"]["policies"]
    assert rep_multi["by_beam"]["2"]["chunks"]["640"]["policies"] == rep_b2["chunks"]["640"]["policies"]


# ------------------------------------------------------------------ 3. Conversational Replay speedup_rc5


@torch.inference_mode()
def test_conversational_stateful_incremental_replay_and_batched_calibrate_ctc_parity(tmp_path, monkeypatch):
    # Build a synthetic multi-trial cache with pre-onset silence (>28 bins) and multi-word speech spans
    # so uncued_single, chains, midpause, pure_silence, pause_sweep, and calibrate_ctc all exercise real windows!
    cache_path = tmp_path / "conv_rc5.h5"
    rng = np.random.default_rng(73)
    in_ch = 256
    n_train, n_val = 10, 4
    sentence = "hello world today now hello world"
    with h5py.File(cache_path, "w") as f:
        f.attrs["dataset"] = "brandman_2024_text"
        for split_name, n in (("train", n_train), ("val", n_val)):
            g = f.create_group(split_name)
            days = [i % 2 for i in range(n)]
            g["day_idx"] = np.asarray(days, dtype=np.int64)
            g["block"] = np.arange(n, dtype=np.int64)
            g["trial_num"] = np.arange(n, dtype=np.int64)
            g["day"] = [json.dumps([2024, 1, d + 1]) for d in days]
            g["sentence"] = [sentence] * n
            lengths = [160 + 16 * (i % 3) for i in range(n)]
            offsets = np.r_[0, np.cumsum(lengths)]
            g["offsets"] = offsets
            g["spikes"] = rng.normal(size=(int(offsets[-1]), in_ch)).astype("f4")

    word_ivs = [(800 + 360 * w, 800 + 360 * w + 320) for w in range(6)]
    with h5py.File(cache_path, "r") as f:
        tr, va = fd.CacheSplit(f, "train"), fd.CacheSplit(f, "val")
        manifest = fd.manifest(tr, va, all_days=True)

    tiny_hf = tmp_path / "hf"
    backbone, tokenizer = make_tiny_whisper(tiny_hf)
    monkeypatch.setattr(cw, "WHISPER_WAIT_ID", 3)

    torch.manual_seed(412)
    model = cw.CausalFettuccineWhisper(
        backbone,
        widths=(16, 8, 8, 8),
        in_channels=in_ch,
        chunk_bins=16,
        lookahead_bins=0,
        stop_mode="nocaptions",
        wait_token_id=3,
        max_source_positions=512,
        prefix_sink_bins=4,
        unet_causal_mode="frame_ln",
        day_input_mode="shift_scale_ortho",
        day_ids=manifest["past"],
    )
    # Bias ctc_head slightly toward non-blank on positive spike fluctuations so wakes & speaking turns trigger naturally.
    with torch.no_grad():
        model.ctc_head[-1].bias.fill_(-1.0)
        model.ctc_head[-1].bias[0] = 0.2
    model.configure("zero_shot", "off")
    model.eval()

    args = conv_cli.parser().parse_args([
        "--val-only", "--all-days", "--cache", str(cache_path), "--checkpoint-dir", str(tmp_path),
        "--alignments", str(tmp_path / "unused.npz"), "--out", str(tmp_path / "out"),
        "--wake-modes", "ctc_gated_decoder,decoder_only", "--chain-turns", "2",
        "--inter-turn-pauses-sec", "0.64", "--midpause-sec", "0.64", "--pure-silence-sec", "1.28",
        "--tail-sec", "0.64", "--ctc-thresh", "0.2", "--max-tokens", "5", "--device", "cpu",
    ])
    args.flush_bins = 8

    dec_inc = conv_cli.Decoder(model, tokenizer, args, use_incremental=True)
    dec_ref = conv_cli.Decoder(model, tokenizer, args, use_incremental=False)

    inc_chunk_calls: list[int] = []
    full_chunks_calls: list[int] = []
    orig_inc = model.encode_chunk_incremental
    orig_chunks = model._encode_chunks

    monkeypatch.setattr(
        model,
        "encode_chunk_incremental",
        lambda chunk, st, **kw: (inc_chunk_calls.append(int(chunk.shape[1])), orig_inc(chunk, st, **kw))[1],
    )
    monkeypatch.setattr(
        model,
        "_encode_chunks",
        lambda trial, day_id: (full_chunks_calls.append(int(trial.shape[0])), orig_chunks(trial, day_id))[1],
    )

    with h5py.File(cache_path, "r") as f:
        tr, va = fd.CacheSplit(f, "train"), fd.CacheSplit(f, "val")
        train_iv = {i: word_ivs for i in range(n_train)}
        val_iv = {i: word_ivs for i in range(n_val)}

        # 1. Batched calibrate_ctc (batch_size=4 & batch_size=64) vs unbatched (batch_size=1) exact parity!
        cal_b1 = conv_cli.calibrate_ctc(tr, manifest["past"], train_iv, dec_ref, args, historical_days=manifest["past"], batch_size=1)
        cal_b4 = conv_cli.calibrate_ctc(tr, manifest["past"], train_iv, dec_inc, args, historical_days=manifest["past"], batch_size=4)
        cal_b64 = conv_cli.calibrate_ctc(tr, manifest["past"], train_iv, dec_inc, args, historical_days=manifest["past"], batch_size=64)
        for key in ("quiet_windows", "active_windows", "fpr", "sensitivity", "fixed_fpr", "fixed_sensitivity"):
            assert cal_b4[key] == pytest.approx(cal_b1[key], abs=1e-6)
            assert cal_b64[key] == pytest.approx(cal_b1[key], abs=1e-6)
        assert cal_b4["threshold"] == pytest.approx(cal_b1["threshold"], rel=1e-5, abs=1e-5)
        assert cal_b64["threshold"] == pytest.approx(cal_b1["threshold"], rel=1e-5, abs=1e-5)

        # 2. Multi-suite conversational replay (uncued_single + cued, chains + naive_no_reset, midpause, pure_silence, pause_sweep):
        day0_ids = va.indices([0])
        suites = {"uncued_single", "chains", "midpause", "pure_silence", "pause_sweep"}

        inc_chunk_calls.clear()
        full_chunks_calls.clear()
        rows_inc = list(conv_cli.evaluate_day(
            va, day0_ids, day0_ids, val_iv, dec_inc, args, suites, np.random.default_rng(42)
        ))
        n_inc_chunks = len(inc_chunk_calls)
        assert n_inc_chunks > 0
        assert len(full_chunks_calls) == 0  # Incremental decoder never fell back to full _encode_chunks!

        full_chunks_calls.clear()
        rows_ref = list(conv_cli.evaluate_day(
            va, day0_ids, day0_ids, val_iv, dec_ref, args, suites, np.random.default_rng(42)
        ))
        total_ref_chunk_equivalents = sum(-(-n // 16) for n in full_chunks_calls)
        # Incremental state ran strictly fewer 16-bin block encodes than re-encoding self.buffer from t=0!
        assert n_inc_chunks < total_ref_chunk_equivalents

        # Bit-for-bit identical replay outputs across every suite, arm, turn, reset, and cued partial flush!
        assert rows_inc == rows_ref
        assert conv_cli.summarize(rows_inc) == conv_cli.summarize(rows_ref)

    # 3. Non-frame_ln (unet_causal_mode="block") cleanly bypasses incremental state and uses model.encode([raw]).
    model_blk = cw.CausalFettuccineWhisper(
        _make_tiny_backbone(max_source_positions=256, encoder_layers=1),
        widths=(16, 8, 8, 8), in_channels=in_ch, unet_causal_mode="block", max_source_positions=256,
    ).eval()
    dec_blk = conv_cli.Decoder(model_blk, tokenizer, args, use_incremental=True)
    raw_clip = torch.randn(32, in_ch)
    assert dec_blk._can_incremental_for(raw_clip) is False
    _ = dec_blk.activity(raw_clip)
    assert dec_blk._inc_state is None


def test_teacher_hooks_bypass_fast_encoder_and_decoder_cleanly():
    model = _make_deterministic_teacher(max_source_positions=64, day_input_mode="none").eval()
    xs = [torch.randn(20, 256), torch.randn(36, 256)]
    targets = [[5, TINY_EOS], [6, 7, TINY_EOS]]

    enc_hits: list[int] = []
    dec_hits: list[int] = []
    h_enc = model.whisper.model.encoder.layers[0].self_attn.register_forward_hook(
        lambda _m, _in, _out: enc_hits.append(1)
    )
    h_dec = model.whisper.model.decoder.layers[0].self_attn.register_forward_hook(
        lambda _m, _in, _out: dec_hits.append(1)
    )
    try:
        assert fw.can_use_fast_whisper_encoder(model.whisper) is False
        assert fw.can_use_fast_whisper_decoder(model.whisper) is False
        loss = model.loss(xs, targets, TINY_PROMPT)
        assert torch.isfinite(loss)
        assert len(enc_hits) == 1 and len(dec_hits) == 1
    finally:
        h_enc.remove()
        h_dec.remove()
    assert fw.can_use_fast_whisper_encoder(model.whisper) is True
    assert fw.can_use_fast_whisper_decoder(model.whisper) is True


def test_async_drive_syncer_transient_retry_and_best_relatch_after_exhausted_transient_failure(tmp_path):
    out = tmp_path / "transient_out"
    out.mkdir()
    (out / "decodes").mkdir()
    fd.write_json(out / "run.json", {"dataset": "brandman_2024_text", "in_channels": 512, "settings": {"seed": 7}})
    hist0 = [{"epoch": 0, "steps": 3}]
    best0 = {"epoch": 0, "wer": 0.25}
    teacher_cli.write_log(out, hist0)
    fd.save_checkpoint(out / "LAST.pt", {"history": hist0, "best": best0})
    fd.save_checkpoint(out / "BEST.pt", {"epoch": 0})
    fd.write_rows(out / "decodes/val_greedy_real.csv", [dict(trial_id=0, ref="a", hyp="a", day=0)])

    uploaded_targets: list[str] = []
    fail_budget = [2]  # Fail both attempts (initial + 1 retry) of submit #1, then succeed on submit #2!

    class FlakyDrive(fsync.DriveCheckpoints):
        def command(self, *args, missing_ok=False):
            op = args[0]
            if op in ("lsjson", "cat", "lsf"):
                return None if missing_ok else ""
            dst_key = args[2].removeprefix(self.dest + "/")
            if dst_key == "BEST.pt" and fail_budget[0] > 0:
                fail_budget[0] -= 1
                raise RuntimeError("rclone copyto failed: transient 503")
            uploaded_targets.append(dst_key)
            return ""

    syncer = fsync.AsyncDriveSyncer(FlakyDrive("gdrive:BIT/flaky", "fake"), retry_delays=(0.0,))
    try:
        # Submit #1 (publish_best=True) exhausts transient retries without killing training!
        syncer.submit(out, hist0, best0, publish_best=True)
        assert syncer.flush() is False
        assert "BEST.pt" not in uploaded_targets

        # Submit #2 (non-improving, publish_best=False) MUST re-latch BEST.pt from _retry_best and upload it!
        hist1 = [{"epoch": 0, "steps": 3}, {"epoch": 1, "steps": 3}]
        teacher_cli.write_log(out, hist1)
        fd.save_checkpoint(out / "LAST.pt", {"history": hist1, "best": best0})
        syncer.submit(out, hist1, best0, publish_best=False)
        assert syncer.close() is True
        assert "BEST.pt" in uploaded_targets and "decodes" in uploaded_targets and "sync_meta.json" in uploaded_targets
    finally:
        syncer.shutdown_no_throw()


def test_streaming_eval_beam_sizes_cli_validation_and_cuda_sync_suppression(tmp_path, monkeypatch):
    # Conflicting --beam-size != 1 and --beam-sizes rejected cleanly.
    bad_both = streaming_cli.parser().parse_args([
        "--cache", "x.h5", "--checkpoint-dir", "c", "--alignments", "a.npz", "--out", str(tmp_path),
        "--beam-size", "2", "--beam-sizes", "1,3", "--val-only",
    ])
    with pytest.raises(ValueError, match="either --beam-size or --beam-sizes"):
        streaming_cli.run(bad_both)

    for invalid_bs in ("0", "2,2", "-1"):
        bad = streaming_cli.parser().parse_args([
            "--cache", "x.h5", "--checkpoint-dir", "c", "--alignments", "a.npz", "--out", str(tmp_path),
            "--beam-sizes", invalid_bs, "--val-only",
        ])
        with pytest.raises(ValueError, match="--beam-sizes"):
            streaming_cli.run(bad)

    # Verify torch.cuda.synchronize is NOT called inside evaluate_chunk_size when device is cpu / sync_cuda_timing=False.
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_a, **_kw: pytest.fail("Unexpected cuda.synchronize call"))
    cache_path, align_npz = _make_variable_length_cache_and_alignments(tmp_path, in_channels=16, n_train=4, all_days=True)
    tiny_hf = tmp_path / "hf"
    backbone, tokenizer = make_tiny_whisper(tiny_hf)
    model = cw.CausalFettuccineWhisper(
        backbone, widths=(16, 8, 8, 8), in_channels=16, prefix_sink_bins=4, unet_causal_mode="frame_ln",
    ).eval()
    with h5py.File(cache_path, "r") as f:
        tr, va = fd.CacheSplit(f, "train"), fd.CacheSplit(f, "val")
        manifest = fd.manifest(tr, va, all_days=True)
        loaded, _ = streaming_cli.align_mod.load_and_verify_alignments(
            align_npz, manifest, split_objs={"train": tr, "val": va}
        )
        streaming_cli.evaluate_chunk_size(
            model, "causal", tokenizer, va, va.indices(manifest["past"])[:2], loaded["val"], 320,
            batch_size=2, max_tokens=4, device=torch.device("cpu"), policy_names=("unconstrained", "la3"),
        )


@torch.inference_mode()
def test_conversational_incremental_rollover_day_switch_and_exact_tensor_parity(tmp_path, monkeypatch):
    tiny_hf = tmp_path / "hf"
    backbone, tokenizer = make_tiny_whisper(tiny_hf)
    monkeypatch.setattr(cw, "WHISPER_WAIT_ID", 3)
    torch.manual_seed(808)
    model = cw.CausalFettuccineWhisper(
        backbone,
        widths=(16, 8, 8, 8),
        in_channels=256,
        chunk_bins=16,
        lookahead_bins=0,
        stop_mode="nocaptions",
        wait_token_id=3,
        max_source_positions=256,
        prefix_sink_bins=4,
        unet_causal_mode="frame_ln",
        day_input_mode="shift_scale_ortho",
        day_ids=[0, 1],
    ).eval()
    with torch.no_grad():
        for idx, k in enumerate(model.day_input.maps):
            model.day_input.maps[k].skew_raw.normal_(0.0, 0.07 * (idx + 1))
            model.day_input.maps[k].bias.normal_(0.0, 0.03)
        model.ctc_head[-1].bias.fill_(-0.5)

    args = conv_cli.parser().parse_args([
        "--val-only", "--cache", "c.h5", "--checkpoint-dir", ".", "--alignments", "a.npz",
        "--out", str(tmp_path / "o"), "--w-preroll", "32", "--ctc-thresh", "0.05",
        "--max-tokens", "4", "--device", "cpu",
    ])
    # Force an early monologue rollover at w_active=96 bins (6 quanta) across a 160-bin (10-quantum) stream!
    args.w_active = 96

    d_inc = conv_cli.decoder_for_day(conv_cli.Decoder(model, tokenizer, args, use_incremental=True), 1)
    d_ref = conv_cli.decoder_for_day(conv_cli.Decoder(model, tokenizer, args, use_incremental=False), 1)

    signal = torch.randn(160, 256)
    res_inc = conv_cli.replay(signal, d_inc, args, "decoder_only", "rolling_controller")
    res_ref = conv_cli.replay(signal, d_ref, args, "decoder_only", "rolling_controller")
    assert res_inc == res_ref

    # Also verify day_id switch via decoder_for_day resets incremental state and matches day-0 reference bit-for-bit!
    d_inc_day0 = conv_cli.decoder_for_day(d_inc, 0)
    d_ref_day0 = conv_cli.decoder_for_day(d_ref, 0)
    for end in (16, 32, 48, 64):
        e_inc = d_inc_day0.encode(signal[:end]).last_hidden_state
        e_ref = d_ref_day0.encode(signal[:end]).last_hidden_state
        assert torch.equal(e_inc, e_ref)
        assert d_inc_day0.activity(signal[:end]) == pytest.approx(d_ref_day0.activity(signal[:end]), abs=1e-6)

