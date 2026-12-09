"""CPU regression suite for Paper 1 (SIRLOIN) training speedups, parity, causality, and resume safety."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
from torch.nn import functional as F
from transformers.modeling_outputs import BaseModelOutput

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]

import train_causal_fettuccine as causal_cli  # noqa: E402
import train_fettuccine_whisper as frontier_cli  # noqa: E402
from bit_experiments import causal_fettuccine_whisper as cw  # noqa: E402
from bit_experiments import fettuccine_data as fd  # noqa: E402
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
    _make_tiny_model,
)
from test_fettuccine_frontier_teacher import assert_state_equal  # noqa: E402


@pytest.fixture(autouse=True)
def single_cpu_thread():
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(prev)


def _make_variable_length_cache_and_alignments(
    tmp_path: Path, in_channels: int = 16, n_train: int = 26, *, all_days: bool = False
):
    """Build a synthetic cache + verified alignment artifact with wide length variance."""
    cache_path = tmp_path / ("varlen_all.h5" if all_days else "varlen_cache.h5")
    rng = np.random.default_rng(19)
    sentences = [
        "Hello world",
        "Good morning today",
        "Hello world today now",
        "Good morning world today now",
    ]
    # Wide spread of trial lengths (32..320 bins) so bucketing measurably cuts padding.
    train_lengths = [32 + ((i * 73) % 288) for i in range(n_train)]
    train_days = [i % 2 for i in range(n_train)]
    train_blocks = [i // 4 for i in range(n_train)]
    extra_tr_days = [] if all_days else [2, 2]
    extra_tr_blocks = [] if all_days else [0, 1]
    extra_tr_lens = [] if all_days else [64, 80]
    val_days = [0, 1, 0, 1] if all_days else [0, 1, 2, 2]
    val_blocks = [10, 10, 11, 11] if all_days else [10, 10, 1, 2]
    val_lengths = [64, 96, 80, 64]

    with h5py.File(cache_path, "w") as f:
        f.attrs["dataset"] = "brandman_2024_text"
        for split_name, days, blocks, lengths in (
            ("train", train_days + extra_tr_days, train_blocks + extra_tr_blocks, train_lengths + extra_tr_lens),
            ("val", val_days, val_blocks, val_lengths),
        ):
            g = f.create_group(split_name)
            n = len(days)
            g["day_idx"] = np.asarray(days, dtype=np.int64)
            g["block"] = np.asarray(blocks, dtype=np.int64)
            g["trial_num"] = np.arange(n, dtype=np.int64)
            g["day"] = [json.dumps([2024, 1, d + 1]) for d in days]
            g["sentence"] = [sentences[i % len(sentences)] for i in range(n)]
            offsets = np.r_[0, np.cumsum(lengths)]
            g["offsets"] = offsets
            g["spikes"] = rng.normal(size=(int(offsets[-1]), in_channels)).astype("f4")

    with h5py.File(cache_path, "r") as f:
        tr, va = fd.CacheSplit(f, "train"), fd.CacheSplit(f, "val")
        manifest = fd.manifest(tr, va, all_days=True) if all_days else fd.manifest(tr, va, pretrain_max_day=1)
        arrays = {}
        for split_obj in (tr, va):
            ids = split_obj.indices(manifest["past"])
            s_list = [split_obj.reference(i) for i in ids]
            iv_flat = []
            iv_offsets = [0]
            for i, s in zip(ids, s_list, strict=True):
                n_w = len(s.split())
                dur_ms = int(split_obj.offsets[i + 1] - split_obj.offsets[i]) * 20
                step_ms = max(60, (dur_ms - 320) // max(1, n_w))
                ivs = [(320 + w * step_ms, min(dur_ms, 320 + w * step_ms + step_ms - 20)) for w in range(n_w)]
                iv_flat.extend(ivs)
                iv_offsets.append(len(iv_flat))
            prefix = split_obj.group.name.strip("/") + "/"
            arrays[prefix + "trial_ids"] = np.asarray(ids, dtype=np.int64)
            arrays[prefix + "days"] = split_obj.days[ids]
            arrays[prefix + "n_bins"] = np.diff(split_obj.offsets)[ids]
            arrays[prefix + "sentences"] = np.asarray(s_list)
            arrays[prefix + "word_intervals_ms"] = np.asarray(iv_flat, dtype=np.int32)
            arrays[prefix + "word_intervals_offsets"] = np.asarray(iv_offsets, dtype=np.int64)
            arrays[prefix + "word_intervals_valid"] = np.ones(len(ids), dtype=np.int8)

    align_npz = tmp_path / ("varlen_align_all.npz" if all_days else "varlen_align.npz")
    np.savez(align_npz, **arrays)
    fd.write_json(
        align_npz.with_suffix(".json"),
        dict(
            scope="past_only_from_scratch",
            manifest=manifest,
            pretrain_max_day=max(manifest["past"]),
            ctc_checkpoint_sha256="a" * 64,
            npz_sha256=causal_cli.align_mod.file_sha256(align_npz),
        ),
    )
    return cache_path, align_npz


# ------------------------------------------------------------------ 1. Run-ID & Manifest Invariance


@pytest.mark.parametrize("subject,size,seed,legacy_id", [
    ("t15", "small", 42, "c4e5a2e3a2da0ed05b2784b6350117f2c7db2eacb4627dcbff516a4e31f08543"),
    ("t15", "base", 42, "dd3fd08f71e8fcd6945d3cb0f87fe7a5df7ad5873a7e54ecf1abdedc878281ea"),
    ("t15", "small", 43, "10ef57612a673ff6182df1c59b9d8de6eed9e78dc325ff78849cdfc6c25f3615"),
    ("t12", "base", 42, "7dcfc40cc9d73417bcbd5dd6450e9fa504f7f2ad30eed1968750a5e4e1295125"),
])
def test_frontier_legacy_run_ids_invariant_with_speedup_flags(tmp_path, monkeypatch, subject, size, seed, legacy_id):
    t12, small = subject == "t12", size == "small"
    args = frontier_cli.parser().parse_args([
        "--out", str(tmp_path),
        "--dataset-preset", subject,
        "--pretrain-max-day", "15" if t12 else "33",
        "--hf-model", f"openai/whisper-{size}.en",
        "--adapter-widths", "768,384,192,96" if small else "512,256,128,64",
        "--lora-rank", "16",
        "--label-smoothing", ".05",
        "--ema-decay", ".9996" if small else ".9995",
        "--lr-adapter", ".0004" if small else ".0006",
        "--lr-lora", ".0002" if small else ".0003",
        "--lr-min", "1e-7" if t12 else "1e-6",
        "--warmup-epochs", "10",
        "--epochs", "800" if small else "700",
        "--aux-ctc-type", "phoneme41",
        "--aux-ctc-weight", ".25",
        "--word-warp-prob", ".9",
        "--word-gain-sd", ".6",
        "--word-crop-prob", ".4",
        "--word-splice-prob", ".25" if t12 else ".30",
        "--day-input-mode", "shift_scale_ortho",
        "--day-identity-dropout", ".1",
        "--micro-batch-size", "16",
        "--eval-every", "10",
        "--seed", str(seed),
        "--device", "cpu",
        "--val-only",
        "--length-bucket-mult", "1",
        "--eval-batch-size", "32",
        "--prefetch-batches", "4",
        "--no-fused-adamw",
        "--compile",
    ])
    if not args.cache.is_file():
        pytest.skip(f"{subject} cache unavailable")
    digest = (
        "6ee02fb0cd9704bea59a01bfe302b61644256ed08b47fb79da30926b172a5fbf"
        if t12
        else "924ebac1b3d50dd283d147685385dcaa6b36dbe952b14a35fc0c1820395925ea"
    )
    monkeypatch.setattr(frontier_cli, "TrainingWords", lambda *a: SimpleNamespace(digest=digest))
    monkeypatch.setattr(frontier_cli, "ctc_encoder", lambda *a, **kw: None)

    class Checked(Exception):
        pass

    orig_run_id = frontier_cli.run_id

    def verify_info(info):
        for runtime_key in ("length_bucket_mult", "compile", "eval_batch_size", "prefetch_batches", "fused_adamw"):
            assert runtime_key not in info["settings"]
        assert orig_run_id(info) == legacy_id
        raise Checked

    monkeypatch.setattr(frontier_cli, "run_id", verify_info)
    with pytest.raises(Checked):
        frontier_cli.run(args)


def test_negative_bucket_or_eval_batch_rejected(tmp_path):
    for cli, extra in ((frontier_cli, []), (causal_cli, ["--alignments", "a.npz"])):
        for bad_flag in (["--length-bucket-mult", "-1"], ["--eval-batch-size", "-2"]):
            args = cli.parser().parse_args(["--out", str(tmp_path), "--cache", "unused.h5", *extra, *bad_flag])
            with pytest.raises(ValueError, match="length_bucket_mult|eval_batch_size"):
                cli.run(args)


# ------------------------------------------------------------------ 2. Mega-Batch Length Bucketing


def test_length_bucketing_preserves_example_multiset_and_cuts_padding(tmp_path, monkeypatch):
    cache_path, align_npz = _make_variable_length_cache_and_alignments(tmp_path, in_channels=16, n_train=26, all_days=True)
    tiny_hf = tmp_path / "hf"
    make_tiny_whisper(tiny_hf)
    monkeypatch.setattr(cw, "WHISPER_WAIT_ID", 3)

    # Measure microbatch padding waste and verify exact example multiset across mult=0 vs mult=4.
    for mode in ("causal_dual", "frontier"):
        seen_by_mult: dict[int, list[tuple[int, tuple[int, ...], float]]] = {}
        padded_waste: dict[int, int] = {}
        batch_sizes_seen: dict[int, list[int]] = {}

        for mult in (0, 4):
            out_dir = tmp_path / f"{mode}_m{mult}"
            items_seen: list[tuple[int, tuple[int, ...], float]] = []
            waste = 0
            b_sizes: list[int] = []

            if mode == "frontier":
                orig_tb = fd.train_batch

                def spy_tb(model, opt, trials, ys, prompt, micro_bs, dev, **kw):
                    nonlocal waste
                    b_sizes.append(len(trials))
                    for x, y in zip(trials, ys, strict=True):
                        items_seen.append((len(x), tuple(y), round(float(x.sum().item()), 4)))
                    for lo in range(0, len(trials), micro_bs):
                        sub = trials[lo : lo + micro_bs]
                        max_t = max(len(x) for x in sub)
                        waste += max_t * len(sub) - sum(len(x) for x in sub)
                    return orig_tb(model, opt, trials, ys, prompt, micro_bs, dev, **kw)

                with monkeypatch.context() as mp:
                    mp.setattr(fd, "train_batch", spy_tb)
                    frontier_cli.run(frontier_cli.parser().parse_args([
                        "--cache", str(cache_path),
                        "--out", str(out_dir),
                        "--all-days",
                        "--hf-model", str(tiny_hf),
                        "--adapter-widths", "16,8,8,8",
                        "--epochs", "1",
                        "--batch-size", "6",
                        "--micro-batch-size", "3",
                        "--length-bucket-mult", str(mult),
                        "--prefetch-batches", "0",
                        "--max-tokens", "4",
                        "--device", "cpu",
                        "--val-only",
                    ]))
            else:
                orig_dvb = causal_cli.train_dual_view_batch

                def spy_dvb(model, opt, examples, prompt, micro_bs, dev, **kw):
                    nonlocal waste
                    b_sizes.append(len(examples))
                    for ex in examples:
                        x = ex["spikes"]
                        items_seen.append((len(x), tuple(ex["target"]), round(float(x.sum().item()), 4)))
                    for lo in range(0, len(examples), micro_bs):
                        sub = examples[lo : lo + micro_bs]
                        max_t = max(len(ex["spikes"]) for ex in sub)
                        waste += max_t * len(sub) - sum(len(ex["spikes"]) for ex in sub)
                    return orig_dvb(model, opt, examples, prompt, micro_bs, dev, **kw)

                with monkeypatch.context() as mp:
                    mp.setattr(causal_cli, "train_dual_view_batch", spy_dvb)
                    mp.setattr(causal_cli.align_mod, "HISTORICAL_MAX_DAY", {("brandman_2024_text", 16): 1})
                    causal_cli.run(causal_cli.parser().parse_args([
                        "--cache", str(cache_path),
                        "--alignments", str(align_npz),
                        "--out", str(out_dir),
                        "--all-days",
                        "--hf-model", str(tiny_hf),
                        "--adapter-widths", "16,8,8,8",
                        "--stop-token", "nocaptions",
                        "--dual-view-crop-weight", "0.25",
                        "--prefix-sink-bins", "4",
                        "--unet-causal-mode", "frame_ln",
                        "--max-source-positions", "512",
                        "--max-epochs", "1",
                        "--batch-size", "6",
                        "--micro-batch-size", "3",
                        "--length-bucket-mult", str(mult),
                        "--prefetch-batches", "0",
                        "--max-tokens", "4",
                        "--prefix-eval-max-trials", "2",
                        "--device", "cpu",
                        "--val-only",
                    ]))

            seen_by_mult[mult] = items_seen
            padded_waste[mult] = waste
            batch_sizes_seen[mult] = b_sizes

        # Exact same multiset of augmented examples visited, with partial tail batch last!
        assert sorted(seen_by_mult[0]) == sorted(seen_by_mult[4])
        assert seen_by_mult[0] != seen_by_mult[4]
        assert batch_sizes_seen[0] == batch_sizes_seen[4]
        assert all(sz == 6 for sz in batch_sizes_seen[4][:-1])
        # Length bucketing cuts microbatch padding waste substantially (>50%).
        assert padded_waste[4] < 0.5 * padded_waste[0], f"{mode}: {padded_waste}"


# ------------------------------------------------------------------ 3. Fused AdamW State-Dict Compatibility


@pytest.mark.parametrize("group_rates", [False, True])
def test_fused_adamw_two_stage_and_pilot_state_dict_resume(monkeypatch, group_rates):
    torch.manual_seed(12)
    m_unfused = fw.FettuccineWhisper(_make_tiny_backbone(), TINY_WIDTHS, in_channels=TINY_IN_CHANNELS)
    m_fused = copy.deepcopy(m_unfused)
    m_roundtrip = copy.deepcopy(m_unfused)

    # 1. Default on CPU keeps fused=None (exact legacy match).
    opt_kw = dict(lr_adapter=1e-3, lr_lora=5e-4, warmup_epochs=2) if group_rates else {}
    opt_cpu = fw.AdamWTwoStage(m_unfused, epochs=10, lora_start_epoch=0, **opt_kw)
    assert opt_cpu.defaults["fused"] is None

    # Verify _cuda_fused_adamw_supported auto-enables only for floating CUDA tensors.
    fake_cuda_param = SimpleNamespace(device=torch.device("cuda", 0), is_floating_point=lambda: True, is_complex=lambda: False)
    monkeypatch.setattr(fw._optim_mod, "_get_fused_kernels_supported_devices", lambda: ["cuda"])
    assert fw._cuda_fused_adamw_supported([fake_cuda_param]) is True
    assert fw._cuda_fused_adamw_supported([]) is False
    monkeypatch.setattr(fw._optim_mod, "_get_fused_kernels_supported_devices", lambda: [])
    assert fw._cuda_fused_adamw_supported([fake_cuda_param]) is False

    # 2. Take one real AdamW step on unfused optimizer (creates CPU state["step"], exp_avg, exp_avg_sq).
    trials = [torch.randn(32, TINY_IN_CHANNELS), torch.randn(48, TINY_IN_CHANNELS)]
    targets = [[5, TINY_EOS], [6, 7, TINY_EOS]]
    torch.manual_seed(99)
    loss0 = m_unfused.loss(trials, targets, TINY_PROMPT)
    loss0.backward()
    opt_cpu.step()
    m_fused.load_state_dict(m_unfused.state_dict())
    m_roundtrip.load_state_dict(m_unfused.state_dict())

    unfused_sd = copy.deepcopy(opt_cpu.state_dict())
    assert all(pg["fused"] is None for pg in unfused_sd["param_groups"])

    # 3. Load non-fused checkpoint into a fused=True optimizer (simulating CUDA resume of legacy LAST.pt).
    opt_fused_sim = fw.AdamWTwoStage(m_fused, epochs=10, lora_start_epoch=0, fused=True, **opt_kw)
    assert opt_fused_sim.defaults["fused"] is True
    opt_fused_sim.load_state_dict(unfused_sd)
    # Critical check: load_state_dict MUST NOT overwrite group["fused"] back to None!
    assert all(pg["fused"] is True for pg in opt_fused_sim.param_groups)
    for p in m_fused.parameters():
        if p in opt_fused_sim.state:
            st = opt_fused_sim.state[p]
            assert st["step"].dtype == torch.float32
            assert st["step"].device == p.device

    # Also check legacy scalar float step handling in load_state_dict.
    scalar_sd = copy.deepcopy(unfused_sd)
    for st in scalar_sd["state"].values():
        st["step"] = float(st["step"].item())
    opt_fused_sim.load_state_dict(scalar_sd)
    assert all(pg["fused"] is True for pg in opt_fused_sim.param_groups)
    assert all(
        torch.is_tensor(st["step"]) and st["step"].dtype == torch.float32
        for st in opt_fused_sim.state.values()
    )

    # 4. Round-trip fused=True state_dict back into a CPU non-fused optimizer and verify step parity!
    fused_saved_sd = copy.deepcopy(opt_fused_sim.state_dict())
    assert all(pg["fused"] is True for pg in fused_saved_sd["param_groups"])
    opt_cpu_resumed = fw.AdamWTwoStage(m_roundtrip, epochs=10, lora_start_epoch=0, **opt_kw)
    opt_cpu_resumed.load_state_dict(fused_saved_sd)
    assert all(pg["fused"] is None for pg in opt_cpu_resumed.param_groups)

    for mdl, opt in ((m_unfused, opt_cpu), (m_roundtrip, opt_cpu_resumed)):
        opt.set_epoch(1)
        opt.zero_grad(set_to_none=True)
        torch.manual_seed(101)
        loss1 = mdl.loss(trials, targets, TINY_PROMPT)
        loss1.backward()
        opt.step()
    assert_state_equal(m_unfused.state_dict(), m_roundtrip.state_dict())

    # 5. Also verify PilotAdamW forwards fused=True and preserves group["fused"] on load_state_dict.
    c_mdl = _make_tiny_model()
    pilot_unfused = causal_cli.PilotAdamW(c_mdl, epochs=5, lora_start_epoch=0, lr_max=4e-4)
    assert pilot_unfused.defaults["fused"] is None
    pilot_fused = causal_cli.PilotAdamW(c_mdl, epochs=5, lora_start_epoch=0, lr_max=4e-4, fused=True)
    pilot_fused.load_state_dict(pilot_unfused.state_dict())
    assert all(pg["fused"] is True for pg in pilot_fused.param_groups)


# ------------------------------------------------------------------ 4. Fast frame_ln SDPA Parity & Exact fp64 Causality


@pytest.mark.parametrize("sink_bins", [0, 4])
@pytest.mark.parametrize("dtype,atol", [(torch.float64, 1e-13), (torch.float32, 1e-5)])
def test_fast_frame_ln_sdpa_matches_dense_mask_and_has_exact_zero_future_jacobian(sink_bins, dtype, atol):
    backbone = _make_tiny_backbone(max_source_positions=128, encoder_layers=2, heads=4, attn_implementation="sdpa")
    model_fast = cw.CausalFettuccineWhisper(
        copy.deepcopy(backbone),
        widths=TINY_WIDTHS,
        in_channels=TINY_IN_CHANNELS,
        prefix_sink_bins=sink_bins,
        unet_causal_mode="frame_ln",
        lookahead_bins=0,
        dual_mask_bidir_prob=0.2,
    ).to(dtype).eval()
    with torch.no_grad():
        for m in model_fast.whisper.model.encoder.modules():
            if isinstance(m, cw.LoRAProjection):
                m.b.weight.normal_(std=0.05)

    # Reference model forced onto dense _build_encoder_self_attn_mask ("eager" path).
    model_ref = copy.deepcopy(model_fast)
    model_ref.whisper.config._attn_implementation = "eager"

    torch.manual_seed(77)
    x0 = torch.randn(23, TINY_IN_CHANNELS, dtype=dtype, requires_grad=True)
    x1 = torch.randn(53, TINY_IN_CHANNELS, dtype=dtype, requires_grad=True)
    x0_ref = x0.detach().clone().requires_grad_(True)
    x1_ref = x1.detach().clone().requires_grad_(True)

    enc_fast = model_fast.encode([x0, x1], apply_jitter=False)
    enc_ref = model_ref.encode([x0_ref, x1_ref], apply_jitter=False)
    torch.testing.assert_close(enc_fast.last_hidden_state, enc_ref.last_hidden_state, rtol=atol, atol=atol)

    weights = torch.randn_like(enc_fast.last_hidden_state)
    (enc_fast.last_hidden_state * weights).sum().backward()
    (enc_ref.last_hidden_state * weights).sum().backward()
    torch.testing.assert_close(x0.grad, x0_ref.grad, rtol=atol, atol=atol)
    torch.testing.assert_close(x1.grad, x1_ref.grad, rtol=atol, atol=atol)
    for (n, p_fast), (_, p_ref) in zip(
        cw.learned_parameters(model_fast), cw.learned_parameters(model_ref), strict=True
    ):
        if p_fast.grad is not None or p_ref.grad is not None:
            torch.testing.assert_close(p_fast.grad, p_ref.grad, rtol=atol, atol=atol, msg=n)

    # Bidirectional 1D broadcast mask parity (variable-length & equal-length).
    for pair in ([x0.detach(), x1.detach()], [x0.detach(), x0.detach().clone()]):
        b_fast = model_fast.encode(pair, apply_jitter=False, bidirectional=True).last_hidden_state
        b_ref = model_ref.encode(pair, apply_jitter=False, bidirectional=True).last_hidden_state
        torch.testing.assert_close(b_fast, b_ref, rtol=atol, atol=atol)

    # Exact 0.00000000 fp64 future Jacobian & exact 0.0 future-perturbation invariance.
    if dtype == torch.float64:
        for cut in (1, 16, 37):
            raw = torch.randn(53, TINY_IN_CHANNELS, dtype=torch.float64, requires_grad=True)
            # Test batched vectorized path (2 trials) so _encode_chunks single-trial shortcut is bypassed.
            out = model_fast.encode([raw, raw.detach()[:19]], apply_jitter=False).last_hidden_state[0]
            target_frame = out[sink_bins + cut - 1]
            for dim_i in range(target_frame.numel()):
                keep = (dim_i + 1 < target_frame.numel()) or (sink_bins > 0)
                (g,) = torch.autograd.grad(target_frame[dim_i], raw, retain_graph=keep)
                assert g[cut:].abs().max().item() == 0.0
            if sink_bins > 0:
                # Prefix sinks 0..sink-1 must have strictly zero gradient wrt ALL neural bins!
                (g_sink,) = torch.autograd.grad(out[:sink_bins].sum(), raw)
                assert g_sink.abs().max().item() == 0.0

            with torch.no_grad():
                pert = raw.detach().clone()
                pert[cut:] = pert[cut:] * -13.0 + 500.0
                out_clean = model_fast.encode([raw.detach(), raw.detach()[:19]], apply_jitter=False).last_hidden_state
                out_pert = model_fast.encode([pert, raw.detach()[:19]], apply_jitter=False).last_hidden_state
                assert (out_clean[0, : sink_bins + cut] - out_pert[0, : sink_bins + cut]).abs().max().item() == 0.0


def test_batched_crop_ctc_and_conversation_kd_match_per_row_reference():
    model = cw.CausalFettuccineWhisper(
        _make_tiny_backbone(max_source_positions=128, encoder_layers=2),
        widths=TINY_WIDTHS,
        in_channels=TINY_IN_CHANNELS,
        prefix_sink_bins=4,
        unet_causal_mode="frame_ln",
        stop_mode="nocaptions",
        wait_token_id=TINY_WAIT,
    ).double()
    teacher = fw.FettuccineWhisper(
        _make_tiny_backbone(max_source_positions=128, encoder_layers=2),
        widths=TINY_WIDTHS,
        in_channels=TINY_IN_CHANNELS,
    ).eval().requires_grad_(False)

    # 1. Verify _batched_crop_ctc_loss against 1-by-1 slice_encoder_prefixes + ctc_loss_from_encoder
    #    including active, silent ([]), and overlong (len > crop_bins) targets!
    torch.manual_seed(5)
    xs = [torch.randn(64, TINY_IN_CHANNELS, dtype=torch.float64) for _ in range(4)]
    enc = model.encode(xs, apply_jitter=False)
    examples = [
        dict(crop_bins=32, crop_target=[5, TINY_WAIT], crop_ctc_target=[2, 3, 4]),
        dict(crop_bins=16, crop_target=[TINY_WAIT], crop_ctc_target=[]),
        dict(crop_bins=16, crop_target=[5, TINY_WAIT], crop_ctc_target=[2] * 10),  # repeats make 19 > 16 -> skipped!
        dict(crop_bins=48, crop_target=[6, TINY_WAIT], crop_ctc_target=[5, 1, 6]),
    ]
    selected = list(enumerate(examples))
    crops = causal_cli.slice_encoder_prefixes(model, enc, [i for i, _ in selected], [ex["crop_bins"] for _, ex in selected])
    fast_sum = causal_cli._batched_crop_ctc_loss(model, enc, crops, selected, silence_ctc_weight=0.2)

    ref_sum = fast_sum.new_zeros(())
    for row, ex in selected:
        prefix = causal_cli.slice_encoder_prefixes(model, enc, [row], [ex["crop_bins"]])
        prefix.valid_lengths = enc.valid_lengths.new_tensor([ex["crop_bins"] + model.prefix_sink_bins])
        ref_sum = ref_sum + model.ctc_loss_from_encoder(prefix, [ex["crop_ctc_target"]], silence_ctc_weight=0.2)
    # ctc_head projects in float32 inside ctc_log_probs, so batched vs 1-by-1 agrees to fp32 GEMM precision (~1e-6).
    torch.testing.assert_close(fast_sum, ref_sum, rtol=1e-5, atol=1e-5)

    # 2. Verify batched conversation_kd against 1-by-1 teacher evaluation across standard + composite rows.
    s0 = torch.randn(48, TINY_IN_CHANNELS, dtype=torch.float64)
    s1 = torch.randn(64, TINY_IN_CHANNELS, dtype=torch.float64)
    s2 = torch.randn(32, TINY_IN_CHANNELS, dtype=torch.float64)
    chunk = [
        dict(spikes=s0, standard=True, kd_sources={0: s0}, kd_spans=[(0, 4, 28, 4)]),
        dict(spikes=torch.randn(96, TINY_IN_CHANNELS, dtype=torch.float64), standard=False,
             kd_sources={1: s1, 2: s2}, kd_spans=[(1, 0, 32, 0), (2, 4, 24, 48)]),
        dict(spikes=torch.randn(32, TINY_IN_CHANNELS, dtype=torch.float64), standard=False,
             kd_sources={}, kd_spans=[]),
    ]
    enc_c = model.encode([ex["spikes"] for ex in chunk], apply_jitter=False)
    staged = causal_cli.decoder_targets([[5, 6, TINY_EOS], [7, TINY_EOS], [TINY_WAIT]], TINY_PROMPT, TINY_PAD, 32)
    logits, labels, ids = causal_cli.teacher_forced(model, enc_c, [], TINY_PROMPT, staged=staged)
    frames = sum(n for ex in chunk for _, _, _, n in causal_cli.kd_windows(ex, 8, 128))
    h_batched, s_batched = causal_cli.conversation_kd(
        chunk, enc_c, logits, labels, ids, teacher, model, 8, 0.5, 0.35, 2.0, frames, lexical=2
    )

    h_ref = logits.new_zeros((), dtype=torch.float64)
    s_ref = logits.new_zeros((), dtype=torch.float64)
    for r, ex in enumerate(chunk):
        sub_enc = BaseModelOutput(last_hidden_state=enc_c.last_hidden_state[r : r + 1])
        h_r, s_r = causal_cli.conversation_kd(
            [ex], sub_enc, logits[r : r + 1], labels[r : r + 1], ids[r : r + 1],
            teacher, model, 8, 0.5, 0.35, 2.0, frames, lexical=2,
        )
        h_ref = h_ref + h_r
        s_ref = s_ref + s_r
    torch.testing.assert_close(h_batched, h_ref.float(), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(s_batched, s_ref.float(), rtol=1e-6, atol=1e-6)


# ------------------------------------------------------------------ 5. Zero Inner-Loop Syncs & Exact Async Accumulation


def test_async_metrics_match_sync_bit_for_bit_and_detect_nonfinite_grads():
    torch.manual_seed(21)
    f_m1 = fw.FettuccineWhisper(_make_tiny_backbone(), TINY_WIDTHS, in_channels=TINY_IN_CHANNELS, aux_ctc_weight=0.2)
    f_m2 = copy.deepcopy(f_m1)
    opt1 = fw.AdamWTwoStage(f_m1, 10, 0)
    opt2 = fw.AdamWTwoStage(f_m2, 10, 0)

    trials = [torch.randn(32, TINY_IN_CHANNELS), torch.randn(48, TINY_IN_CHANNELS), torch.randn(24, TINY_IN_CHANNELS)]
    ys = [[5, 6, TINY_EOS], [7, TINY_EOS], [5, TINY_EOS]]
    ctcs = [[2, 3], [4], [2]]
    staged = fd.prepare_teacher_decoder_batches(ys, 2, TINY_PROMPT, TINY_PAD, 32, torch.device("cpu"))

    torch.manual_seed(500)
    sync_loss = fd.train_batch(f_m1, opt1, trials, ys, TINY_PROMPT, 2, torch.device("cpu"), ctc_targets=ctcs, decoder_batches=staged)
    torch.manual_seed(500)
    async_out = fd.train_batch(
        f_m2, opt2, trials, ys, TINY_PROMPT, 2, torch.device("cpu"),
        ctc_targets=ctcs, decoder_batches=staged, async_metrics=True,
    )
    resolved = fd.resolve_async_losses([async_out])[0]
    assert resolved == sync_loss
    assert_state_equal(f_m1.state_dict(), f_m2.state_dict())

    # Non-finite gradient norm raises RuntimeError during resolve_async_losses.
    with pytest.raises(RuntimeError, match="non-finite"):
        fd.resolve_async_losses([(torch.tensor([1.0]), torch.tensor(float("nan")))])

    # Causal dual-view & legacy causal async_metrics exact float match + non-finite detection.
    c_m1 = _make_tiny_model(stop_mode="nocaptions")
    c_m2 = copy.deepcopy(c_m1)
    c_opt1 = causal_cli.PilotAdamW(c_m1, 10, 0, 5e-4)
    c_opt2 = causal_cli.PilotAdamW(c_m2, 10, 0, 5e-4)
    examples = [
        dict(spikes=trials[0], target=ys[0], crop_bins=16, crop_target=[TINY_WAIT], ctc_target=[2, 3], jitter=False),
        dict(spikes=trials[1], target=ys[1], crop_bins=32, crop_target=[7, TINY_WAIT], ctc_target=[4], jitter=True),
        dict(spikes=trials[2], target=ys[2], crop_bins=0, crop_target=[], ctc_target=[2], jitter=False),
    ]
    dec_b = causal_cli.prepare_decoder_batches(examples, 2, TINY_PROMPT, TINY_PAD, 32, 0.25, torch.device("cpu"))
    torch.manual_seed(600)
    s_dv = causal_cli.train_dual_view_batch(
        c_m1, c_opt1, examples, TINY_PROMPT, 2, torch.device("cpu"),
        crop_weight=0.25, lambda_ctc=0.3, silence_ctc_weight=0.2, decoder_batches=dec_b, async_metrics=False,
    )
    torch.manual_seed(600)
    a_dv = causal_cli.train_dual_view_batch(
        c_m2, c_opt2, examples, TINY_PROMPT, 2, torch.device("cpu"),
        crop_weight=0.25, lambda_ctc=0.3, silence_ctc_weight=0.2, decoder_batches=dec_b, async_metrics=True,
    )
    assert "_metric_tensor" in a_dv
    r_dv = causal_cli._resolve_causal_epoch_stats([a_dv])[0]
    assert r_dv == s_dv
    assert_state_equal(c_m1.state_dict(), c_m2.state_dict())

    with pytest.raises(RuntimeError, match="non-finite"):
        causal_cli._resolve_causal_epoch_stats([
            dict(_metric_tensor=torch.ones(1, 2), _metric_names=["loss", "ce_loss"], _grad_norm=torch.tensor(float("inf")))
        ])


def test_inner_training_steps_have_zero_floating_or_device_syncs(monkeypatch):
    """Verify async_metrics=True steps never call .item()/.tolist() on model/loss/length tensors."""
    c_mdl = cw.CausalFettuccineWhisper(
        _make_tiny_backbone(max_source_positions=128),
        widths=TINY_WIDTHS,
        in_channels=TINY_IN_CHANNELS,
        prefix_sink_bins=4,
        unet_causal_mode="frame_ln",
        stop_mode="nocaptions",
        wait_token_id=TINY_WAIT,
        aux_phoneme_ctc_weight=0.1,
    )
    opt = causal_cli.PilotAdamW(c_mdl, 5, 0, 4e-4)
    examples = [
        dict(
            spikes=torch.randn(32, TINY_IN_CHANNELS),
            target=[5, 6, TINY_EOS],
            crop_bins=16,
            crop_target=[TINY_WAIT],
            crop_ctc_target=[],
            ctc_target=[2, 3],
            phoneme_target=[3, 7, 40],
            jitter=False,
        ),
        dict(
            spikes=torch.randn(48, TINY_IN_CHANNELS),
            target=[7, TINY_EOS],
            crop_bins=32,
            crop_target=[7, TINY_WAIT],
            crop_ctc_target=[4],
            ctc_target=[4],
            phoneme_target=[5, 40],
            jitter=True,
        ),
    ]
    dec_dv = causal_cli.prepare_decoder_batches(examples, 2, TINY_PROMPT, TINY_PAD, 32, 0.25, torch.device("cpu"))
    dec_leg = fd.prepare_teacher_decoder_batches([ex["target"] for ex in examples], 2, TINY_PROMPT, TINY_PAD, 32, torch.device("cpu"))

    orig_item = torch.Tensor.item
    orig_tolist = torch.Tensor.tolist

    def guarded_item(t: torch.Tensor):
        # Only 0-D CPU RNG scalar draws in CausalTable11Augment / dual_mask_bidir_prob are allowed on CPU.
        assert t.ndim == 0 and not t.requires_grad, f"Unexpected .item() sync on tensor shape={tuple(t.shape)}"
        return orig_item(t)

    def guarded_tolist(t: torch.Tensor):
        pytest.fail(f"Unexpected .tolist() sync inside async training step on shape={tuple(t.shape)}")

    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "item", guarded_item)
        mp.setattr(torch.Tensor, "tolist", guarded_tolist)
        out_dv = causal_cli.train_dual_view_batch(
            c_mdl, opt, examples, TINY_PROMPT, 2, torch.device("cpu"),
            crop_weight=0.25, lambda_ctc=0.3, silence_ctc_weight=0.2,
            decoder_batches=dec_dv, async_metrics=True,
        )
        out_leg = causal_cli.train_causal_batch(
            c_mdl, opt, examples, TINY_PROMPT, 2, torch.device("cpu"),
            lambda_ctc=0.3, silence_ctc_weight=0.2,
            decoder_batches=dec_leg, async_metrics=True,
        )
    assert "_metric_tensor" in out_dv and "_metric_tensor" in out_leg


# ------------------------------------------------------------------ 6. --compile, _orig_mod Key Cleanliness & Legacy Resume


def test_orig_mod_key_stripping_on_optimized_modules():
    f_model = fw.FettuccineWhisper(_make_tiny_backbone(), TINY_WIDTHS, in_channels=TINY_IN_CHANNELS, aux_ctc_weight=0.2)
    f_ref = copy.deepcopy(f_model)
    wrapped_f = torch.compile(f_model, backend="aot_eager", dynamic=True)
    assert any("_orig_mod" in k for k in wrapped_f.state_dict())
    f_state = fd.learned_state(wrapped_f)
    assert f_state and not any("_orig_mod" in k for k in f_state)
    fd.restore(f_ref, f_state)
    fd.restore(wrapped_f, {f"_orig_mod.{k}": v for k, v in f_state.items()})

    c_model = _make_tiny_model()
    c_ref = copy.deepcopy(c_model)
    wrapped_c = torch.compile(c_model, backend="aot_eager", dynamic=True)
    assert any("_orig_mod" in k for k in wrapped_c.state_dict())
    c_state = cw.learned_state(wrapped_c)
    assert c_state and not any("_orig_mod" in k for k in c_state)
    cw.restore(c_ref, c_state)
    cw.restore(wrapped_c, {f"_orig_mod.{k}": v for k, v in c_state.items()})


def test_end_to_end_legacy_resume_with_compile_bucketing_ema_and_lora_toggle(tmp_path, monkeypatch):
    cache_path, align_npz = _make_variable_length_cache_and_alignments(tmp_path, in_channels=512, n_train=8, all_days=True)
    tiny_hf = tmp_path / "hf"
    make_tiny_whisper(tiny_hf)
    monkeypatch.setattr(cw, "WHISPER_WAIT_ID", 3)

    # Use fast aot_eager backend in CPU CI while exercising full Dynamo + dynamic=True + SymInt + set_lora!
    orig_compile = fd.compile_for_training
    compile_calls = []

    def fast_cpu_compile(model, *, backend=None):
        compile_calls.append(type(model).__name__)
        return orig_compile(model, backend=backend or "aot_eager")

    monkeypatch.setattr(fd, "compile_for_training", fast_cpu_compile)

    # --- A. Frontier Teacher: Preempt after Epoch 0 (legacy) -> Resume Epoch 1 with --compile --length-bucket-mult 2 ---
    teacher_dir = tmp_path / "frontier_resume"
    base_f_args = [
        "--cache", str(cache_path),
        "--out", str(teacher_dir),
        "--all-days",
        "--hf-model", str(tiny_hf),
        "--adapter-widths", "16,8,8,8",
        "--lora-rank", "4",
        "--lora-start-epoch", "1",
        "--epochs", "2",
        "--ema-decay", "0.9",
        "--aux-ctc-type", "char28",
        "--aux-ctc-weight", "0.2",
        "--day-input-mode", "ortho",
        "--batch-size", "4",
        "--micro-batch-size", "2",
        "--max-tokens", "4",
        "--device", "cpu",
        "--val-only",
    ]
    orig_save = fd.save_checkpoint

    class PreemptAfterEpoch0(Exception):
        pass

    def stop_after_ep0_last(path, data):
        orig_save(path, data)
        if path.name == "LAST.pt" and len(data.get("history", ())) == 1:
            raise PreemptAfterEpoch0

    with monkeypatch.context() as mp:
        mp.setattr(fd, "save_checkpoint", stop_after_ep0_last)
        with pytest.raises(PreemptAfterEpoch0):
            frontier_cli.run(frontier_cli.parser().parse_args([*base_f_args, "--prefetch-batches", "0"]))

    ep0_last = torch.load(teacher_dir / "LAST.pt", weights_only=True)
    ep0_run_id = ep0_last["run_id"]
    # LoRA started frozen at epoch 0 -> b.weight is still exact zeros!
    assert all(
        ep0_last["model"][k].abs().max().item() == 0.0
        for k in ep0_last["model"]
        if k.endswith(".b.weight")
    )

    compile_calls.clear()
    summary_f = frontier_cli.run(frontier_cli.parser().parse_args([
        *base_f_args,
        "--resume",
        "--compile",
        "--no-fused-adamw",
        "--length-bucket-mult", "1",
        "--eval-batch-size", "4",
        "--prefetch-batches", "2",
    ]))
    assert compile_calls == ["FettuccineWhisper"]
    assert summary_f["epochs"] == 2
    for ckpt_name in ("BEST.pt", "LAST.pt"):
        ckpt = torch.load(teacher_dir / ckpt_name, weights_only=True)
        assert ckpt["run_id"] == ep0_run_id
        assert not any("_orig_mod" in k for k in ckpt["model"])
        if "ema" in ckpt:
            assert not any("_orig_mod" in k for k in ckpt["ema"])
    ep1_last = torch.load(teacher_dir / "LAST.pt", weights_only=True)
    assert [row["length_bucket_mult"] for row in ep1_last["history"]] == [0, 1]
    # At epoch 1 >= lora_start_epoch=1, LoRA unfroze under --compile and updated both raw & EMA weights!
    assert any(
        ep1_last["model"][k].abs().max().item() > 0.0
        for k in ep1_last["model"]
        if k.endswith(".b.weight")
    )
    assert any(
        ep1_last["ema"][k].abs().max().item() > 0.0
        for k in ep1_last["ema"]
        if k.endswith(".b.weight")
    )
    # Reload BEST.pt into a fresh uncompiled FettuccineWhisper model cleanly.
    reloaded_f, _ = fd.load_model(teacher_dir)
    fd.restore(reloaded_f, torch.load(teacher_dir / "BEST.pt", weights_only=True)["model"])

    # --- B. Causal-v2d Student + Teacher KD: Preempt after Epoch 0 (legacy) -> Resume Epoch 1 with all speedup flags ---
    student_dir = tmp_path / "causal_resume"
    base_c_args = [
        "--cache", str(cache_path),
        "--alignments", str(align_npz),
        "--out", str(student_dir),
        "--all-days",
        "--hf-model", str(tiny_hf),
        "--adapter-widths", "16,8,8,8",
        "--lora-rank", "4",
        "--lora-start-epoch", "1",
        "--max-epochs", "2",
        "--stop-token", "nocaptions",
        "--lookahead-bins", "0",
        "--chunk-bins", "16",
        "--prefix-sink-bins", "4",
        "--unet-causal-mode", "frame_ln",
        "--max-source-positions", "512",
        "--dual-view-crop-weight", "0.25",
        "--ema-decay", "0.9",
        "--day-input-mode", "ortho",
        "--teacher-ckpt", str(teacher_dir / "BEST.pt"),
        "--kd-logit-weight", "0.25",
        "--batch-size", "4",
        "--micro-batch-size", "2",
        "--eval-every", "1",
        "--max-tokens", "4",
        "--prefix-eval-max-trials", "2",
        "--device", "cpu",
        "--val-only",
    ]
    orig_write_sync = causal_cli.write_sync_meta

    def stop_after_causal_ep0(out_p, state_d, **kw):
        res = orig_write_sync(out_p, state_d, **kw)
        if res[0] == 0:
            raise PreemptAfterEpoch0
        return res

    with monkeypatch.context() as mp:
        mp.setattr(causal_cli, "write_sync_meta", stop_after_causal_ep0)
        with pytest.raises(PreemptAfterEpoch0):
            causal_cli.run(causal_cli.parser().parse_args([*base_c_args, "--prefetch-batches", "0"]))

    c_ep0_sync = json.loads((student_dir / "sync_meta.json").read_text())
    c_ep0_last = torch.load(student_dir / "LAST.pt", weights_only=True)
    assert all(
        c_ep0_last["model"][k].abs().max().item() == 0.0
        for k in c_ep0_last["model"]
        if k.endswith(".b.weight")
    )

    compile_calls.clear()
    summary_c = causal_cli.run(causal_cli.parser().parse_args([
        *base_c_args,
        "--resume",
        "--compile",
        "--no-fused-adamw",
        "--length-bucket-mult", "1",
        "--eval-batch-size", "4",
        "--prefetch-batches", "2",
    ]))
    # Both student CausalFettuccineWhisper AND teacher FettuccineWhisper were compiled!
    assert compile_calls == ["CausalFettuccineWhisper", "FettuccineWhisper"]
    assert summary_c["epochs"] == 2

    c_ep1_sync = json.loads((student_dir / "sync_meta.json").read_text())
    assert c_ep1_sync["run_id"] == c_ep0_sync["run_id"]
    assert c_ep1_sync["epoch"] == 1
    saved_settings = json.loads((student_dir / "run.json").read_text())["settings"]
    for runtime_key in ("length_bucket_mult", "compile", "eval_batch_size", "prefetch_batches", "fused_adamw", "fast_causal_attn"):
        assert runtime_key not in saved_settings

    for ckpt_name in ("BEST.pt", "LAST.pt", "FINAL_EMA.pt"):
        ckpt = torch.load(student_dir / ckpt_name, weights_only=True)
        assert not any("_orig_mod" in k for k in ckpt["model"])
        if "ema_state" in ckpt:
            assert not any("_orig_mod" in k for k in ckpt["ema_state"])

    c_ep1_last = torch.load(student_dir / "LAST.pt", weights_only=True)
    assert [row["length_bucket_mult"] for row in c_ep1_last["history"]] == [0, 1]
    assert any(
        c_ep1_last["model"][k].abs().max().item() > 0.0
        for k in c_ep1_last["model"]
        if k.endswith(".b.weight")
    )
    assert any(
        c_ep1_last["ema_state"][k].abs().max().item() > 0.0
        for k in c_ep1_last["ema_state"]
        if k.endswith(".b.weight")
    )

    # Reload BEST.pt into a fresh uncompiled CausalFettuccineWhisper model cleanly.
    reloaded_c, _ = cw.load_causal_model(student_dir)
    cw.restore(reloaded_c, torch.load(student_dir / "BEST.pt", weights_only=True)["model"])


# ------------------------------------------------------------------ 7. Fable Audit D1–D8 + Bundle Hardening Regressions


def test_d1_length_bucket_mult_ge2_locked_and_recorded_in_epochs(tmp_path, monkeypatch):
    cache_path, align_npz = _make_variable_length_cache_and_alignments(tmp_path, in_channels=16, n_train=8, all_days=True)
    tiny_hf = tmp_path / "hf"
    make_tiny_whisper(tiny_hf)
    monkeypatch.setattr(cw, "WHISPER_WAIT_ID", 3)
    monkeypatch.setattr(causal_cli.align_mod, "HISTORICAL_MAX_DAY", {("brandman_2024_text", 16): 1})

    class StopAfterEp0(Exception):
        pass

    orig_save = fd.save_checkpoint

    def stop_ep0_f(path, data):
        orig_save(path, data)
        if path.name == "LAST.pt" and len(data.get("history", ())) == 1:
            raise StopAfterEp0

    # 1. Frontier: mult=0 run cannot resume with mult=2; mult=2 run locks settings & run_id and cannot resume with 0, 1, or 4!
    f_m0 = tmp_path / "f_m0"
    f_m2 = tmp_path / "f_m2"
    f_common = [
        "--cache", str(cache_path), "--all-days", "--hf-model", str(tiny_hf),
        "--adapter-widths", "16,8,8,8", "--epochs", "2", "--batch-size", "2", "--micro-batch-size", "2",
        "--prefetch-batches", "0", "--max-tokens", "4", "--device", "cpu", "--val-only",
    ]
    with monkeypatch.context() as mp:
        mp.setattr(fd, "save_checkpoint", stop_ep0_f)
        for d, m in ((f_m0, "0"), (f_m2, "2")):
            with pytest.raises(StopAfterEp0):
                frontier_cli.run(frontier_cli.parser().parse_args([*f_common, "--out", str(d), "--length-bucket-mult", m]))

    info_m0 = fd.read_run_info(f_m0)
    info_m2 = fd.read_run_info(f_m2)
    assert "length_bucket_mult" not in info_m0["settings"]
    assert info_m2["settings"]["length_bucket_mult"] == 2
    assert frontier_cli.run_id(info_m0) != frontier_cli.run_id(info_m2)

    with pytest.raises(ValueError, match="Resume settings"):
        frontier_cli.run(frontier_cli.parser().parse_args([*f_common, "--out", str(f_m0), "--resume", "--length-bucket-mult", "2"]))
    for bad_mult in ("0", "1", "4"):
        with pytest.raises(ValueError, match="Resume settings"):
            frontier_cli.run(frontier_cli.parser().parse_args([*f_common, "--out", str(f_m2), "--resume", "--length-bucket-mult", bad_mult]))
    # Matching mult=2 resumes cleanly; mult=0 -> mult=1 resumes cleanly!
    frontier_cli.run(frontier_cli.parser().parse_args([*f_common, "--out", str(f_m2), "--resume", "--length-bucket-mult", "2"]))
    frontier_cli.run(frontier_cli.parser().parse_args([*f_common, "--out", str(f_m0), "--resume", "--length-bucket-mult", "1"]))
    assert [json.loads(line)["length_bucket_mult"] for line in (f_m0 / "log.jsonl").read_text().splitlines()] == [0, 1]
    assert [json.loads(line)["length_bucket_mult"] for line in (f_m2 / "log.jsonl").read_text().splitlines()] == [2, 2]

    # 2. Causal: same strict lock on mult >= 2, free runtime switch on mult in (0, 1).
    orig_sync = causal_cli.write_sync_meta

    def stop_ep0_c(out_p, state_d, **kw):
        res = orig_sync(out_p, state_d, **kw)
        if res[0] == 0:
            raise StopAfterEp0
        return res

    c_m0 = tmp_path / "c_m0"
    c_m2 = tmp_path / "c_m2"
    c_common = [
        "--cache", str(cache_path), "--alignments", str(align_npz), "--all-days", "--hf-model", str(tiny_hf),
        "--adapter-widths", "16,8,8,8", "--stop-token", "nocaptions", "--prefix-sink-bins", "4",
        "--unet-causal-mode", "frame_ln", "--max-source-positions", "256", "--max-epochs", "2",
        "--batch-size", "2", "--micro-batch-size", "2", "--prefetch-batches", "0", "--max-tokens", "4",
        "--prefix-eval-max-trials", "2", "--device", "cpu", "--val-only",
    ]
    with monkeypatch.context() as mp:
        mp.setattr(causal_cli, "write_sync_meta", stop_ep0_c)
        for d, m in ((c_m0, "0"), (c_m2, "2")):
            with pytest.raises(StopAfterEp0):
                causal_cli.run(causal_cli.parser().parse_args([*c_common, "--out", str(d), "--length-bucket-mult", m]))

    c_sync0 = json.loads((c_m0 / "sync_meta.json").read_text())["run_id"]
    c_sync2 = json.loads((c_m2 / "sync_meta.json").read_text())["run_id"]
    assert c_sync0 != c_sync2
    assert fd.read_run_info(c_m2)["settings"]["length_bucket_mult"] == 2
    with pytest.raises(ValueError, match="Resume settings"):
        causal_cli.run(causal_cli.parser().parse_args([*c_common, "--out", str(c_m0), "--resume", "--length-bucket-mult", "2"]))
    for bad_mult in ("0", "1", "4"):
        with pytest.raises(ValueError, match="Resume settings"):
            causal_cli.run(causal_cli.parser().parse_args([*c_common, "--out", str(c_m2), "--resume", "--length-bucket-mult", bad_mult]))
    causal_cli.run(causal_cli.parser().parse_args([*c_common, "--out", str(c_m2), "--resume", "--length-bucket-mult", "2"]))
    causal_cli.run(causal_cli.parser().parse_args([*c_common, "--out", str(c_m0), "--resume", "--length-bucket-mult", "1"]))
    assert [json.loads(line)["length_bucket_mult"] for line in (c_m0 / "log.jsonl").read_text().splitlines()] == [0, 1]


def test_d2_off_switches_and_startup_runtime_logging(tmp_path, monkeypatch, capsys):
    # Verify --no-fused-adamw (fused=False) overrides CUDA auto-enable cleanly.
    monkeypatch.setattr(fw, "_cuda_fused_adamw_supported", lambda _params: True)
    mdl = fw.FettuccineWhisper(_make_tiny_backbone(), TINY_WIDTHS, in_channels=TINY_IN_CHANNELS)
    opt_off = fw.AdamWTwoStage(mdl, epochs=5, lora_start_epoch=0, fused=False)
    assert opt_off.defaults["fused"] is None
    assert all(pg["fused"] is None for pg in opt_off.param_groups)
    opt_auto = fw.AdamWTwoStage(mdl, epochs=5, lora_start_epoch=0, fused=None)
    assert opt_auto.defaults["fused"] is True
    monkeypatch.undo()

    # Verify --no-fast-causal-attn bypasses _forward_fast_frame_ln_layer and logs runtime settings on stderr.
    cache_path, align_npz = _make_variable_length_cache_and_alignments(tmp_path, in_channels=16, n_train=4, all_days=True)
    tiny_hf = tmp_path / "hf"
    make_tiny_whisper(tiny_hf)
    monkeypatch.setattr(cw, "WHISPER_WAIT_ID", 3)
    monkeypatch.setattr(causal_cli.align_mod, "HISTORICAL_MAX_DAY", {("brandman_2024_text", 16): 1})
    fast_calls = []
    orig_fast = cw._forward_fast_frame_ln_layer

    def spy_fast(*a, **kw):
        fast_calls.append(1)
        return orig_fast(*a, **kw)

    monkeypatch.setattr(cw, "_forward_fast_frame_ln_layer", spy_fast)
    out_dir = tmp_path / "c_switches"
    base_args = [
        "--cache", str(cache_path), "--alignments", str(align_npz), "--out", str(out_dir),
        "--all-days", "--hf-model", str(tiny_hf), "--adapter-widths", "16,8,8,8",
        "--stop-token", "nocaptions", "--prefix-sink-bins", "4", "--unet-causal-mode", "frame_ln",
        "--max-source-positions", "256", "--max-epochs", "2", "--batch-size", "2", "--micro-batch-size", "2",
        "--prefetch-batches", "0", "--max-tokens", "4", "--prefix-eval-max-trials", "2",
        "--device", "cpu", "--val-only",
    ]

    class StopAfterEp0(Exception):
        pass

    orig_sync = causal_cli.write_sync_meta

    def stop_ep0_c(out_p, state_d, **kw):
        res = orig_sync(out_p, state_d, **kw)
        if res[0] == 0:
            raise StopAfterEp0
        return res

    with monkeypatch.context() as mp:
        mp.setattr(causal_cli, "write_sync_meta", stop_ep0_c)
        with pytest.raises(StopAfterEp0):
            causal_cli.run(causal_cli.parser().parse_args([*base_args, "--no-fast-causal-attn", "--no-fused-adamw"]))
    err1 = capsys.readouterr().err
    assert len(fast_calls) == 0
    runtime_line = next(line for line in err1.splitlines() if line.startswith("[runtime] "))
    meta = json.loads(runtime_line.removeprefix("[runtime] "))
    assert meta["fast_causal_attn"] is False and meta["fused_adamw"] is False and meta["compile"] is False

    # Resume Epoch 1 re-enabling default fast_causal_attn=True without run.json mismatch!
    causal_cli.run(causal_cli.parser().parse_args([*base_args, "--resume"]))
    err2 = capsys.readouterr().err
    assert len(fast_calls) > 0
    meta2 = json.loads(next(line for line in err2.splitlines() if line.startswith("[runtime] ")).removeprefix("[runtime] "))
    assert meta2["fast_causal_attn"] is True


def test_d3a_float64_fast_causal_attn_4_padded_trials_4_sinks_lora_and_bin50_perturbation():
    backbone = _make_tiny_backbone(max_source_positions=160, encoder_layers=2, heads=4, attn_implementation="sdpa")
    model_fast = cw.CausalFettuccineWhisper(
        copy.deepcopy(backbone),
        widths=TINY_WIDTHS,
        in_channels=TINY_IN_CHANNELS,
        prefix_sink_bins=4,
        unet_causal_mode="frame_ln",
        lookahead_bins=0,
    ).double().eval()
    model_fast.set_lora(True)
    with torch.no_grad():
        model_fast.prefix_sink.normal_(mean=0.1, std=0.25)
        for m in model_fast.whisper.model.encoder.modules():
            if isinstance(m, cw.LoRAProjection):
                m.a.weight.normal_(std=0.1)
                m.b.weight.normal_(std=0.08)

    model_dense = copy.deepcopy(model_fast)
    model_dense.fast_causal_attn = False

    torch.manual_seed(314)
    lengths = (23, 64, 80, 95)
    xs_fast = [torch.randn(L, TINY_IN_CHANNELS, dtype=torch.float64, requires_grad=True) for L in lengths]
    xs_dense = [x.detach().clone().requires_grad_(True) for x in xs_fast]

    out_fast = model_fast.encode(xs_fast, apply_jitter=False).last_hidden_state
    out_dense = model_dense.encode(xs_dense, apply_jitter=False).last_hidden_state
    torch.testing.assert_close(out_fast, out_dense, rtol=1e-13, atol=1e-13)
    for b, L in enumerate(lengths):
        if 4 + L < out_fast.shape[1]:
            assert out_fast[b, 4 + L :].abs().max().item() == 0.0

    upstream = torch.randn_like(out_fast)
    (out_fast * upstream).sum().backward()
    (out_dense * upstream).sum().backward()
    for xf, xd in zip(xs_fast, xs_dense, strict=True):
        torch.testing.assert_close(xf.grad, xd.grad, rtol=1e-13, atol=1e-13)
    for (name, pf), (_, pd) in zip(cw.learned_parameters(model_fast), cw.learned_parameters(model_dense), strict=True):
        if pf.grad is not None or pd.grad is not None:
            torch.testing.assert_close(pf.grad, pd.grad, rtol=1e-13, atol=1e-13, msg=name)

    # Perturbation at bin 50 across all trials with len > 50 must leave sinks 0..3 and bins 0..49 bit-for-bit unchanged!
    with torch.no_grad():
        xs_clean = [x.detach().clone() for x in xs_fast]
        xs_pert = [x.detach().clone() for x in xs_fast]
        for x in xs_pert:
            if len(x) > 50:
                x[50:] = x[50:] * -19.0 + 777.0
        clean_h = model_fast.encode(xs_clean, apply_jitter=False).last_hidden_state
        pert_h = model_fast.encode(xs_pert, apply_jitter=False).last_hidden_state
        for b, L in enumerate(lengths):
            safe_end = 4 + min(L, 50)
            assert (clean_h[b, :safe_end] - pert_h[b, :safe_end]).abs().max().item() == 0.0

    # Exact 0.0 fp64 future Jacobian wrt bin 50..L-1 across the 4-trial padded batch.
    xs_jac = [x.detach().clone().requires_grad_(True) for x in xs_fast]
    jac_h = model_fast.encode(xs_jac, apply_jitter=False).last_hidden_state
    pre50_sum = sum(jac_h[b, : 4 + min(L, 50)].sum() for b, L in enumerate(lengths))
    grads = torch.autograd.grad(pre50_sum, xs_jac)
    for g, L in zip(grads, lengths, strict=True):
        if L > 50:
            assert g[50:].abs().max().item() == 0.0


def test_d3b_length_bucket_mult_1_preserves_exact_batch_membership_and_rng_stream(tmp_path, monkeypatch):
    cache_path, align_npz = _make_variable_length_cache_and_alignments(tmp_path, in_channels=16, n_train=20, all_days=True)
    tiny_hf = tmp_path / "hf"
    make_tiny_whisper(tiny_hf)
    monkeypatch.setattr(cw, "WHISPER_WAIT_ID", 3)
    monkeypatch.setattr(causal_cli.align_mod, "HISTORICAL_MAX_DAY", {("brandman_2024_text", 16): 1})

    # 1. Frontier Teacher with word augmentations active (exercises both epoch order RNG and word_rng stream).
    f_steps: dict[int, list[list[tuple[int, tuple[int, ...], bytes]]]] = {0: [], 1: []}
    f_waste: dict[int, int] = {0: 0, 1: 0}
    orig_tb = fd.train_batch

    for mult in (0, 1):
        def spy_f(model, opt, trials, ys, prompt, micro_bs, dev, _m=mult, **kw):
            step_sig = [
                (len(x), tuple(y), x.detach().cpu().numpy().tobytes())
                for x, y in zip(trials, ys, strict=True)
            ]
            if _m == 1:
                keys = [(len(x), len(y)) for x, y in zip(trials, ys, strict=True)]
                assert keys == sorted(keys)
            f_steps[_m].append(step_sig)
            for lo in range(0, len(trials), micro_bs):
                sub = trials[lo : lo + micro_bs]
                f_waste[_m] += max(len(x) for x in sub) * len(sub) - sum(len(x) for x in sub)
            return orig_tb(model, opt, trials, ys, prompt, micro_bs, dev, **kw)

        with monkeypatch.context() as mp:
            mp.setattr(fd, "train_batch", spy_f)
            frontier_cli.run(frontier_cli.parser().parse_args([
                "--cache", str(cache_path), "--alignments", str(align_npz),
                "--out", str(tmp_path / f"f_d3b_{mult}"), "--all-days", "--hf-model", str(tiny_hf),
                "--adapter-widths", "16,8,8,8", "--epochs", "1", "--batch-size", "6", "--micro-batch-size", "2",
                "--word-warp-prob", "0.8", "--word-gain-sd", "0.4", "--word-crop-prob", "0.3",
                "--length-bucket-mult", str(mult), "--prefetch-batches", "0", "--max-tokens", "4",
                "--device", "cpu", "--val-only",
            ]))
    assert len(f_steps[0]) == len(f_steps[1]) == 4
    for step_0, step_1 in zip(f_steps[0], f_steps[1], strict=True):
        # Exact same 6 examples and bit-identical augmented spike bytes in every single step!
        assert sorted(step_0) == sorted(step_1)
    assert f_waste[1] < f_waste[0]

    # 2. Causal Dual-View Student (exercises [seed, epoch] RNG stream for jitter + crop sampling).
    c_steps: dict[int, list[list[tuple[int, tuple[int, ...], int, bytes]]]] = {0: [], 1: []}
    c_waste: dict[int, int] = {0: 0, 1: 0}
    orig_dvb = causal_cli.train_dual_view_batch

    for mult in (0, 1):
        def spy_c(model, opt, examples, prompt, micro_bs, dev, _m=mult, **kw):
            step_sig = [
                (len(ex["spikes"]), tuple(ex["target"]), int(ex["crop_bins"]), ex["spikes"].detach().cpu().numpy().tobytes())
                for ex in examples
            ]
            if _m == 1:
                keys = [(len(ex["spikes"]), len(ex["target"])) for ex in examples]
                assert keys == sorted(keys)
            c_steps[_m].append(step_sig)
            for lo in range(0, len(examples), micro_bs):
                sub = examples[lo : lo + micro_bs]
                c_waste[_m] += max(len(ex["spikes"]) for ex in sub) * len(sub) - sum(len(ex["spikes"]) for ex in sub)
            return orig_dvb(model, opt, examples, prompt, micro_bs, dev, **kw)

        with monkeypatch.context() as mp:
            mp.setattr(causal_cli, "train_dual_view_batch", spy_c)
            causal_cli.run(causal_cli.parser().parse_args([
                "--cache", str(cache_path), "--alignments", str(align_npz),
                "--out", str(tmp_path / f"c_d3b_{mult}"), "--all-days", "--hf-model", str(tiny_hf),
                "--adapter-widths", "16,8,8,8", "--stop-token", "nocaptions", "--dual-view-crop-weight", "0.25",
                "--full-jitter-max", "4", "--prefix-sink-bins", "4", "--unet-causal-mode", "frame_ln",
                "--max-source-positions", "512", "--max-epochs", "1", "--batch-size", "6", "--micro-batch-size", "2",
                "--length-bucket-mult", str(mult), "--prefetch-batches", "0", "--max-tokens", "4",
                "--prefix-eval-max-trials", "2", "--device", "cpu", "--val-only",
            ]))
    assert len(c_steps[0]) == len(c_steps[1]) == 4
    for step_0, step_1 in zip(c_steps[0], c_steps[1], strict=True):
        assert sorted(step_0) == sorted(step_1)
    assert c_waste[1] < c_waste[0]


def test_d3c_legacy_nonfused_adamw_resumes_into_fused_with_exact_zero_weight_diff(tmp_path):
    torch.manual_seed(404)
    m_legacy = fw.FettuccineWhisper(_make_tiny_backbone(), TINY_WIDTHS, in_channels=TINY_IN_CHANNELS)
    m_fused_native = copy.deepcopy(m_legacy)
    m_resumed_fused = copy.deepcopy(m_legacy)

    opt_legacy = fw.AdamWTwoStage(m_legacy, epochs=10, lora_start_epoch=0, fused=None)
    opt_fused_native = fw.AdamWTwoStage(m_fused_native, epochs=10, lora_start_epoch=0, fused=True)
    assert opt_legacy.defaults["fused"] is None
    assert opt_fused_native.defaults["fused"] is True

    xs0 = [torch.randn(24, TINY_IN_CHANNELS), torch.randn(40, TINY_IN_CHANNELS)]
    ys = [[5, TINY_EOS], [6, 7, TINY_EOS]]
    torch.manual_seed(11); m_legacy.loss(xs0, ys, TINY_PROMPT).backward(); opt_legacy.step()
    torch.manual_seed(11); m_fused_native.loss(xs0, ys, TINY_PROMPT).backward(); opt_fused_native.step()

    ckpt_path = tmp_path / "legacy_nonfused_last.pt"
    torch.save({"model": fd.learned_state(m_legacy), "optimizer": opt_legacy.state_dict()}, ckpt_path)
    loaded = torch.load(ckpt_path, weights_only=True)
    assert all(pg["fused"] is None for pg in loaded["optimizer"]["param_groups"])

    fd.restore(m_resumed_fused, loaded["model"])
    opt_resumed = fw.AdamWTwoStage(m_resumed_fused, epochs=10, lora_start_epoch=0, fused=True)
    opt_resumed.load_state_dict(loaded["optimizer"])
    assert opt_resumed.defaults["fused"] is True
    assert all(pg["fused"] is True for pg in opt_resumed.param_groups)

    xs1 = [torch.randn(32, TINY_IN_CHANNELS), torch.randn(16, TINY_IN_CHANNELS)]
    for mdl, opt in ((m_legacy, opt_legacy), (m_fused_native, opt_fused_native), (m_resumed_fused, opt_resumed)):
        opt.set_epoch(1)
        opt.zero_grad(set_to_none=True)
        torch.manual_seed(22)
        mdl.loss(xs1, ys, TINY_PROMPT).backward()
        opt.step()

    assert all(pg["fused"] is True for pg in opt_resumed.param_groups)
    max_diff_vs_native = max(
        (p_res - p_nat).abs().max().item()
        for p_res, p_nat in zip(m_resumed_fused.parameters(), m_fused_native.parameters(), strict=True)
    )
    max_diff_vs_legacy = max(
        (p_res - p_leg).abs().max().item()
        for p_res, p_leg in zip(m_resumed_fused.parameters(), m_legacy.parameters(), strict=True)
    )
    assert max_diff_vs_native == 0.0
    assert max_diff_vs_legacy == 0.0


def test_d4_restore_and_ema_reject_broadcastable_shape_mismatches():
    c_mdl = _make_tiny_model()
    c_orig = cw.learned_state(c_mdl)
    bad_c = copy.deepcopy(c_orig)
    bad_c["adapter.project.weight"] = torch.ones(1, 1, 1)
    with pytest.raises(ValueError, match="shape mismatch"):
        cw.restore(c_mdl, bad_c)
    assert_state_equal(cw.learned_state(c_mdl), c_orig)

    f_mdl = fw.FettuccineWhisper(_make_tiny_backbone(), TINY_WIDTHS, in_channels=TINY_IN_CHANNELS)
    f_orig = fd.learned_state(f_mdl)
    bad_f = copy.deepcopy(f_orig)
    bad_f["adapter.project.weight"] = torch.ones(1, 1, 1)
    with pytest.raises(ValueError, match="shape mismatch"):
        fd.restore(f_mdl, bad_f)
    assert_state_equal(fd.learned_state(f_mdl), f_orig)

    ema = fd.TeacherEMA(f_mdl, 0.99)
    with pytest.raises(ValueError, match="shape mismatch"):
        ema.load_state_dict(bad_f)


def test_d5_self_attn_hooks_bypass_fast_path_and_fire():
    model = cw.CausalFettuccineWhisper(
        _make_tiny_backbone(max_source_positions=64, encoder_layers=2, attn_implementation="sdpa"),
        widths=TINY_WIDTHS,
        in_channels=TINY_IN_CHANNELS,
        prefix_sink_bins=4,
        unet_causal_mode="frame_ln",
        lookahead_bins=0,
    ).eval()
    hook_hits = []
    handle = model.whisper.model.encoder.layers[0].self_attn.register_forward_hook(
        lambda _mod, _inp, _out: hook_hits.append(1)
    )
    try:
        out = model.encode([torch.randn(16, TINY_IN_CHANNELS), torch.randn(32, TINY_IN_CHANNELS)], apply_jitter=False)
        assert out.last_hidden_state.shape[0] == 2
        assert len(hook_hits) == 1
    finally:
        handle.remove()


def test_d6_periodic_finite_check_aborts_mid_epoch_before_remaining_steps(tmp_path, monkeypatch):
    cache_path, align_npz = _make_variable_length_cache_and_alignments(tmp_path, in_channels=16, n_train=8, all_days=True)
    tiny_hf = tmp_path / "hf"
    make_tiny_whisper(tiny_hf)
    monkeypatch.setattr(cw, "WHISPER_WAIT_ID", 3)
    monkeypatch.setattr(causal_cli.align_mod, "HISTORICAL_MAX_DAY", {("brandman_2024_text", 16): 1})
    monkeypatch.setattr(fd, "FINITE_CHECK_EVERY", 2)

    steps_executed = []
    orig_tb = fd.train_batch

    def inject_nan_step2(model, opt, trials, ys, prompt, micro_bs, dev, **kw):
        steps_executed.append(1)
        losses_t, gnorm_t = orig_tb(model, opt, trials, ys, prompt, micro_bs, dev, **kw)
        if len(steps_executed) == 2:
            gnorm_t = torch.tensor(float("nan"))
        return losses_t, gnorm_t

    with monkeypatch.context() as mp:
        mp.setattr(fd, "train_batch", inject_nan_step2)
        with pytest.raises(RuntimeError, match="non-finite"):
            frontier_cli.run(frontier_cli.parser().parse_args([
                "--cache", str(cache_path), "--out", str(tmp_path / "nan_f"), "--all-days",
                "--hf-model", str(tiny_hf), "--adapter-widths", "16,8,8,8", "--epochs", "1",
                "--batch-size", "2", "--micro-batch-size", "2", "--prefetch-batches", "0",
                "--max-tokens", "4", "--device", "cpu", "--val-only",
            ]))
    # 8 trials / batch_size 2 = 4 steps total, but periodic check at step 2 aborted immediately!
    assert len(steps_executed) == 2


def test_d7_learned_parameters_cached_across_ema_updates_and_invalidated_cleanly(monkeypatch):
    model = cw.CausalFettuccineWhisper(
        _make_tiny_backbone(max_source_positions=64, encoder_layers=2),
        widths=TINY_WIDTHS,
        in_channels=TINY_IN_CHANNELS,
        prefix_sink_bins=4,
        unet_causal_mode="frame_ln",
    )
    first = cw.learned_parameters(model)
    scan_calls = []
    orig_build = cw._build_learned_parameters

    def spy_build(raw_m):
        scan_calls.append(1)
        return orig_build(raw_m)

    monkeypatch.setattr(cw, "_build_learned_parameters", spy_build)
    ema = {"decay": 0.99, "weights": {n: p.detach().clone() for n, p in first}}
    for _ in range(5):
        causal_cli.update_ema(model, ema)
    assert len(scan_calls) == 0  # Zero parameter rescans during repeated EMA updates!

    model.set_lora(False)
    assert len(scan_calls) == 1
    assert all(not p.requires_grad for n, p in cw.learned_parameters(model) if n.endswith((".a.weight", ".b.weight")))

    model.double()
    after_double = cw.learned_parameters(model)
    assert len(scan_calls) == 2
    assert all(p.dtype == torch.float64 for _, p in after_double)


def test_d8_compile_targets_clean_encoder_stacks_including_frozen_teacher():
    # 1. Frozen 1500-bin teacher compiles full whisper.model.encoder cleanly without touching adapter/decoder.
    teacher = fw.FettuccineWhisper(
        _make_tiny_backbone(max_source_positions=1500, encoder_layers=2),
        widths=TINY_WIDTHS,
        in_channels=TINY_IN_CHANNELS,
    )
    teacher.configure("zero_shot", "off")
    teacher.eval().requires_grad_(False)
    teacher_ref = copy.deepcopy(teacher)
    fd.compile_for_training(teacher, backend="aot_eager")
    assert teacher.adapter._compiled_call_impl is None
    assert teacher.whisper.model.encoder._compiled_call_impl is not None
    assert all(layer._compiled_call_impl is None for layer in teacher.whisper.model.decoder.layers)

    xs = [torch.randn(120, TINY_IN_CHANNELS), torch.randn(340, TINY_IN_CHANNELS)]
    with torch.no_grad():
        torch.testing.assert_close(
            teacher.encode(xs).last_hidden_state,
            teacher_ref.encode(xs).last_hidden_state,
            rtol=1e-5, atol=1e-5,
        )

    # 2. Student CausalFettuccineWhisper compiles encoder layers + fast frame_ln path without compiling adapter/decoder.
    student = cw.CausalFettuccineWhisper(
        _make_tiny_backbone(max_source_positions=256, encoder_layers=2),
        widths=TINY_WIDTHS,
        in_channels=TINY_IN_CHANNELS,
        prefix_sink_bins=4,
        unet_causal_mode="frame_ln",
    ).eval()
    student_ref = copy.deepcopy(student)
    fd.compile_for_training(student, backend="aot_eager")
    assert student.adapter._compiled_call_impl is None
    assert "_compiled_fast_enc_layers" in student.__dict__
    assert all(layer._compiled_call_impl is None for layer in student.whisper.model.decoder.layers)
    s_xs = [torch.randn(19, TINY_IN_CHANNELS), torch.randn(47, TINY_IN_CHANNELS)]
    torch.testing.assert_close(
        student.encode(s_xs, apply_jitter=False).last_hidden_state,
        student_ref.encode(s_xs, apply_jitter=False).last_hidden_state,
        rtol=1e-5, atol=1e-5,
    )


def test_bonus_bundle_builder_deterministic_nonzero_mtime_and_tag(tmp_path):
    sys.path.insert(0, str(ROOT / "ops/paper1"))
    import build_p1_code_bundle as bb

    assert bb.parse_args(["--tag", "d1_d8_gate"]) == Path("/tmp/p1_full_audited_code_d1_d8_gate.tar.gz")
    m1 = bb.deterministic_content_mtime(b"def f(): return 1\n")
    m2 = bb.deterministic_content_mtime(b"def f(): return 2\n")  # identical byte length!
    assert m1 > 0 and m2 > 0 and m1 != m2

    b1 = bb.build_bundle(tmp_path / "b1.tar.gz")
    b2 = bb.build_bundle(tmp_path / "b2.tar.gz")
    assert b1.read_bytes() == b2.read_bytes()


# ------------------------------------------------------------------ 8. Top-K Gather KD & Separate Teacher CE/CTC Logging (speedup_rc2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_top64_gather_kd_finite_fp32_bf16_excludes_specials_and_concentrates_gradient(dtype):
    torch.manual_seed(2027)
    n_lex, vocab_size, k, temp = 7, 51865, 64, 2.0

    # Extreme logit range [-140, +140] where masked_fill(-inf) or bf16 softmax causes 0 * -inf = NaN,
    # and make special/timestamp tokens >= 50256 huge (+1000) on teacher to prove they are strictly excluded!
    raw_student = (torch.randn(n_lex, vocab_size) * 45.0).to(dtype).detach().requires_grad_(True)
    raw_teacher = (torch.randn(n_lex, vocab_size) * 45.0).to(dtype)
    with torch.no_grad():
        raw_teacher[:, 50256:] = 1000.0

    loss_topk = causal_cli._kd_logit_kl_loss(raw_student, raw_teacher, temp=temp, lexical=n_lex, top_k=k)
    assert loss_topk.dtype == torch.float32
    assert torch.isfinite(loss_topk) and loss_topk.item() > 0.0

    loss_topk.backward()
    grad = raw_student.grad
    assert grad is not None and bool(torch.isfinite(grad).all().item())

    # Verify >= 50256 received EXACT 0.0 gradient and 100% of gradient is concentrated on the top-64 lexical indices!
    assert grad[:, 50256:].abs().max().item() == 0.0
    _, expected_idx = torch.topk(raw_teacher.float()[:, :50256], k=k, dim=-1)
    assert int(expected_idx.max().item()) < 50256
    in_topk_mask = torch.zeros((n_lex, vocab_size), dtype=torch.bool)
    in_topk_mask.scatter_(1, expected_idx, True)
    assert grad[~in_topk_mask].abs().max().item() == 0.0
    assert grad[in_topk_mask].abs().max().item() > 0.0

    # Verify exact match with explicit batchmean formula and microbatch-split additivity!
    s_f = raw_student.detach().float()
    t_top, idx = torch.topk(raw_teacher.float()[:, :50256], k=k, dim=-1)
    s_top = torch.gather(s_f, dim=-1, index=idx)
    ref_batchmean = F.kl_div(
        F.log_softmax(s_top / temp, dim=-1),
        F.softmax(t_top / temp, dim=-1),
        reduction="batchmean",
    ) * (temp ** 2)
    torch.testing.assert_close(loss_topk, ref_batchmean, rtol=1e-6, atol=1e-6)

    part1 = causal_cli._kd_logit_kl_loss(raw_student.detach()[:3], raw_teacher[:3], temp=temp, lexical=n_lex, top_k=k)
    part2 = causal_cli._kd_logit_kl_loss(raw_student.detach()[3:], raw_teacher[3:], temp=temp, lexical=n_lex, top_k=k)
    torch.testing.assert_close(part1 + part2, loss_topk.detach(), rtol=1e-6, atol=1e-6)

    # Also verify train_dual_view_batch and conversation_kd exercise kd_top_k=64 cleanly end-to-end.
    student = cw.CausalFettuccineWhisper(
        _make_tiny_backbone(max_source_positions=128, encoder_layers=1),
        widths=TINY_WIDTHS,
        in_channels=TINY_IN_CHANNELS,
        prefix_sink_bins=4,
        unet_causal_mode="frame_ln",
        stop_mode="nocaptions",
        wait_token_id=TINY_WAIT,
    )
    teacher = fw.FettuccineWhisper(
        _make_tiny_backbone(max_source_positions=128, encoder_layers=1),
        widths=TINY_WIDTHS,
        in_channels=TINY_IN_CHANNELS,
    ).eval().requires_grad_(False)
    opt = causal_cli.PilotAdamW(student, 5, 0, 4e-4)
    s0 = torch.randn(32, TINY_IN_CHANNELS)
    ex_conv = [
        dict(
            spikes=s0, target=[10, 11, TINY_EOS], crop_bins=16, crop_target=[TINY_WAIT],
            ctc_target=[2, 3], active_bins=(0, 24), standard=True, kd_sources={0: s0},
            kd_spans=[(0, 0, 16, 0)], jitter=False,
        ),
    ]
    dec_b = causal_cli.prepare_decoder_batches(ex_conv, 1, TINY_PROMPT, TINY_PAD, 32, 0.25, torch.device("cpu"))
    stats_conv = causal_cli.train_dual_view_batch(
        student, opt, ex_conv, TINY_PROMPT, 1, torch.device("cpu"),
        crop_weight=0.25, lambda_ctc=0.3, silence_ctc_weight=0.2,
        teacher=teacher, kd_hidden_weight=0.1, kd_hidden_lag_bins=4,
        kd_logit_weight=0.35, kd_temp=2.0, kd_top_k=64, decoder_batches=dec_b,
    )
    assert np.isfinite(stats_conv["kd_logit_loss"]) and stats_conv["kd_logit_loss"] > 0.0


def test_kd_top_k_0_legacy_parity_and_64_run_id_resume_lock(tmp_path, monkeypatch, capsys):
    cache_path, align_npz = _make_variable_length_cache_and_alignments(tmp_path, in_channels=16, n_train=6, all_days=True)
    tiny_hf = tmp_path / "hf"
    make_tiny_whisper(tiny_hf)
    monkeypatch.setattr(cw, "WHISPER_WAIT_ID", 3)
    monkeypatch.setattr(causal_cli.align_mod, "HISTORICAL_MAX_DAY", {("brandman_2024_text", 16): 1})

    # Negative --kd-top-k rejected immediately.
    with pytest.raises(ValueError, match="kd_top_k"):
        causal_cli.run(causal_cli.parser().parse_args([
            "--out", str(tmp_path / "bad_k"), "--cache", "unused.h5", "--alignments", "a.npz", "--kd-top-k", "-1",
        ]))

    # Train a 1-epoch tiny teacher checkpoint so student KD exercises real teacher logits.
    teacher_dir = tmp_path / "teacher"
    frontier_cli.run(frontier_cli.parser().parse_args([
        "--cache", str(cache_path), "--out", str(teacher_dir), "--all-days", "--hf-model", str(tiny_hf),
        "--adapter-widths", "16,8,8,8", "--epochs", "1", "--batch-size", "3", "--micro-batch-size", "3",
        "--prefetch-batches", "0", "--max-tokens", "4", "--device", "cpu", "--val-only",
    ]))
    capsys.readouterr()

    common = [
        "--cache", str(cache_path), "--alignments", str(align_npz), "--all-days", "--hf-model", str(tiny_hf),
        "--adapter-widths", "16,8,8,8", "--stop-token", "nocaptions", "--prefix-sink-bins", "4",
        "--unet-causal-mode", "frame_ln", "--max-source-positions", "256", "--max-epochs", "2",
        "--teacher-ckpt", str(teacher_dir / "BEST.pt"), "--kd-logit-weight", "0.35", "--kd-temp", "2.0",
        "--batch-size", "3", "--micro-batch-size", "3", "--prefetch-batches", "0",
        "--max-tokens", "4", "--prefix-eval-max-trials", "2", "--device", "cpu", "--val-only",
    ]

    class StopEp0(Exception):
        pass

    orig_sync = causal_cli.write_sync_meta

    def stop_ep0(out_p, state_d, **kw):
        res = orig_sync(out_p, state_d, **kw)
        if res[0] == 0:
            raise StopEp0
        return res

    dir_default = tmp_path / "s_default"
    dir_k0 = tmp_path / "s_k0"
    dir_k64 = tmp_path / "s_k64"
    with monkeypatch.context() as mp:
        mp.setattr(causal_cli, "write_sync_meta", stop_ep0)
        with pytest.raises(StopEp0):
            causal_cli.run(causal_cli.parser().parse_args([*common, "--out", str(dir_default)]))
        with pytest.raises(StopEp0):
            causal_cli.run(causal_cli.parser().parse_args([*common, "--out", str(dir_k0), "--kd-top-k", "0"]))
        with pytest.raises(StopEp0):
            causal_cli.run(causal_cli.parser().parse_args([*common, "--out", str(dir_k64), "--kd-top-k", "64"]))

    err_lines = [line for line in capsys.readouterr().err.splitlines() if line.startswith("[runtime] ")]
    assert [json.loads(line.removeprefix("[runtime] "))["kd_top_k"] for line in err_lines] == [0, 0, 64]

    # 1. --kd-top-k 0 omits kd_top_k from run.json["settings"] and matches omitted flag bit-for-bit (run_id & weights)!
    info_def = fd.read_run_info(dir_default)
    info_k0 = fd.read_run_info(dir_k0)
    info_k64 = fd.read_run_info(dir_k64)
    assert "kd_top_k" not in info_def["settings"]
    assert "kd_top_k" not in info_k0["settings"]
    assert info_k64["settings"]["kd_top_k"] == 64

    id_def = json.loads((dir_default / "sync_meta.json").read_text())["run_id"]
    id_k0 = json.loads((dir_k0 / "sync_meta.json").read_text())["run_id"]
    id_k64 = json.loads((dir_k64 / "sync_meta.json").read_text())["run_id"]
    assert id_def == id_k0
    assert id_k64 != id_def
    assert_state_equal(
        torch.load(dir_default / "LAST.pt", weights_only=True)["model"],
        torch.load(dir_k0 / "LAST.pt", weights_only=True)["model"],
    )

    # 2. --kd-top-k > 0 is strictly locked on --resume in both directions.
    with pytest.raises(ValueError, match="Resume settings"):
        causal_cli.run(causal_cli.parser().parse_args([*common, "--out", str(dir_default), "--resume", "--kd-top-k", "64"]))
    for bad_k in ("0", "16"):
        with pytest.raises(ValueError, match="Resume settings"):
            causal_cli.run(causal_cli.parser().parse_args([*common, "--out", str(dir_k64), "--resume", "--kd-top-k", bad_k]))

    # Matching --kd-top-k 64 (and legacy 0) resume cleanly to Epoch 2!
    causal_cli.run(causal_cli.parser().parse_args([*common, "--out", str(dir_k64), "--resume", "--kd-top-k", "64"]))
    causal_cli.run(causal_cli.parser().parse_args([*common, "--out", str(dir_default), "--resume"]))
    assert json.loads((dir_k64 / "sync_meta.json").read_text())["epoch"] == 1
    assert json.loads((dir_default / "sync_meta.json").read_text())["epoch"] == 1


def test_frontier_teacher_logs_separate_ce_loss_and_ctc_loss_without_run_id_change(tmp_path):
    cache_path, _ = _make_variable_length_cache_and_alignments(tmp_path, in_channels=16, n_train=6, all_days=True)
    tiny_hf = tmp_path / "hf"
    make_tiny_whisper(tiny_hf)

    common = [
        "--cache", str(cache_path), "--all-days", "--hf-model", str(tiny_hf),
        "--adapter-widths", "16,8,8,8", "--epochs", "1", "--batch-size", "4", "--micro-batch-size", "2",
        "--prefetch-batches", "0", "--max-tokens", "4", "--device", "cpu", "--val-only",
    ]

    # 1. With aux_ctc_weight = 0.25 (char28): ce_loss > 0, ctc_loss > 0, and loss == ce_loss + 0.25 * ctc_loss!
    out_ctc = tmp_path / "f_with_ctc"
    frontier_cli.run(frontier_cli.parser().parse_args([
        *common, "--out", str(out_ctc), "--aux-ctc-type", "char28", "--aux-ctc-weight", "0.25",
    ]))
    rec_ctc = json.loads((out_ctc / "log.jsonl").read_text())
    assert rec_ctc["ce_loss"] > 0.0 and rec_ctc["ctc_loss"] > 0.0
    assert rec_ctc["loss"] == pytest.approx(rec_ctc["ce_loss"] + 0.25 * rec_ctc["ctc_loss"], rel=1e-6, abs=1e-6)

    # 2. With aux_ctc_weight = 0.0: ctc_loss == 0.0 and ce_loss == loss!
    out_ce = tmp_path / "f_ce_only"
    frontier_cli.run(frontier_cli.parser().parse_args([*common, "--out", str(out_ce)]))
    rec_ce = json.loads((out_ce / "log.jsonl").read_text())
    assert rec_ce["ctc_loss"] == 0.0
    assert rec_ce["ce_loss"] == pytest.approx(rec_ce["loss"], rel=1e-7, abs=1e-7)


# ------------------------------------------------------------------ 9. v2f Upgrades: Group LRs, Teacher Warm-Start, Bidir Hidden-KD Lag, CoreML & Causality (speedup_rc3)


def test_v2f_group_lrs_schedule_ln_zero_wd_legacy_parity_and_resume_lock(tmp_path, monkeypatch):
    # 1. Direct CausalGroupAdamW schedule, encoder-LN zero weight decay, and frozen-group EMA safety.
    student = cw.CausalFettuccineWhisper(
        _make_tiny_backbone(max_source_positions=128, encoder_layers=2),
        widths=TINY_WIDTHS,
        in_channels=TINY_IN_CHANNELS,
        prefix_sink_bins=4,
        unet_causal_mode="frame_ln",
        lora_rank=8,
        lora_targets="attn_mlp",
        unfreeze_encoder_ln=True,
    )
    assert student.lora_targets == "attn_ffn"
    opt = causal_cli.CausalGroupAdamW(
        student,
        epochs=8,
        lora_start_epoch=2,
        lr_adapter=3.0e-4,
        lr_lora=1.5e-4,
        lr_min=1.0e-6,
        warmup_epochs=2,
        weight_decay=0.1,
        fused=False,
    )
    assert len(opt.param_groups) == 3
    assert opt.param_groups[0]["weight_decay"] == pytest.approx(0.1)
    assert opt.param_groups[1]["weight_decay"] == pytest.approx(0.1)
    assert opt.param_groups[2]["weight_decay"] == 0.0

    ema = {"decay": 0.5, "weights": {n: p.detach().clone() + 1.0 for n, p in cw.learned_parameters(student)}}
    # Epochs 0 and 1: adapter warms up linearly; LoRA and unfrozen encoder LN stay frozen at lr=0.0!
    for ep, exp_ad in ((0, 1.5e-4), (1, 3.0e-4)):
        lr_ad = opt.set_epoch(ep)
        assert lr_ad == pytest.approx(exp_ad)
        assert opt.param_groups[1]["lr"] == 0.0
        assert opt.param_groups[2]["lr"] == 0.0
        assert all(not p.requires_grad for p in opt.param_groups[1]["params"])
        assert all(not p.requires_grad for p in opt.param_groups[2]["params"])
        causal_cli.update_ema(student, ema)

    # Frozen LoRA and frozen encoder-LN EMA shadows must NOT have been pulled toward unadapted weights before Ep 2!
    for name, param in cw.learned_parameters(student):
        if name.endswith((".a.weight", ".b.weight")) or ("whisper.model.encoder." in name and "_norm." in name):
            torch.testing.assert_close(ema["weights"][name], param.detach() + 1.0)

    # Epochs 2 and 3: LoRA and encoder LN unfreeze and run their OWN independent 2-epoch linear warmup!
    for ep, exp_lora in ((2, 0.75e-4), (3, 1.5e-4)):
        opt.set_epoch(ep)
        assert opt.param_groups[1]["lr"] == pytest.approx(exp_lora)
        assert opt.param_groups[2]["lr"] == pytest.approx(exp_lora)
        assert all(p.requires_grad for p in opt.param_groups[1]["params"])
        assert all(p.requires_grad for p in opt.param_groups[2]["params"])

    # Final epoch cosine decay lands cleanly on lr_min without underflowing below lr_min.
    opt.set_epoch(7)
    assert opt.param_groups[0]["lr"] == pytest.approx(1.0e-6)
    assert opt.param_groups[1]["lr"] == pytest.approx(1.0e-6)

    # 2. End-to-end CLI parity when omitted vs locked run.json/run_id + log.jsonl["lr_lora"] when enabled.
    cache_path, align_npz = _make_variable_length_cache_and_alignments(tmp_path, in_channels=16, n_train=4, all_days=True)
    tiny_hf = tmp_path / "hf"
    make_tiny_whisper(tiny_hf)
    monkeypatch.setattr(cw, "WHISPER_WAIT_ID", 3)
    monkeypatch.setattr(causal_cli.align_mod, "HISTORICAL_MAX_DAY", {("brandman_2024_text", 16): 1})

    for bad_flags in (
        ["--lr-max", "3e-4", "--lr-lora", "0"],
        ["--lr-max", "3e-4", "--lr-lora", "1e-6", "--lr-min", "1e-5"],
        ["--lr-max", "3e-4", "--weight-decay", "-0.1"],
    ):
        with pytest.raises(ValueError, match="Invalid adapter/LoRA learning rate|weight decay|minimum"):
            causal_cli.run(causal_cli.parser().parse_args([
                "--out", str(tmp_path / "bad_opt"), "--cache", str(cache_path), "--alignments", str(align_npz),
                "--all-days", "--hf-model", str(tiny_hf), *bad_flags,
            ]))

    common = [
        "--cache", str(cache_path), "--alignments", str(align_npz), "--all-days", "--hf-model", str(tiny_hf),
        "--adapter-widths", "16,8,8,8", "--stop-token", "nocaptions", "--prefix-sink-bins", "4",
        "--unet-causal-mode", "frame_ln", "--max-source-positions", "256", "--lora-start-epoch", "1",
        "--lr-max", "3e-4", "--warmup-epochs", "1", "--batch-size", "2", "--micro-batch-size", "2",
        "--prefetch-batches", "0", "--max-tokens", "4", "--prefix-eval-max-trials", "2", "--device", "cpu", "--val-only",
    ]

    class StopAfterEp0(Exception):
        pass

    orig_sync = causal_cli.write_sync_meta

    def stop_ep0(out_p, state_d, **kw):
        res = orig_sync(out_p, state_d, **kw)
        if res[0] == 0:
            raise StopAfterEp0
        return res

    dir_legacy = tmp_path / "opt_legacy"
    with monkeypatch.context() as mp:
        mp.setattr(causal_cli, "write_sync_meta", stop_ep0)
        with pytest.raises(StopAfterEp0):
            causal_cli.run(causal_cli.parser().parse_args([*common, "--out", str(dir_legacy), "--max-epochs", "2"]))
    info_leg = fd.read_run_info(dir_legacy)
    for key in ("lr_lora", "lr_min", "weight_decay", "init_from_teacher"):
        assert key not in info_leg["settings"]
    rec_leg = json.loads((dir_legacy / "log.jsonl").read_text())
    assert "lr_lora" not in rec_leg

    dir_grp = tmp_path / "opt_group"
    grp_flags = ["--lr-lora", "1.5e-4", "--lr-min", "1e-6", "--weight-decay", "0.08", "--unfreeze-encoder-ln"]
    with monkeypatch.context() as mp:
        mp.setattr(causal_cli, "write_sync_meta", stop_ep0)
        with pytest.raises(StopAfterEp0):
            causal_cli.run(causal_cli.parser().parse_args([*common, "--out", str(dir_grp), "--max-epochs", "2", *grp_flags]))
    info_grp = fd.read_run_info(dir_grp)
    assert info_grp["settings"]["lr_lora"] == pytest.approx(1.5e-4)
    assert info_grp["settings"]["lr_min"] == pytest.approx(1.0e-6)
    assert info_grp["settings"]["weight_decay"] == pytest.approx(0.08)
    id_leg = json.loads((dir_legacy / "sync_meta.json").read_text())["run_id"]
    id_grp = json.loads((dir_grp / "sync_meta.json").read_text())["run_id"]
    assert id_leg != id_grp
    rec_ep0 = json.loads((dir_grp / "log.jsonl").read_text())
    assert rec_ep0["lr"] == pytest.approx(3.0e-4) and rec_ep0["lr_lora"] == 0.0

    # Changing or omitting any locked optimizer flag on --resume must fail immediately!
    for bad_resume in (
        ["--lr-min", "1e-6", "--weight-decay", "0.08", "--unfreeze-encoder-ln"],
        ["--lr-lora", "2.0e-4", "--lr-min", "1e-6", "--weight-decay", "0.08", "--unfreeze-encoder-ln"],
        ["--lr-lora", "1.5e-4", "--lr-min", "1e-5", "--weight-decay", "0.08", "--unfreeze-encoder-ln"],
        ["--lr-lora", "1.5e-4", "--lr-min", "1e-6", "--weight-decay", "0.10", "--unfreeze-encoder-ln"],
    ):
        with pytest.raises(ValueError, match="Resume settings"):
            causal_cli.run(causal_cli.parser().parse_args([
                *common, "--out", str(dir_grp), "--max-epochs", "2", "--resume", *bad_resume,
            ]))

    # Matching flags resume cleanly to Epoch 2, where LoRA unfreezes at lr_lora == 1.5e-4!
    causal_cli.run(causal_cli.parser().parse_args([
        *common, "--out", str(dir_grp), "--max-epochs", "2", "--resume", *grp_flags,
    ]))
    rows_grp = [json.loads(line) for line in (dir_grp / "log.jsonl").read_text().splitlines()]
    assert len(rows_grp) == 2 and rows_grp[1]["lr_lora"] == pytest.approx(1.5e-4)


def test_v2f_init_from_teacher_modes_rank_expansion_ema_and_resume_locks(tmp_path, monkeypatch):
    # Use 256 channels (2x128 physical blocks) so shift_scale_ortho day_input is exercised cleanly!
    cache_path, align_npz = _make_variable_length_cache_and_alignments(tmp_path, in_channels=256, n_train=4, all_days=True)
    tiny_hf = tmp_path / "hf"
    make_tiny_whisper(tiny_hf)
    monkeypatch.setattr(cw, "WHISPER_WAIT_ID", 3)
    monkeypatch.setattr(causal_cli.align_mod, "HISTORICAL_MAX_DAY", {("brandman_2024_text", 256): 1})
    monkeypatch.setattr(fd, "phoneme_ctc_encoder", lambda: (lambda text: [1, 2, 3] if text else []))
    monkeypatch.setattr(frontier_cli, "ctc_encoder", lambda kind, **kw: (lambda text: [1, 2, 3]))

    # Train 1-epoch offline Frontier Teacher with shift_scale_ortho day_input, phoneme41 aux_ctc, lora_rank=4, EMA!
    teacher_dir = tmp_path / "teacher_r4"
    frontier_cli.run(frontier_cli.parser().parse_args([
        "--cache", str(cache_path), "--out", str(teacher_dir), "--all-days", "--hf-model", str(tiny_hf),
        "--adapter-widths", "16,8,8,8", "--lora-rank", "4", "--lora-start-epoch", "0",
        "--day-input-mode", "shift_scale_ortho", "--day-identity-dropout", "0.0",
        "--aux-ctc-type", "phoneme41", "--aux-ctc-weight", "0.25", "--ema-decay", "0.9",
        "--epochs", "1", "--batch-size", "2", "--micro-batch-size", "2",
        "--prefetch-batches", "0", "--max-tokens", "4", "--device", "cpu", "--val-only",
    ]))
    teacher_best = teacher_dir / "BEST.pt"
    t_ckpt, t_sha = fd.load_checkpoint(teacher_best)
    t_weights = {fd.clean_param_name(k): v for k, v in (t_ckpt.get("ema") or t_ckpt["model"]).items()}
    # Perturb teacher weights deterministically so every copied group is unmistakably distinct from fresh causal init.
    for k, v in t_weights.items():
        if k.startswith(("day_input.", "aux_ctc.")) or k.endswith((".a.weight", ".b.weight")):
            v.add_(0.125)
    fd.save_checkpoint(teacher_best, dict(t_ckpt, model=t_weights))
    _, t_sha = fd.load_checkpoint(teacher_best)

    with h5py.File(cache_path, "r") as f:
        tr, va = fd.CacheSplit(f, "train"), fd.CacheSplit(f, "val")
        manifest = fd.manifest(tr, va, all_days=True)

    def make_student(rank: int = 8):
        torch.manual_seed(77)
        return cw.CausalFettuccineWhisper(
            _make_tiny_backbone(max_source_positions=256, encoder_layers=1),
            widths=(16, 8, 8, 8),
            in_channels=256,
            prefix_sink_bins=4,
            unet_causal_mode="frame_ln",
            stop_mode="nocaptions",
            wait_token_id=3,
            day_input_mode="shift_scale_ortho",
            day_ids=manifest["past"],
            aux_phoneme_ctc_weight=0.1,
            lora_rank=rank,
            lora_targets="attn_mlp",  # exercises attn_mlp -> attn_ffn normalization + FFN superset handling
        )

    fresh = make_student(rank=8)
    fresh_state = cw.learned_state(fresh)

    # 1. Mode "day_only": copies ONLY day_input.*, leaves phoneme_ctc_head.* and LoRA untouched!
    s_day = make_student(rank=8)
    info_day = causal_cli.warm_start_from_teacher(s_day, teacher_best, "day_only", tmp_path / "d1", False, manifest)
    assert info_day is not None and info_day["copied"]["day_input_tensors"] > 0
    assert info_day["copied"]["phoneme_ctc_tensors"] == 0 and info_day["copied"]["lora_pairs"] == 0
    s_day_state = cw.learned_state(s_day)
    for k, v in s_day_state.items():
        if k.startswith("day_input."):
            torch.testing.assert_close(v, t_weights[k])
        else:
            torch.testing.assert_close(v, fresh_state[k])

    # 2. Mode "day_ctc": copies day_input.* AND aux_ctc.* -> phoneme_ctc_head.*, leaves LoRA untouched!
    s_ctc = make_student(rank=8)
    info_ctc = causal_cli.warm_start_from_teacher(s_ctc, teacher_best, "day_ctc", tmp_path / "d2", False, manifest)
    assert info_ctc is not None and info_ctc["copied"]["phoneme_ctc_tensors"] == 2 and info_ctc["copied"]["lora_pairs"] == 0
    s_ctc_state = cw.learned_state(s_ctc)
    torch.testing.assert_close(s_ctc_state["phoneme_ctc_head.weight"], t_weights["aux_ctc.weight"])
    torch.testing.assert_close(s_ctc_state["phoneme_ctc_head.bias"], t_weights["aux_ctc.bias"])

    # 3. Mode "all" with rank expansion (teacher rank 4 -> student rank 8) + target superset (attn -> attn_ffn):
    s_all = make_student(rank=8)
    info_all = causal_cli.warm_start_from_teacher(s_all, teacher_best, "all", tmp_path / "d3", False, manifest)
    assert info_all is not None
    assert info_all["copied"]["lora_pairs"] == 4 and info_all["copied"]["lora_pairs_rank_expanded"] == 4
    s_all_state = cw.learned_state(s_all)
    for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
        ka = f"whisper.model.encoder.layers.0.self_attn.{proj}.a.weight"
        kb = f"whisper.model.encoder.layers.0.self_attn.{proj}.b.weight"
        # Exact functional delta equivalence B_s @ A_s == B_t @ A_t at Step 0, while extra rank rows s_a[4:] stay live!
        torch.testing.assert_close(
            s_all_state[kb].double() @ s_all_state[ka].double(),
            t_weights[kb].double() @ t_weights[ka].double(),
            rtol=0.0, atol=1e-12,
        )
        assert s_all_state[ka][4:].abs().max().item() > 0.0
        assert s_all_state[kb][:, 4:].abs().max().item() == 0.0
    for ffn in ("fc1", "fc2"):
        # Teacher lacked FFN LoRA -> student keeps clean causal (Kaiming, 0) initialization!
        torch.testing.assert_close(
            s_all_state[f"whisper.model.encoder.layers.0.{ffn}.a.weight"],
            fresh_state[f"whisper.model.encoder.layers.0.{ffn}.a.weight"],
        )
        assert s_all_state[f"whisper.model.encoder.layers.0.{ffn}.b.weight"].abs().max().item() == 0.0
    # Causal adapter.* and encoder ctc_head.* remain fresh causal init!
    for k in ("adapter.project.weight", "ctc_head.1.weight"):
        torch.testing.assert_close(s_all_state[k], fresh_state[k])

    # Prove extra rank columns B[:, 4:] receive LIVE non-zero gradients on Step 1 (no zero-saddle point!).
    s_all.train()
    s_all.set_lora(True)
    enc_out = s_all.encode([torch.randn(32, 256)], apply_jitter=False, day_ids=[0])
    enc_out.last_hidden_state.pow(2).mean().backward()
    q_b_grad = dict(cw.learned_parameters(s_all))["whisper.model.encoder.layers.0.self_attn.q_proj.b.weight"].grad
    assert q_b_grad is not None and q_b_grad[:, 4:].abs().max().item() > 0.0

    # 4. Student rank < teacher rank raises clear ValueError!
    s_small_rank = make_student(rank=2)
    with pytest.raises(ValueError, match="Student lora_rank"):
        causal_cli.warm_start_from_teacher(s_small_rank, teacher_best, "all", tmp_path / "d_bad", False, manifest)

    # 5. End-to-end CLI validation: bare --warm-start-from-teacher (const="all"), EMA init, run_id, and --resume locks!
    with pytest.raises(ValueError, match="--init-from-teacher requires --teacher-ckpt"):
        causal_cli.run(causal_cli.parser().parse_args([
            "--out", str(tmp_path / "no_t"), "--cache", str(cache_path), "--alignments", str(align_npz),
            "--all-days", "--hf-model", str(tiny_hf), "--warm-start-from-teacher",
        ]))
    with pytest.raises(ValueError, match="cannot be combined with --init-from-ckpt"):
        causal_cli.run(causal_cli.parser().parse_args([
            "--out", str(tmp_path / "both_init"), "--cache", str(cache_path), "--alignments", str(align_npz),
            "--all-days", "--hf-model", str(tiny_hf), "--teacher-ckpt", str(teacher_best),
            "--warm-start-from-teacher", "--init-from-ckpt", str(teacher_best),
        ]))

    cli_common = [
        "--cache", str(cache_path), "--alignments", str(align_npz), "--all-days", "--hf-model", str(tiny_hf),
        "--adapter-widths", "16,8,8,8", "--stop-token", "nocaptions", "--prefix-sink-bins", "4",
        "--unet-causal-mode", "frame_ln", "--max-source-positions", "256", "--lora-rank", "8",
        "--lora-targets", "attn_mlp", "--day-input-mode", "shift_scale_ortho", "--aux-phoneme-ctc-weight", "0.1",
        "--teacher-ckpt", str(teacher_best), "--ema-decay", "0.9999", "--lora-start-epoch", "5",
        "--batch-size", "2", "--micro-batch-size", "2", "--prefetch-batches", "0",
        "--max-tokens", "4", "--prefix-eval-max-trials", "2", "--device", "cpu", "--val-only",
    ]
    out_warm = tmp_path / "cli_warm"

    class StopWarmEp0(Exception):
        pass

    orig_sync_w = causal_cli.write_sync_meta

    def stop_warm_ep0(out_p, state_d, **kw):
        res = orig_sync_w(out_p, state_d, **kw)
        if res[0] == 0:
            raise StopWarmEp0
        return res

    with monkeypatch.context() as mp:
        mp.setattr(causal_cli, "write_sync_meta", stop_warm_ep0)
        with pytest.raises(StopWarmEp0):
            causal_cli.run(causal_cli.parser().parse_args([
                *cli_common, "--out", str(out_warm), "--max-epochs", "2", "--warm-start-from-teacher",
            ]))
    warm_info = fd.read_run_info(out_warm)
    assert warm_info["config"]["lora_targets"] == "attn_ffn"
    assert warm_info["settings"]["init_from_teacher"] == "all"
    assert warm_info["settings"]["init_from_teacher_sha256"] == t_sha
    assert warm_info["config"]["teacher_sha256"] == t_sha
    # Because lora_start_epoch=5 > 1, LoRA stayed frozen during Ep 0 AND EMA shadow must equal warm-started LoRA!
    last_warm = torch.load(out_warm / "LAST.pt", weights_only=True)
    ka0 = "whisper.model.encoder.layers.0.self_attn.q_proj.a.weight"
    torch.testing.assert_close(last_warm["ema_state"][ka0][:4], t_weights[ka0])

    # Switching --init-from-teacher mode on --resume is strictly rejected!
    for bad_mode in ([], ["--init-from-teacher", "none"], ["--init-from-teacher", "day_ctc"]):
        with pytest.raises(ValueError, match="Resume settings"):
            causal_cli.run(causal_cli.parser().parse_args([
                *cli_common, "--out", str(out_warm), "--max-epochs", "2", "--resume", *bad_mode,
            ]))

    # Mutating teacher_best on disk before resuming is rejected!
    tampered_bytes = teacher_best.read_bytes()
    fd.save_checkpoint(teacher_best, dict(t_ckpt, model=t_weights, tampered=True))
    try:
        with pytest.raises(ValueError, match="Teacher checkpoint changed"):
            causal_cli.run(causal_cli.parser().parse_args([
                *cli_common, "--out", str(out_warm), "--max-epochs", "2", "--resume", "--init-from-teacher", "all",
            ]))
    finally:
        teacher_best.write_bytes(tampered_bytes)

    # Matching --init-from-teacher all with intact teacher_best resumes cleanly to Epoch 2!
    causal_cli.run(causal_cli.parser().parse_args([
        *cli_common, "--out", str(out_warm), "--max-epochs", "2", "--resume", "--init-from-teacher", "all",
    ]))
    assert json.loads((out_warm / "sync_meta.json").read_text())["epoch"] == 1


def test_v2f_hidden_kd_2560_vs_1500_capacity_and_dual_mask_bidir_zero_lag():
    # Student has 2560 positions (2556 neural capacity); Teacher has 1500 positions!
    def build_pair(bidir_prob: float):
        torch.manual_seed(314)
        s = cw.CausalFettuccineWhisper(
            _make_tiny_backbone(max_source_positions=2560, encoder_layers=1),
            widths=TINY_WIDTHS,
            in_channels=TINY_IN_CHANNELS,
            prefix_sink_bins=4,
            unet_causal_mode="frame_ln",
            stop_mode="nocaptions",
            wait_token_id=TINY_WAIT,
            lora_dropout=0.0,
            dual_mask_bidir_prob=bidir_prob,
        )
        t = fw.FettuccineWhisper(
            _make_tiny_backbone(max_source_positions=1500, encoder_layers=1),
            widths=TINY_WIDTHS,
            in_channels=TINY_IN_CHANNELS,
        ).eval().requires_grad_(False)
        return s, t

    # 1. Mixed batch with one <= 1500-bin trial (120 bins) and one > 1500-bin trial (1600 bins):
    s_causal, teacher = build_pair(0.0)
    assert s_causal.neural_capacity == 2556
    assert teacher.whisper.model.encoder.embed_positions.num_embeddings == 1500
    opt = causal_cli.CausalGroupAdamW(
        s_causal, epochs=5, lora_start_epoch=0, lr_adapter=3e-4, lr_lora=1.5e-4, lr_min=1e-6, fused=False
    )
    x_short = torch.randn(120, TINY_IN_CHANNELS)
    x_long = torch.randn(1600, TINY_IN_CHANNELS)
    examples = [
        dict(
            spikes=x_short, target=[10, 11, TINY_EOS], crop_bins=48, crop_target=[10, TINY_WAIT],
            ctc_target=[2, 3], active_bins=(16, 80), standard=True,
        ),
        dict(
            spikes=x_long, target=[10, 12, TINY_EOS], crop_bins=64, crop_target=[TINY_WAIT],
            ctc_target=[2, 4], active_bins=(16, 400), standard=True,
        ),
    ]
    dec_b = causal_cli.prepare_decoder_batches(examples, 2, TINY_PROMPT, TINY_PAD, 32, 0.25, torch.device("cpu"))
    stats_causal = causal_cli.train_dual_view_batch(
        s_causal, opt, examples, TINY_PROMPT, 2, torch.device("cpu"),
        crop_weight=0.25, lambda_ctc=0.3, silence_ctc_weight=0.2,
        teacher=teacher, kd_hidden_weight=0.15, kd_hidden_lag_bins=16,
        kd_logit_weight=0.35, kd_temp=2.0, kd_top_k=64, decoder_batches=dec_b,
    )
    assert stats_causal["kd_hidden_loss"] > 0.0 and stats_causal["kd_logit_loss"] > 0.0

    # 2. Verify exact hidden-KD lag alignment: causal step (bidir=0.0) uses +16 lag; Pass-2 step (bidir=1.0) uses 0 lag!
    for prob, expected_eff_lag in ((0.0, 16), (1.0, 0)):
        s_probe, t_probe = build_pair(prob)
        # Replace Table-11 random noise/masking and U-Net dropout with deterministic ops so train() matches exact probe.
        s_probe.augment = cw.CausalTable11Augment(
            channel_gain_sd=0.0, channel_offset_sd=0.0, mask_channel_prob=0.0, max_masked_channels=0,
            max_channel_masks=0, jitter_steps=0, mask_time_prob=0.0, max_masked_timesteps=0,
            max_time_masks=0, white_noise_sd=0.0, smooth_sd_range=(1.25, 1.25), eval_smooth_sd=1.25,
        )
        for mod in s_probe.modules():
            if isinstance(mod, torch.nn.Dropout):
                mod.p = 0.0
        probe_weights = cw.learned_state(s_probe)
        s_probe.eval()
        with torch.no_grad():
            s_enc = s_probe.encode([x_short], apply_jitter=False, bidirectional=(prob == 1.0)).last_hidden_state[0]
            t_enc = t_probe.encode([x_short]).last_hidden_state[0]
            # In active_bins=(16, 80) with kd_hidden_lag_bins=16, active_window is [16, 80] (since 120 - 16 = 104 >= 80).
            sink = s_probe.prefix_sink_bins
            sh = s_enc[16 + sink + expected_eff_lag : 80 + sink + expected_eff_lag].float()
            th = t_enc[16:80].float()
            expected_hkd = float(((1.0 - F.cosine_similarity(sh, th, dim=-1)).sum() / (80 - 16)).item())

        opt_p = causal_cli.PilotAdamW(s_probe, 5, 0, 3e-4, fused=False)
        ex_single = [examples[0]]
        dec_1 = causal_cli.prepare_decoder_batches(ex_single, 1, TINY_PROMPT, TINY_PAD, 32, 0.25, torch.device("cpu"))
        st = causal_cli.train_dual_view_batch(
            s_probe, opt_p, ex_single, TINY_PROMPT, 1, torch.device("cpu"),
            crop_weight=0.25, lambda_ctc=0.0, silence_ctc_weight=0.0,
            teacher=t_probe, kd_hidden_weight=0.2, kd_hidden_lag_bins=16,
            kd_logit_weight=0.0, kd_temp=2.0, kd_top_k=0, decoder_batches=dec_1,
        )
        assert st["kd_hidden_loss"] == pytest.approx(expected_hkd, rel=1e-6, abs=1e-6)

        # Also verify conversational KD path respects bidirectional=True (0 lag) vs bidirectional=False (+16 lag)!
        cw.restore(s_probe, probe_weights)
        ex_conv = [
            dict(
                spikes=x_short, target=[10, 11, TINY_EOS], crop_bins=48, crop_target=[TINY_WAIT],
                ctc_target=[2, 3], active_bins=(16, 80), standard=True,
                kd_sources={0: x_short}, kd_spans=[(0, 16, 80, 16)], jitter=False,
            )
        ]
        dec_c = causal_cli.prepare_decoder_batches(ex_conv, 1, TINY_PROMPT, TINY_PAD, 32, 0.25, torch.device("cpu"))
        st_conv = causal_cli.train_dual_view_batch(
            s_probe, opt_p, ex_conv, TINY_PROMPT, 1, torch.device("cpu"),
            crop_weight=0.25, lambda_ctc=0.0, silence_ctc_weight=0.0,
            teacher=t_probe, kd_hidden_weight=0.2, kd_hidden_lag_bins=16,
            kd_logit_weight=0.0, kd_temp=2.0, kd_top_k=0, decoder_batches=dec_c,
        )
        assert st_conv["kd_hidden_loss"] == pytest.approx(expected_hkd, rel=1e-6, abs=1e-6)


def test_v2f_coreml_ane_export_compatibility_and_exact_fp64_zero_future_jacobian(tmp_path):
    import export_causal_coreml as gate1_coreml
    from bit_experiments import coreml_ane_v2d as ane

    torch.manual_seed(2028)
    # 1. Verify CausalTable11Augment short-crop erasure guard never wipes all active signal frames or all channels.
    aug = cw.CausalTable11Augment(
        mask_channel_prob=0.99, max_channel_masks=32, max_masked_channels=16,
        mask_time_prob=0.99, max_time_masks=16, max_masked_timesteps=30,
        white_noise_sd=0.0, channel_offset_sd=0.0, channel_gain_sd=0.0,
    ).train()
    short_crop = torch.ones(2, 8, 256)
    short_crop[1, 6:] = -100.0
    masked = aug(short_crop, apply_jitter=False)
    assert float(masked[0].abs().sum().item()) > 0.0
    assert float(masked[1, :6].abs().sum().item()) > 0.0

    # 2. Build v2f model with 256 ch (2x128 blocks), lora_rank=32, lora_targets="attn_mlp", unfreeze_encoder_ln=True,
    #    dual_mask_bidir_prob=0.15, shift_scale_ortho day_input, warm-start from rank-16 teacher, and run 1 step!
    manifest = dict(past=[0, 1], future=[], dates={"0": "2024.01.01", "1": "2024.01.02"},
                    train_index_sha256="1" * 64, val_index_sha256="2" * 64)
    teacher = fw.FettuccineWhisper(
        _make_tiny_backbone(max_source_positions=256, encoder_layers=2),
        widths=(16, 8, 8, 8),
        in_channels=256,
        lora_rank=16,
        day_input_mode="shift_scale_ortho",
        day_ids=[0, 1],
        aux_ctc_type="phoneme41",
        aux_ctc_weight=0.25,
    )
    t_path = tmp_path / "t_r16.pt"
    fd.save_checkpoint(t_path, dict(model=fd.learned_state(teacher), manifest=manifest, in_channels=256))

    model = cw.CausalFettuccineWhisper(
        _make_tiny_backbone(max_source_positions=256, encoder_layers=2),
        widths=(16, 8, 8, 8),
        in_channels=256,
        chunk_bins=16,
        prefix_sink_bins=4,
        unet_causal_mode="frame_ln",
        stop_mode="nocaptions",
        wait_token_id=TINY_WAIT,
        dual_mask_bidir_prob=0.15,
        day_input_mode="shift_scale_ortho",
        day_ids=[0, 1],
        aux_phoneme_ctc_weight=0.1,
        lora_rank=32,
        lora_targets="attn_mlp",
        unfreeze_encoder_ln=True,
    )
    causal_cli.warm_start_from_teacher(model, t_path, "all", tmp_path / "out", False, manifest)
    opt = causal_cli.CausalGroupAdamW(
        model, epochs=10, lora_start_epoch=0, lr_adapter=3e-4, lr_lora=1.5e-4, lr_min=1e-6, fused=False
    )
    opt.set_epoch(0)
    ex = [
        dict(
            spikes=torch.randn(48, 256), target=[10, 11, TINY_EOS], crop_bins=32, crop_target=[10, TINY_WAIT],
            ctc_target=[2, 3], phoneme_target=[1, 2], active_bins=(0, 40), day_id=1, standard=True,
        )
    ]
    dec_b = causal_cli.prepare_decoder_batches(ex, 1, TINY_PROMPT, TINY_PAD, 32, 0.25, torch.device("cpu"))
    causal_cli.train_dual_view_batch(
        model, opt, ex, TINY_PROMPT, 1, torch.device("cpu"),
        crop_weight=0.25, lambda_ctc=0.3, silence_ctc_weight=0.2, decoder_batches=dec_b,
    )

    # 3. Exact 0.00000000 fp64 future Jacobian (zero future leakage across warm-start + attn_ffn r=32 + unfrozen LN!).
    model_f64 = copy.deepcopy(model).double()
    model_f64.configure("zero_shot", "off")
    model_f64.eval()
    x_a = torch.randn(64, 256, dtype=torch.float64)
    x_b = x_a.clone()
    x_b[32:] += 50.0  # huge perturbation starting at chunk boundary bin 32 (sink + 32 = 36 encoder tokens)
    for fast_flag in (True, False):
        model_f64.fast_causal_attn = fast_flag
        with torch.no_grad():
            enc_a = model_f64.encode([x_a], apply_jitter=False, day_ids=[1])
            enc_b = model_f64.encode([x_b], apply_jitter=False, day_ids=[1])
        sink = model_f64.prefix_sink_bins
        assert (enc_a.last_hidden_state[:, : sink + 32] - enc_b.last_hidden_state[:, : sink + 32]).abs().max().item() == 0.0
        assert (enc_a.adapter_out[:, :32] - enc_b.adapter_out[:, :32]).abs().max().item() == 0.0

    # 4. Core ML / iOS 18 ANE export graph build + TorchScript trace + numerical parity with merged r=32 attn_ffn + LN!
    export_model = copy.deepcopy(model).float()
    export_model.configure("zero_shot", "off")
    export_model.eval().requires_grad_(False)
    funcs = ane.build_functions(export_model, "ane_bc1s", "sdpa", pass2_bins=64, prefill_len=8, cache_size=16)
    assert set(funcs) == {
        "causal_step", "pass2_bidir", "ingest_cross_chunk", "prefill", "decode_step_b1", "decode_step_b3"
    }
    for fn, example in funcs.values():
        with torch.no_grad():
            traced = torch.jit.trace(fn.eval(), tuple(example.values()), check_trace=False)
            _ = traced(*example.values())

    # Numerical check: pass2_bidir ANE graph matches native model.encode(..., bidirectional=True) in fp32!
    pass2_fn, _ = funcs["pass2_bidir"]
    x_p2 = torch.randn(64, 256, dtype=torch.float32)
    blocks, bias = ane.day_affine(export_model, 1)
    with torch.no_grad():
        _, _, ane_hidden = pass2_fn(
            ane._bc(x_p2.unsqueeze(0)),
            torch.ones(1, 1, 1, 64),
            blocks,
            bias,
            torch.zeros(1, 1, 1, 68),
        )
        ref_hidden = export_model.encode([x_p2], apply_jitter=False, day_ids=[1], bidirectional=True).last_hidden_state
    torch.testing.assert_close(ane_hidden, ref_hidden, rtol=1e-4, atol=1e-4)

    # Also verify Gate-1 merge_lora merges all attn + FFN rank-32 LoRA projections losslessly in fp64!
    merged_f64 = gate1_coreml.merge_lora(copy.deepcopy(model_f64))
    assert not any(isinstance(m, fw.LoRAProjection) for m in merged_f64.modules())
    with torch.no_grad():
        torch.testing.assert_close(
            merged_f64.encode([x_a], apply_jitter=False, day_ids=[1]).last_hidden_state,
            model_f64.encode([x_a], apply_jitter=False, day_ids=[1]).last_hidden_state,
            rtol=0.0, atol=1e-12,
        )


# ------------------------------------------------------------------ 10. speedup_rc4: Zero-Stall Async Rclone, Unbiased Mega-Bucket Norm, Full-Stack Compile & Kernel Vectorization


def test_rc4_async_rclone_sync_snapshot_isolation_coalescing_best_latch_and_reduced_rpcs(tmp_path, monkeypatch):
    import subprocess
    import threading
    import time

    out = tmp_path / "run_out"
    remote_store = tmp_path / "fake_drive"
    out.mkdir()
    remote_store.mkdir()
    (out / "decodes").mkdir()
    (out / "run.json").write_text(json.dumps({"model_kind": "causal_fettuccine_whisper", "settings": {"seed": 42}}))
    (out / "decodes/val_greedy_real.csv").write_text("trial_id,ref,hyp,day\n0,a,a,0\n")

    def write_epoch_files(ep: int, *, new_best: bool):
        hist = [{"epoch": e, "steps": 4} for e in range(ep + 1)]
        causal_cli.write_log(out, hist)
        fd.save_checkpoint(out / "LAST.pt", {"history": hist, "best": {"wer": 0.1 / (ep + 1)}, "marker": f"ep{ep}"})
        if new_best:
            fd.save_checkpoint(out / "BEST.pt", {"epoch": ep, "best_marker": f"best_ep{ep}"})
            fd.write_rows(out / "decodes/val_greedy_real.csv", [dict(trial_id=0, ref="a", hyp=f"ep{ep}", day=0)])

    gate_upload1 = threading.Event()
    upload1_started = threading.Event()
    rpc_reads: list[str] = []
    uploads_by_snap: dict[str, list[tuple[str, bytes | str]]] = {}
    snap_order: list[str] = []
    lock = threading.Lock()

    def fake_rclone(cmd, **kwargs):
        op = cmd[1]
        if op in ("cat", "lsjson", "lsf"):
            with lock:
                rpc_reads.append(op)
            return subprocess.CompletedProcess(cmd, 3, "", "not found")
        src = Path(cmd[2])
        snap_key = src.parent.name
        dst_name = Path(cmd[3]).name
        if dst_name == "LAST.pt" and not upload1_started.is_set():
            upload1_started.set()
            assert gate_upload1.wait(timeout=5.0)
        payload = src.read_bytes() if src.is_file() else f"dir:{sorted(p.name for p in src.rglob('*') if p.is_file())}"
        if src.is_file():
            (remote_store / dst_name).write_bytes(src.read_bytes())
        with lock:
            if snap_key not in uploads_by_snap:
                uploads_by_snap[snap_key] = []
                snap_order.append(snap_key)
            uploads_by_snap[snap_key].append((dst_name, payload))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(causal_cli.subprocess, "run", fake_rclone)
    syncer = causal_cli.AsyncCausalRcloneSyncer("gdrive:BIT/paper1/test_async")
    try:
        # 1. Submit Ep 0 (include_best=True): returns immediately (< 100ms) while Upload #1 blocks on gate_upload1!
        write_epoch_files(0, new_best=True)
        ep0_last_bytes = (out / "LAST.pt").read_bytes()
        t0 = time.perf_counter()
        syncer.submit(out, include_best=True)
        assert (time.perf_counter() - t0) < 0.25
        assert upload1_started.wait(timeout=3.0)

        # 2. Snapshot isolation + Coalescing + BEST.pt latch while Upload #1 is blocked in flight:
        #    - Ep 1 writes a NEW BEST.pt (include_best=True)
        #    - Ep 2 writes ONLY LAST.pt (include_best=False, non-improving)
        #    Ep 1 and Ep 2 must coalesce into ONE single Upload #2 that uploads Ep 2's LAST.pt AND Ep 1's BEST.pt!
        write_epoch_files(1, new_best=True)
        ep1_best_bytes = (out / "BEST.pt").read_bytes()
        syncer.submit(out, include_best=True)

        write_epoch_files(2, new_best=False)
        ep2_last_bytes = (out / "LAST.pt").read_bytes()
        syncer.submit(out, include_best=False)

        # Release Upload #1 and drain!
        gate_upload1.set()
        assert syncer.flush() is True

        assert len(snap_order) == 2  # 3 submits coalesced cleanly into 2 actual Drive uploads!
        b1_map = dict(uploads_by_snap[snap_order[0]])
        b2_map = dict(uploads_by_snap[snap_order[1]])

        # Upload #1 uploaded immutable Ep 0 LAST.pt even though out/LAST.pt was overwritten twice while blocked!
        assert b1_map["LAST.pt"] == ep0_last_bytes
        assert "run.json" in b1_map and "BEST.pt" in b1_map and "decodes" in b1_map
        reads_after_1_and_2 = list(rpc_reads)
        # Upload #2 skipped redundant remote checks AND skipped redundant run.json, while LATCHING Ep 1's BEST.pt!
        assert "run.json" not in b2_map
        assert b2_map["LAST.pt"] == ep2_last_bytes
        assert b2_map["BEST.pt"] == ep1_best_bytes
        assert "decodes" in b2_map

        # 3. Upload #3 with include_best=False (non-improving eval) skips BEST.pt, decodes, run.json, AND remote RPCs!
        write_epoch_files(3, new_best=False)
        syncer.submit(out, include_best=False)
        assert syncer.close() is True
        assert rpc_reads == reads_after_1_and_2  # ZERO additional cat/lsjson/lsf Drive RPCs!
        b3_names = [name for name, _ in uploads_by_snap[snap_order[2]]]
        assert b3_names == ["LAST.pt", "sync_meta.json", "log.jsonl"]
        assert not list(out.glob(".rclone_snap_*"))
    finally:
        gate_upload1.set()
        syncer.shutdown_no_throw()

    # 4. Fatal remote-newer generation check still triggers immediately on first push and propagates cleanly!
    def newer_remote_rclone(cmd, **kwargs):
        if cmd[1] == "cat":
            return subprocess.CompletedProcess(cmd, 0, json.dumps({"epoch": 99, "global_step": 999, "last_md5": "m"}), "")
        if cmd[1] == "lsjson":
            return subprocess.CompletedProcess(cmd, 0, '{"Hashes": {"md5": "m"}}', "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(causal_cli.subprocess, "run", newer_remote_rclone)
    bad_syncer = causal_cli.AsyncCausalRcloneSyncer("gdrive:BIT/paper1/stale_worker")
    try:
        bad_syncer.submit(out, include_best=False)
        with pytest.raises(RuntimeError, match="Drive has a newer checkpoint generation"):
            bad_syncer.close()
    finally:
        bad_syncer.shutdown_no_throw()


def test_rc4_unbiased_mega_bucket_token_norm_and_kd_every_n_locks(tmp_path, monkeypatch):
    # 1. Mathematical verification: mega-bucket token norm gives exact 1.000000x short/long per-token weight parity!
    #    Create 8 examples (mega_size = 2 * 4 = 8): 4 short (2 target tokens) and 4 long (10 target tokens).
    #    Under batch norm: short batch divides by 4 (weight 0.25/tok), long batch divides by 20 (weight 0.05/tok -> 5.0x skew!).
    #    Under mega norm: BOTH short and long batches divide by nb * mean_full = 2 * 6.0 = 12.0 (1.000000x ratio!).
    cache_path, align_npz = _make_variable_length_cache_and_alignments(tmp_path, in_channels=16, n_train=8, all_days=True)
    tiny_hf = tmp_path / "hf"
    make_tiny_whisper(tiny_hf)
    monkeypatch.setattr(cw, "WHISPER_WAIT_ID", 3)
    monkeypatch.setattr(causal_cli.align_mod, "HISTORICAL_MAX_DAY", {("brandman_2024_text", 16): 1})

    # Reject invalid --rclone-sync-every < 0 or --kd-every-n < 1
    for bad_args in (["--rclone-sync-every", "-1"], ["--kd-every-n", "0"]):
        with pytest.raises(ValueError, match="rclone_sync_every|kd_every_n"):
            causal_cli.run(causal_cli.parser().parse_args([
                "--out", str(tmp_path / "bad_rc4"), "--cache", str(cache_path), "--alignments", str(align_npz),
                "--all-days", "--hf-model", str(tiny_hf), *bad_args,
            ]))

    teacher_dir = tmp_path / "teacher"
    frontier_cli.run(frontier_cli.parser().parse_args([
        "--cache", str(cache_path), "--out", str(teacher_dir), "--all-days", "--hf-model", str(tiny_hf),
        "--adapter-widths", "16,8,8,8", "--epochs", "1", "--batch-size", "4", "--micro-batch-size", "4",
        "--prefetch-batches", "0", "--max-tokens", "4", "--device", "cpu", "--val-only",
    ]))

    common = [
        "--cache", str(cache_path), "--alignments", str(align_npz), "--all-days", "--hf-model", str(tiny_hf),
        "--adapter-widths", "16,8,8,8", "--stop-token", "nocaptions", "--prefix-sink-bins", "4",
        "--unet-causal-mode", "frame_ln", "--max-source-positions", "256", "--max-epochs", "2",
        "--teacher-ckpt", str(teacher_dir / "BEST.pt"), "--kd-logit-weight", "0.4", "--kd-hidden-weight", "0.15",
        "--kd-top-k", "16", "--batch-size", "2", "--micro-batch-size", "2", "--prefetch-batches", "0",
        "--max-tokens", "4", "--prefix-eval-max-trials", "2", "--device", "cpu", "--val-only",
    ]

    class StopAfterEp0(Exception):
        pass

    orig_sync = causal_cli.write_sync_meta

    def stop_ep0(out_p, state_d, **kw):
        res = orig_sync(out_p, state_d, **kw)
        if res[0] == 0:
            raise StopAfterEp0
        return res

    # Runtime-only flags (--rclone-sync-every 20, --no-async-rclone-sync) do NOT alter run.json or run_id!
    dir_def = tmp_path / "def_run"
    dir_rt = tmp_path / "rt_run"
    with monkeypatch.context() as mp:
        mp.setattr(causal_cli, "write_sync_meta", stop_ep0)
        with pytest.raises(StopAfterEp0):
            causal_cli.run(causal_cli.parser().parse_args([*common, "--out", str(dir_def)]))
        with pytest.raises(StopAfterEp0):
            causal_cli.run(causal_cli.parser().parse_args([
                *common, "--out", str(dir_rt), "--rclone-sync-every", "20", "--no-async-rclone-sync",
                "--bucket-token-norm", "batch", "--kd-every-n", "1",
            ]))
    assert json.loads((dir_def / "sync_meta.json").read_text())["run_id"] == json.loads(
        (dir_rt / "sync_meta.json").read_text()
    )["run_id"]
    for omitted_key in ("bucket_token_norm", "kd_every_n", "rclone_sync_every", "async_rclone_sync"):
        assert omitted_key not in fd.read_run_info(dir_rt)["settings"]

    # Now run --length-bucket-mult 4 --bucket-token-norm mega --kd-every-n 2 and spy on bucket_denoms + teacher calls!
    seen_denoms: list[dict] = []
    seen_teachers: list[tuple[bool, float]] = []
    orig_dvb = causal_cli.train_dual_view_batch

    def spy_dvb(model, opt, examples, prompt, micro_bs, dev, **kw):
        if kw.get("bucket_denoms") is not None:
            seen_denoms.append(dict(kw["bucket_denoms"]))
        seen_teachers.append((kw.get("teacher") is not None, float(kw.get("kd_scale", 1.0))))
        return orig_dvb(model, opt, examples, prompt, micro_bs, dev, **kw)

    dir_mega = tmp_path / "mega_run"
    mega_flags = ["--length-bucket-mult", "4", "--bucket-token-norm", "mega", "--kd-every-n", "2"]
    with monkeypatch.context() as mp:
        mp.setattr(causal_cli, "write_sync_meta", stop_ep0)
        mp.setattr(causal_cli, "train_dual_view_batch", spy_dvb)
        with pytest.raises(StopAfterEp0):
            causal_cli.run(causal_cli.parser().parse_args([*common, "--out", str(dir_mega), *mega_flags]))

    # All 4 batches in the 8-example mega-bucket received the EXACT SAME unbiased denominator (1.000000x ratio)!
    assert len(seen_denoms) == 4
    assert len({round(d["full"], 8) for d in seen_denoms}) == 1
    # --kd-every-n 2 ran Teacher on steps 0 and 2 with kd_scale=2.0, and skipped Teacher on steps 1 and 3!
    assert seen_teachers == [(True, 2.0), (False, 1.0), (True, 2.0), (False, 1.0)]

    info_mega = fd.read_run_info(dir_mega)
    assert info_mega["settings"]["bucket_token_norm"] == "mega"
    assert info_mega["settings"]["kd_every_n"] == 2
    # Switching either flag on --resume is strictly rejected; matching flags resume cleanly!
    for bad_res in (
        ["--length-bucket-mult", "4", "--bucket-token-norm", "batch", "--kd-every-n", "2"],
        ["--length-bucket-mult", "4", "--bucket-token-norm", "mega", "--kd-every-n", "1"],
    ):
        with pytest.raises(ValueError, match="Resume settings"):
            causal_cli.run(causal_cli.parser().parse_args([*common, "--out", str(dir_mega), "--resume", *bad_res]))
    causal_cli.run(causal_cli.parser().parse_args([*common, "--out", str(dir_mega), "--resume", *mega_flags]))
    assert json.loads((dir_mega / "sync_meta.json").read_text())["epoch"] == 1


def test_rc4_fast_decoder_sparse_proj_day_input_cache_vectorized_hkd_and_fp64_causality():
    from bit_experiments.word_augmentations import DayInputAlignment

    torch.manual_seed(2029)
    # 1. DayInputAlignment: batched single-matrix_exp trainable + frozen eval table cache (with in-place _version guard)
    day_mod = DayInputAlignment(256, day_ids=[0, 2, 5, 8, 11], mode="shift_scale_ortho", identity_dropout=0.0).double()
    with torch.no_grad():
        for idx, k in enumerate(day_mod.maps):
            day_mod.maps[k].skew_raw.normal_(0.0, 0.08 * (idx + 1))
            day_mod.maps[k].delta_gain.normal_(0.0, 0.05)
            day_mod.maps[k].bias.normal_(0.0, 0.04)

    x_day = torch.randn(7, 13, 256, dtype=torch.float64, requires_grad=True)
    days_batch = [5, 0, 99, 11, 2, 8, 5]  # 5 distinct known days + 1 unseen day (99) + 1 repeated day (5)
    day_mod.train()
    y_batched = day_mod(x_day, days_batch)

    # Reference per-row _apply_day loop
    ref_rows = []
    for r, d in enumerate(days_batch):
        k = str(d)
        ref_rows.append(day_mod._apply_day(x_day[r : r + 1], k)[0] if k in day_mod.maps else x_day[r])
    y_ref = torch.stack(ref_rows, dim=0)
    torch.testing.assert_close(y_batched, y_ref, rtol=0.0, atol=1e-12)

    # Verify frozen eval table cache matches AND automatically invalidates on in-place p.copy_(...)!
    day_frozen = copy.deepcopy(day_mod).eval().requires_grad_(False)
    with torch.inference_mode():
        y_frozen_1 = day_frozen(x_day.detach(), days_batch)
        assert "_frozen_affine_cache" in day_frozen.__dict__
        torch.testing.assert_close(y_frozen_1, y_ref.detach(), rtol=0.0, atol=1e-12)
        day_frozen.maps["5"].bias.add_(0.5)  # in-place mutation bumps Tensor._version!
        y_frozen_2 = day_frozen(x_day.detach(), days_batch)
        assert not torch.allclose(y_frozen_1[0], y_frozen_2[0])

    # 2. Float64 exactness of hook-free fast decoder + sparse proj_out, plus end-to-end step parity with Teacher KD!
    s_f64 = cw.CausalFettuccineWhisper(
        _make_tiny_backbone(max_source_positions=256, encoder_layers=2),
        widths=(16, 8, 8, 8), in_channels=256, chunk_bins=16, prefix_sink_bins=4,
        unet_causal_mode="frame_ln", stop_mode="nocaptions", wait_token_id=TINY_WAIT,
        lora_rank=8, lora_targets="attn_ffn", unfreeze_encoder_ln=True,
        lora_dropout=0.0, day_input_mode="shift_scale_ortho", day_ids=[0, 1, 2],
    )
    for mod in s_f64.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    s_f64.augment = cw.CausalTable11Augment(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, (1.25, 1.25), 1.25)
    s_f64 = s_f64.double().eval()
    enc64 = s_f64.encode(
        [torch.randn(31, 256, dtype=torch.float64), torch.randn(53, 256, dtype=torch.float64)],
        apply_jitter=False, day_ids=[0, 2],
    )
    staged64 = causal_cli.decoder_targets([[10, 11, TINY_EOS], [12, 13, 14, TINY_EOS]], TINY_PROMPT, TINY_PAD, 32)
    ids64, lbl64 = staged64.unbind(0)
    with s_f64._inject_encoder_attention_mask(enc64.encoder_attention_mask):
        full_logits64 = s_f64.whisper(encoder_outputs=enc64, decoder_input_ids=ids64, use_cache=False).logits
    ref_ce64 = F.cross_entropy(full_logits64.flatten(0, 1), lbl64.flatten(), reduction="sum")
    v_logits64, v_lbl64, _, _ = causal_cli._teacher_forced_sparse(
        s_f64, enc64, [[10, 11, TINY_EOS], [12, 13, 14, TINY_EOS]], TINY_PROMPT, staged=staged64
    )
    fast_ce64 = F.cross_entropy(v_logits64, v_lbl64, reduction="sum")
    assert abs(float((fast_ce64 - ref_ce64).item())) < 1e-12

    s_fast = copy.deepcopy(s_f64).float()
    s_dense = copy.deepcopy(s_fast)
    s_dense.fast_causal_attn = False

    teacher = fw.FettuccineWhisper(
        _make_tiny_backbone(max_source_positions=1500, encoder_layers=2),
        widths=(16, 8, 8, 8), in_channels=256, day_input_mode="shift_scale_ortho", day_ids=[0, 1, 2],
    )
    teacher.configure("zero_shot", "off")
    teacher = teacher.eval().requires_grad_(False)

    exs = [
        dict(
            spikes=torch.randn(48, 256, dtype=torch.float32),
            target=[10, 11, 12, TINY_EOS], crop_bins=32, crop_target=[10, TINY_WAIT],
            crop_ctc_target=[2, 3], ctc_target=[2, 3, 4], active_bins=(4, 28), day_id=0, standard=True,
        ),
        dict(
            spikes=torch.randn(64, 256, dtype=torch.float32),
            target=[13, 14, TINY_EOS], crop_bins=16, crop_target=[TINY_WAIT],
            crop_ctc_target=[], ctc_target=[5, 6], active_bins=(12, 44), day_id=2, standard=True,
        ),
    ]
    opt_fast = causal_cli.CausalGroupAdamW(s_fast, 5, 0, lr_adapter=3e-4, lr_lora=1.5e-4, lr_min=1e-6, fused=False)
    opt_dense = causal_cli.CausalGroupAdamW(s_dense, 5, 0, lr_adapter=3e-4, lr_lora=1.5e-4, lr_min=1e-6, fused=False)
    dec_b = causal_cli.prepare_decoder_batches(exs, 2, TINY_PROMPT, TINY_PAD, 32, 0.25, torch.device("cpu"))

    st_fast = causal_cli.train_dual_view_batch(
        s_fast, opt_fast, exs, TINY_PROMPT, 2, torch.device("cpu"),
        crop_weight=0.25, lambda_ctc=0.3, silence_ctc_weight=0.2,
        teacher=teacher, kd_hidden_weight=0.20, kd_hidden_lag_bins=8,
        kd_logit_weight=0.40, kd_temp=2.0, kd_top_k=16, decoder_batches=dec_b,
    )
    st_dense = causal_cli.train_dual_view_batch(
        s_dense, opt_dense, exs, TINY_PROMPT, 2, torch.device("cpu"),
        crop_weight=0.25, lambda_ctc=0.3, silence_ctc_weight=0.2,
        teacher=teacher, kd_hidden_weight=0.20, kd_hidden_lag_bins=8,
        kd_logit_weight=0.40, kd_temp=2.0, kd_top_k=16, decoder_batches=dec_b,
    )
    for k in ("full_ce_loss", "crop_ce_loss", "kd_hidden_loss", "kd_logit_loss", "ctc_loss", "loss"):
        assert st_fast[k] == pytest.approx(st_dense[k], rel=1e-5, abs=1e-5)
    for (n1, p1), (n2, p2) in zip(cw.learned_parameters(s_fast), cw.learned_parameters(s_dense), strict=True):
        assert n1 == n2
        torch.testing.assert_close(p1, p2, rtol=1e-5, atol=1e-5)

    # 3. Full 6-target compile_for_training + exact 0.00000000 fp64 future Jacobian!
    s_comp = copy.deepcopy(s_f64).eval()
    t_comp = copy.deepcopy(teacher).eval()
    fd.compile_for_training(s_comp, backend="aot_eager")
    fd.compile_for_training(t_comp, backend="aot_eager")
    assert "_compiled_adapter_fn" in s_comp.__dict__
    assert "_compiled_fast_enc_stack" in s_comp.__dict__
    assert "_compiled_fast_decoder" in s_comp.__dict__
    assert "_compiled_adapter_fn" in t_comp.__dict__
    assert "_compiled_fast_decoder" in t_comp.__dict__

    s_comp.configure("zero_shot", "off")
    s_comp.eval()
    xa = torch.randn(64, 256, dtype=torch.float64)
    xb = xa.clone()
    xb[32:] += 100.0
    with torch.no_grad():
        ea = s_comp.encode([xa], apply_jitter=False, day_ids=[2])
        eb = s_comp.encode([xb], apply_jitter=False, day_ids=[2])
    sink = s_comp.prefix_sink_bins
    assert (ea.last_hidden_state[:, : sink + 32] - eb.last_hidden_state[:, : sink + 32]).abs().max().item() == 0.0
