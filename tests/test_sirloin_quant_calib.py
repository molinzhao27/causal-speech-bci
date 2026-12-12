"""Offline CPU regressions. Synthetic HDF5 contains only training recordings."""

from __future__ import annotations

import itertools
import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mobile/iphone_causal_bci/Verification"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import calibrate_sirloin_quant as cli  # noqa: E402
from make_metal_fixture import make_model  # noqa: E402

from bit_experiments import sirloin_quant_calib as qc  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def thread_limit():
    n = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(n)


@pytest.fixture()
def train(tmp_path):
    path = tmp_path / "synthetic.h5"
    lengths = [35, 38, 41, 42, 27, 29, 33, 36]
    n = len(lengths)
    with h5py.File(path, "w") as h:
        h.attrs["dataset"] = "brandman_2024_text"
        g = h.create_group("train")
        g["day_idx"] = np.zeros(n, "i4")
        g["block"] = np.arange(n)
        g["day"] = [b"[2024, 1, 2]"] * n
        g["sentence"] = [b"one two"] * n
        g["offsets"] = np.cumsum([0] + lengths)
        g["spikes"] = np.random.default_rng(14).normal(size=(sum(lengths), 512)).astype("<f4")
    with h5py.File(path, "r") as h:
        yield qc.fd.CacheSplit(h, "train")


class TinyTokenizer:
    prefix_tokens = [257, 262]

    def __call__(self, sentence, *, add_special_tokens):
        assert sentence == "one two" and not add_special_tokens
        return SimpleNamespace(input_ids=[4, 7])


def tiny(entry="single_gelu", frontend="frame_ln_stationary"):
    model, meta = make_model("tiny", mode=frontend)
    model.neural_entry_mode = entry
    qc.ane.fold_lora_modules(model)
    return model, meta


@pytest.mark.parametrize("split", ["val", "test", "/train", "", "TRAIN", None])
def test_reject_split_before_any_lookup(split):
    class Poison:
        def __getattribute__(self, key):
            pytest.fail(f"Guard ran after {key} access")

    with pytest.raises(ValueError, match="training split"):
        qc.train_view(Poison(), "expected", split=split)


def test_train_only_capture_no_sibling_lookups(train, monkeypatch):
    root = train.group.file
    getitem = h5py.Group.__getitem__
    calls = []

    def guarded(group, path):
        if group.name == "/":
            assert path in ("/", "train")  # h5py reads root dataset metadata
            if path != "/":
                calls.append(path)
        else:
            assert group.name == "/train" and "/" not in path
        return getitem(group, path)

    monkeypatch.setattr(h5py.Group, "__getitem__", guarded)
    data = qc.train_view(root, train.signature())
    with pytest.raises(ValueError, match="mismatch"):
        qc.train_view(root, "different")
    assert calls == ["train"] * 4  # preflight, then CacheSplit, twice
    ids = qc.training_ids(data, [0], 6, 42)
    assert len(set(ids)) == 6 and ids == qc.training_ids(data, [0], 6, 42)
    torch.manual_seed(87)
    model, _ = tiny()
    x = qc.capture(model, TinyTokenizer(), data, ids[:3], 7, 42)
    assert x["cross_kv"].shape == (21, 48)
    assert x["vocab"].shape == (18, 48)
    assert x["down.0.0"].shape == (21, 1536)
    assert set(x) == set(qc.Geometry.from_model(model).matrices)
    with pytest.raises(ValueError):
        qc.capture(model, TinyTokenizer(), data, [0, 0], 7, 42)
    with pytest.raises(ValueError):
        qc.capture(model, TinyTokenizer(), SimpleNamespace(group=SimpleNamespace(name="/val")), [0], 7, 42)
    with pytest.raises(ValueError):
        qc.sha256(Path(root.filename))
    assert not any(m._forward_pre_hooks for m in model.modules())


def test_reject_soft_link_before_dereference(tmp_path):
    with h5py.File(tmp_path / "alias.h5", "w") as f:
        f["train"] = h5py.SoftLink("/absent")
        with pytest.raises(ValueError, match="local training"):
            qc.train_view(f, "x")


@pytest.mark.parametrize("dilation", [1, 2, 4, 16])
def test_adapter_samples_real_taps_including_left_context(dilation):
    op = qc.cw.CausalConv1d(7, 5, 3, dilation=dilation)
    x = torch.randn(2, 7, 55)
    rows, times = torch.tensor([0, 1, 0, 1]), torch.tensor([0, 2, 25, 44])
    samples = qc.conv_inputs(op, x, rows, times)
    expected = op(x).transpose(1, 2)[rows, times]
    torch.testing.assert_close(
        F.linear(samples, op.weight.transpose(1, 2).flatten(1), op.bias), expected, rtol=1e-6, atol=1e-6
    )


def test_exact_norm_fanout_and_value_fold_with_bias():
    torch.manual_seed(97)
    ln = nn.LayerNorm(64)
    ln.bias.data.normal_()
    q, k, v = nn.Linear(64, 64), nn.Linear(64, 64, bias=False), nn.Linear(64, 64)
    out = nn.Linear(64, 64)
    x = torch.randn(3, 16, 64)

    def run():
        z = ln(x)
        y = F.scaled_dot_product_attention(
            *(op(z).reshape(3, 16, 4, 16).transpose(1, 2) for op in (q, k, v)), is_causal=True
        )
        return out(y.transpose(1, 2).reshape(3, 16, 64))

    before = run()
    qc.fold_scale(ln, (q, k, v), torch.linspace(0.25, 4, 64))
    qc.fold_scale(v, (out,), torch.linspace(0.2, 4, 64))
    torch.testing.assert_close(run(), before, atol=1e-5, rtol=0)
    for bad in (torch.zeros(64), torch.ones(63), torch.full((64,), float("nan"))):
        with pytest.raises(ValueError):
            qc.fold_scale(ln, (q, k, v), bad)
    with pytest.raises(ValueError):
        qc.fold_scale(nn.GELU(), (q,), torch.ones(64))


@pytest.mark.parametrize("entry", ["single_gelu", "double_gelu"])
@pytest.mark.parametrize("frontend", ["frame_ln_stationary", "frame_ln"])
@torch.inference_mode()
def test_entire_model_float_folds_no_runtime_modules(train, entry, frontend):
    model, _ = tiny(entry, frontend)
    ops = qc.projections(model)
    x = qc.capture(model, TinyTokenizer(), train, [0, 1, 2, 3], 12, 42)
    topology = [(name, type(op)) for name, op in model.named_modules()]
    vocab = model.whisper.proj_out.weight.clone()

    def inspect():
        enc = model.encode([train.spikes(1), train.spikes(3)], apply_jitter=False, day_ids=[0, 0])
        y = qc.cw._forward_fast_whisper_decoder(
            model.whisper.model.decoder,
            torch.tensor([[257, 9], [257, 2]]),
            enc.last_hidden_state,
            enc.encoder_attention_mask,
        )
        return enc.last_hidden_state, model.whisper.proj_out(y)

    before = inspect()
    transformed, diagnostics = qc.awq_fold(ops, x)
    assert diagnostics and all(r["mse"] <= r["identity_mse"] for r in diagnostics.values())
    for a, b in zip(before, inspect(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-5)
    assert topology == [(name, type(op)) for name, op in model.named_modules()]
    assert torch.equal(vocab, model.whisper.proj_out.weight)
    assert torch.equal(x["dec.0.fc2"], transformed["dec.0.fc2"])
    assert {"dec.0.qkv", "dec.0.cross_q", "dec.0.cross_out", "enc.0.fc1"} <= diagnostics.keys()
    assert "vocab" not in diagnostics and "cross_kv" not in diagnostics


def test_grid_minimum_includes_identity_and_max_ratio():
    torch.manual_seed(819)
    w, x = torch.randn(19, 37), torch.randn(127, 37)
    x[:, :3] *= 100
    s, row = qc.scale_search(w, x, alphas=(0.4,), samples=999)
    choices = [torch.ones(37), x.abs().amax(0) ** 0.4 / w.abs().amax(0) ** 0.6, x.abs().mean(0) ** 0.4]
    choices = [(c / c.log().mean().exp()).clamp(0.01, 100.0) for c in choices]
    losses = [((x @ (qc.naive_groupwise(w * c) / c - w).T) ** 2).mean().item() for c in choices]
    assert row["mse"] == pytest.approx(min(losses))
    torch.testing.assert_close(s, choices[losses.index(min(losses))])


@pytest.mark.parametrize("bits", [4, 6])
@pytest.mark.parametrize("cols", [1, 31, 32, 65, 129])
def test_per_group_exact_clip_mse_and_metal_bytes(bits, cols):
    torch.manual_seed(211)
    w = torch.randn(9, cols)
    w[0] = -1.25
    w[1] = 0.0
    x = torch.randn(111, cols)
    x[:, 1::4] *= 3
    q, hist = qc.clip_search(w, x, bits)
    assert sum(hist.values()) == len(w) * ((cols + 31) // 32)
    dense = q.values()
    actual = qc.metal.unpack_matrix(*q.pack(), bits, cols)
    np.testing.assert_array_equal(dense.numpy(), actual)
    assert torch.equal(dense[:2], w[:2])
    for start in range(0, cols, 32):
        obs = x[:, start : start + 32]
        target = w[:, start : start + 32]
        base = target.half().float()
        lo, hi = base.amin(1, True), base.amax(1, True)
        errors = []
        for ratio in qc.CLIPS:
            offset = (lo + (hi - lo) * ((1 - ratio) / 2)).half().float()
            step = ((hi - lo) * ratio / ((1 << bits) - 1)).half().float()
            codes = ((base - offset) / torch.where(step == 0, 1.0, step)).round().clamp(0, (1 << bits) - 1)
            candidate = (codes * step + offset).half().float()
            errors.append(((obs @ (candidate - target).T) ** 2).mean(0))
        best = torch.stack(errors).amin(0)
        error = ((obs @ (dense[:, start : start + 32] - target).T) ** 2).mean(0)
        torch.testing.assert_close(error, best, rtol=1e-5, atol=1e-6)
    naive, _ = qc.clip_search(w, x, bits, ratios=(1.0,))
    packed, params, _ = qc.metal.pack_matrix(w, f"w{bits}")
    a, b = naive.pack()
    np.testing.assert_array_equal(a, packed)
    np.testing.assert_array_equal(b, params)


@pytest.mark.parametrize("bits", [4, 6])
def test_hessian_guard_rank_deficient_inputs(bits):
    torch.manual_seed(603)
    x = torch.randn(23, 55)
    x[:, 21:42] = 2 * x[:, :21]
    w = torch.randn(32, 55)
    q, _ = qc.clip_search(w, x, bits)
    refit = qc.feedback_round(w, x, q, block=17)

    def loss(v):
        d = v.values() - w
        return (x @ d.T).square().mean(0) + 0.02 * x.square().mean() * d.square().sum(1)

    assert torch.all(loss(refit) <= loss(q) + 1e-6)
    assert loss(refit).mean() < loss(q).mean()
    np.testing.assert_array_equal(refit.values().numpy(), qc.metal.unpack_matrix(*refit.pack(), bits, 55))


@pytest.mark.parametrize("ratios", [(0.79, 1.0), (1.0, 1.1), (0.8,), ()])
def test_invalid_clip_grid(ratios):
    with pytest.raises(ValueError):
        qc.clip_search(torch.randn(3, 32), torch.randn(5, 32), 4, ratios=ratios)


def test_allocator_solves_joint_budget_deterministically():
    geometry = SimpleNamespace(matrices={"vocab": (1, 13), "a": (2, 7), "b": (3, 6)})
    scores = {k: dict(w4=4.0 + j, w6=0.5 + j * 0.1, w8=0.05) for j, k in enumerate(geometry.matrices)}
    result = qc.allocate(geometry, scores, 5.5)

    def objective(modes):
        total = sum(np.prod(shape) * int(modes[k][-1]) for k, shape in geometry.matrices.items())
        return sum(scores[k][v] for k, v in modes.items()) if total <= 45 * 5.5 else float("inf")

    oracle = min(objective(dict(zip(scores, m, strict=True))) for m in itertools.product(qc.BITS, repeat=3))
    assert objective(result) == oracle
    assert qc.stable_json(result) == qc.stable_json(
        qc.allocate(geometry, dict(reversed(scores.items())), 5.5)
    )
    for cap in (0, 8.1, float("nan")):
        with pytest.raises(ValueError):
            qc.allocate(geometry, scores, cap)


@pytest.mark.parametrize(
    "size,depth,d,w8,w4",
    [("small", 12, 768, 252772352, 157614080), ("medium", 24, 1024, 784384000, 489406464)],
)
def test_geometry_and_actual_abi_bytes(size, depth, d, w8, w4):
    g = qc.Geometry.whisper(size)
    assert (g.d, g.enc, g.dec, g.heads) == (d, depth, depth, d // 64)
    assert g.matrices["cross_kv"] == (2 * d * depth, d)
    assert g.size("w8")["weight_bytes"] == w8
    assert g.size("w4")["weight_bytes"] == w4
    assert 5 < g.size("w4")["packed_bits"] < 5.03
    assert g.kv_bytes()["cross"]["q8"] / g.kv_bytes()["cross"]["fp16"] == 66 / 128
    assert qc.Geometry.whisper(size, decoder_layers=depth // 2).size("w4")["weight_bytes"] < w4
    scores = {k: dict(w4=1.0, w6=0.01, w8=0.001) for k in g.matrices}
    profiles = qc.make_profiles(g, scores, "sha", "train")
    assert profiles["pure_w4_awq"]["tensors"] == g.profile("w4")
    for budget in (4.5, 4.75, 5.0):
        profile = profiles[f"budget_{budget}bit"]
        assert set(profile["tensors"].values()) == {"w4", "w6"}
        assert profile["split"] == "train" and g.size(profile["tensors"])["nominal_bits"] <= budget
    with pytest.raises(ValueError):
        g.size({"vocab": "w4"})


@torch.inference_mode()
def test_profile_export_complete_bit_exact_and_reversible(train, tmp_path):
    model, meta = tiny()
    ops = qc.projections(model)
    g = qc.Geometry.from_model(model)
    batch = qc.train_batch(model, TinyTokenizer(), train, [4, 5, 6, 7])
    x = qc.capture(model, TinyTokenizer(), train, [0, 1, 2, 3], 12, 54)
    x, _ = qc.awq_fold(ops, x)
    original = {key: t.clone() for key, t in model.state_dict().items()}
    bank = tmp_path / "bank"
    scores = qc.build_bank(ops, x, bank, feedback=False)
    assert all(set(record) == {"packed", *qc.BITS} for record in scores.values())
    assert all(record[mode]["kl"] >= 0 for record in scores.values() for mode in qc.BITS)
    assert {"enc.0.q_proj", "dec.0.cross_k_proj", "project", "proj_out"} <= scores.keys()
    s = qc.task_sensitivity(model, ops, batch, bank)
    assert set(s) == set(g.matrices)
    assert all(torch.equal(v, model.state_dict()[key]) for key, v in original.items())
    prov = {"checkpoint_sha256": "fixture", "val_index_sha256": "eval", "is_architecture_stub": True}
    qc.metal.export_pack(model, meta, prov, bank / "template", quant="fp16", val_only=True)
    profiles = qc.make_profiles(g, s, "fixture", train.signature())
    spec = profiles["pure_w4_awq"]
    other = deepcopy(spec)
    other["tensors"]["vocab"] = "w6"
    other["tensors"]["enc.0.out"] = "w8"
    restored = {}
    for name, profile, expand in (("w4", spec, False), ("mixed", other, False), ("view", other, True)):
        path = tmp_path / name
        result = qc.materialize(g, bank, profile, path, expand_fp16=expand)
        assert result == json.loads((path / "bundle_manifest.json").read_text())
        m = result["metal"]
        assert m["weight_sha256"] == qc.sha256(path / qc.metal.WEIGHTS)
        assert m["weight_bytes"] == g.size("fp16" if expand else profile["tensors"])["weight_bytes"]
        assert m["tensors"]["ctc"]["bits"] == 16
        if name in ("mixed", "view"):
            checkpoint, _ = tiny()
            restored[name] = qc.packed_networks(checkpoint, path, prov)
        for key, (rows, cols) in g.matrices.items():
            t = m["tensors"][key]
            assert t["bits"] == (16 if expand else int(profile["tensors"][key][-1]))
            assert t["offset"] % 256 == 0
            if expand:
                with (path / qc.metal.WEIGHTS).open("rb") as handle:
                    handle.seek(t["offset"])
                    width = ((cols + 31) // 32) * 32
                    baked = np.fromfile(handle, "<f2", count=rows * width).reshape(rows, width)
                expected = qc.bank_values(bank, key, profile["tensors"][key], (rows, cols))
                np.testing.assert_array_equal(baked[:, :cols], expected.numpy())
    for compressed, expanded in zip(restored["mixed"][:2], restored["view"][:2], strict=True):
        for key, v in compressed.state_dict().items():
            assert torch.equal(v, expanded.state_dict()[key]), key
    bad = dict(other, checkpoint_sha256="wrong")
    with pytest.raises(ValueError):
        qc.materialize(g, bank, bad, tmp_path / "bad")
    with pytest.raises(ValueError):
        qc.materialize(g, bank, dict(spec, split="val"), tmp_path / "bad")
    with pytest.raises(FileExistsError):
        qc.materialize(g, bank, spec, tmp_path / "w4")


def test_q8_uses_separate_rounded_scales_and_has_zero_guard():
    x = torch.zeros(2, 3, 11, 64)
    x[0, 2, 9] = torch.linspace(-2.342, 1.0, 64)
    x[0, 2, 10, 0] = 100.0
    code, scale = qc.q8_head_frame(x, return_storage=True)
    assert code.dtype == torch.int8 and scale.dtype == torch.float16
    assert scale.shape == (2, 3, 11, 1) and code.shape == x.shape
    np.testing.assert_array_equal(scale[..., 0].numpy(), (x.abs().amax(-1) / 127).half().numpy())
    assert torch.count_nonzero(code[1]) == 0 and code[0, 2, 9, 0] == -127
    torch.testing.assert_close(qc.q8_head_frame(x), (code * scale).float(), rtol=0, atol=0)
    assert not torch.equal(x, qc.q8_head_frame(x))
    x[0, 2, 10] *= 10
    assert torch.equal(qc.q8_head_frame(x)[..., :10, :], (code * scale).float()[..., :10, :])


@pytest.mark.parametrize("q8", [True, False])
@torch.inference_mode()
def test_cached_frames_are_causal_and_fifo_keeps_sinks(q8):
    model, meta = tiny()
    enc, dec, seeds, pos = qc.w8_networks(model)
    x = torch.randn(42, 512)
    x2 = x.clone()
    x2[17:] += 11.0
    a, cross = qc.frozen_features(model, enc, seeds, x, 0, encoder_q8=q8)
    b, cross2 = qc.frozen_features(model, enc, seeds, x2, 0, encoder_q8=q8)
    torch.testing.assert_close(a[:17], b[:17], rtol=0, atol=0)
    for c, d in zip(cross, cross2, strict=True):
        torch.testing.assert_close(c[:, :, :21], d[:, :, :21], rtol=0, atol=0)
        assert not torch.equal(c, d)
    z = torch.arange(64)[None, None, :, None]
    assert qc.arrived(z, 42, 4, 38).flatten().tolist() == [0, 1, 2, 3] + list(range(14, 46))
    tree = qc.DecoderTree(dec, pos, cross, meta, static=True, self_q8=q8)
    root = tree.prompt
    a = tree.lookup([root], prefill=True)[0]
    via_step = tree.lookup([root + (5,), root + (8,)])[1]
    other = qc.DecoderTree(dec, pos, cross, meta, self_q8=q8)
    direct = other.lookup([root + (8,)], prefill=True)[0]
    torch.testing.assert_close(via_step.lp, direct.lp, atol=2e-4, rtol=0)
    assert torch.equal(via_step.history[0][:, :, : len(root)], a.history[0])
    assert tree.changed > 0
    assert tree.max_lp_delta > 0
    assert [t for _, t in a.top] == [t for _, t in a.pruned_top]


def test_search_reexpands_and_scores_terminals_with_original_bound():
    meta = dict(prefix_tokens=[9], eos_id=7, wait_id=8, begin_suppress_tokens=[], suppress_tokens=[])
    dec = SimpleNamespace(vocabulary=SimpleNamespace(vocab=10))
    tree = qc.DecoderTree(dec, None, (None, None), meta)
    seen = []

    def lookup(paths, **kwargs):
        seen.append(len(paths))
        lp = torch.full((10,), -30.0)
        if len(paths[0]) == 1:
            lp[3] = -0.001
        elif len(paths[0]) == 2:
            lp[1], lp[2], lp[3] = -1.08, -1.1, -1.12
        else:
            lp[8], lp[7] = -0.001, -9.0
        values, tokens = lp[:7].topk(3)
        return [SimpleNamespace(lp=lp, top=list(zip(values.tolist(), tokens.tolist(), strict=True)))] * len(
            paths
        )

    tree.lookup = lookup
    work = qc.Work()
    ids, probs = tree.search((), False, work, tau=0.9)
    assert ids == (3, 1) and len(probs) == 2
    assert seen == [1, 1, 3] and work.b1 == work.b3 == 1
    seen.clear()
    assert tree.search((), False, qc.Work())[0] == ids
    assert seen == [1, 3, 3]
    assert tree.tail((), [3, 1], work) == pytest.approx((-1.08 - 0.002) / 3)
    assert work.forced_rows == 3 and work.forced_logits == 3


def test_crossfit_never_chooses_on_scored_trials():
    def arm(edits, n1, n3):
        return dict(edits=edits, **vars(qc.Work(b1=n1, b3=n3)))

    rows = [
        dict(
            trial=i,
            words=10,
            arms={"beam3": arm(1, 0, 5), "0.5": arm(2 if i % 2 else 1, 5, 0), "0.9": arm(1, 3, 2)},
        )
        for i in range(10)
    ]
    folds, pairs = qc.cross_fit(rows, taus=(0.5, 0.9))
    assert [r["selected"] for r in folds] == ["0.5", "0.9"]
    assert [r["edits"] for r in folds] == [10, 5]
    assert sorted(r["trial"] for r, _ in pairs) == list(range(10))
    rows[1]["arms"]["0.5"]["edits"] = 500
    assert qc.cross_fit(rows, taus=(0.5, 0.9))[0][0]["selected"] == "0.5"
    with pytest.raises(ValueError):
        qc.cross_fit(rows[:1], taus=(0.5, 0.9))
    with pytest.raises(ValueError):
        qc.cross_fit(rows + [rows[0]], taus=(0.5, 0.9))


@pytest.mark.parametrize("first, fallback", [(0.995, False), (0.55, True)])
def test_beam_certificate_stops_or_replays_at_budget(first, fallback):
    meta = dict(prefix_tokens=[9], eos_id=7, wait_id=8, suppress_tokens=[], begin_suppress_tokens=[])
    tree = qc.DecoderTree(SimpleNamespace(vocabulary=SimpleNamespace(vocab=10)), None, (None, None), meta)

    def evaluate(path):
        p = torch.full((10,), 1e-12)
        if len(path) == 1:
            p[0], p[1], p[2] = first, 0.999 - first, 0.001
        elif path[-1] == 1:
            p[7] = 1.0
        else:
            p[:5] = torch.tensor([0.30, 0.25, 0.20, 0.15, 0.10])
        lp = p.log()
        scores, ids = lp[:7].topk(3)
        return SimpleNamespace(lp=lp, top=list(zip(scores.tolist(), ids.tolist(), strict=True)))

    tree.lookup = lambda paths, **kw: [evaluate(path) for path in paths]
    reference = tree.search((), True, qc.Work(), max_tokens=2)
    tentative = tree.search((), True, qc.Work(), tau=0.5, max_tokens=2)
    proof, work = qc.CertificateCounts(), qc.Work()
    actual = tree.search((), True, work, tau=0.5, max_tokens=2, certificate=proof)
    assert actual == reference and (tentative != reference) == fallback
    assert proof.arrivals == proof.narrowed == 1 and proof.certified == int(not fallback)
    assert proof.fallbacks == proof.replay_steps == proof.fallback_changes == int(fallback)
    assert work.prefill == 1 + int(fallback) and work.b3 == int(fallback) and work.b1 == 1


def test_beam_certificate_matches_random_trees_with_commits_and_wait():
    meta = dict(prefix_tokens=[9], eos_id=7, wait_id=8, suppress_tokens=[], begin_suppress_tokens=[])
    tree = qc.DecoderTree(SimpleNamespace(vocabulary=SimpleNamespace(vocab=10)), None, (None, None), meta)
    rng = torch.Generator().manual_seed(721)
    meter, proof = qc.Work(), qc.CertificateCounts()
    for i in range(200):
        cache = {}

        def lookup(paths, cache=cache, **kw):
            for path in paths:
                if path not in cache:
                    lp = (3 * torch.randn(10, generator=rng)).log_softmax(-1)
                    scores, ids = lp[:7].topk(3)
                    cache[path] = SimpleNamespace(
                        lp=lp, top=list(zip(scores.tolist(), ids.tolist(), strict=True))
                    )
            return [cache[p] for p in paths]

        tree.lookup = lookup
        args = ((3,) * (i % 4), bool(i % 2))
        actual = tree.search(*args, meter, tau=0.35, max_tokens=8, certificate=proof)
        assert actual == tree.search(*args, qc.Work(), max_tokens=8)
    assert proof.fallbacks > proof.fallback_changes > 0 and proof.certified > 0
    assert proof.arrivals == 200 and meter.prefill == 200 + proof.fallbacks
    assert proof.accepted_singletons + proof.discarded_singletons == meter.b1


@torch.inference_mode()
def test_certification_runs_whole_causal_trial_including_display_and_tail():
    model, meta = tiny()
    tokenizer = SimpleNamespace(decode=lambda ids, **_: "".join(" a" for _ in ids))
    trial = dict(day=0, bins=36, trial_id=3, ref="a a")
    row = cli.analyze_trial(
        model,
        qc.w8_networks(model),
        meta,
        tokenizer,
        trial,
        torch.randn(min(60, model.neural_capacity), 512),
        kv="fp16",
        adaptive=False,
        certify="0.35",
    )
    a, b = row["arms"]["beam3"], row["arms"]["certified"]
    assert row["certificate"]["arrivals"] == row["arrivals"] == 3
    assert a["ids"] == b["ids"] and a["edits"] == b["edits"]
    assert a["prefill"] + row["certificate"]["fallbacks"] == b["prefill"]


def test_wake_requires_two_active_frames_and_deducts_wake_calls():
    blank = torch.ones(64)
    blank[[0, 31]] = 0.5
    assert qc.ctc_wake(blank[:32]) and not qc.ctc_wake(blank[:33])
    assert not qc.ctc_wake(blank[:1])
    row = dict(
        wake_mode="ctc_gated_decoder",
        arm="rolling_controller",
        suite="pure_silence",
        condition="",
        silence_quanta=15,
        idle_quanta=13,
        false_wakes=2,
    )
    summary = qc.conversation_savings([row, dict(row, wake_mode="decoder_only")])["pure_silence"]
    assert summary["skipped"] == 11 and summary["skip_share"] == 11 / 15
    with pytest.raises(ValueError):
        qc.conversation_savings([dict(row, false_wakes=15)])


def test_cli_lock_and_frozen_corpus_identity(tmp_path):
    for command in ("sizes", "fit", "analyze"):
        with pytest.raises(SystemExit):
            cli.parser().parse_args([command])
    with pytest.raises(SystemExit):
        cli.parser().parse_args(
            [
                "fit",
                "--val-only",
                "--checkpoint-dir",
                str(tmp_path),
                "--data",
                "cache.h5",
                "--out",
                "out",
                "--split",
                "val",
            ]
        )
    ckpt = dict(val_index_sha256="abc", is_architecture_stub=False)
    row = dict(trial_id=1, spikes_file="Spikes/trial_1.bin", bins=16)
    cohort = dict(
        split="val",
        dtype="fp32",
        val_index_sha256="abc",
        chunk_bins=16,
        bin_ms=20,
        flush_bins=24,
        trials=[row],
    )
    cli.validate_corpus(cohort, ckpt)
    for extra in (
        dict(split="train"),
        dict(val_index_sha256="wrong"),
        dict(trials=[row, row]),
        dict(trials=[dict(row, spikes_file="other")]),
        dict(chunk_bins=32),
    ):
        with pytest.raises(ValueError):
            cli.validate_corpus(cohort | extra, ckpt)


@pytest.mark.parametrize("kind", ["soft", "external", "duplicate", "virtual"])
def test_reject_indirect_training_field(tmp_path, kind):
    with h5py.File(tmp_path / "links.h5", "w") as h:
        g = h.create_group("train")
        if kind == "soft":
            g["day_idx"] = h5py.SoftLink("/missing")
        elif kind == "external":
            g["day_idx"] = h5py.ExternalLink("missing.h5", "/missing")
        elif kind == "duplicate":
            g["a"] = np.zeros(1)
            g["day_idx"] = g["a"]
        else:
            virtual = h5py.VirtualLayout(shape=(1,), dtype="i")
            virtual[:] = h5py.VirtualSource("missing.h5", "missing", shape=(1,))
            g.create_virtual_dataset("day_idx", virtual)
        with pytest.raises(ValueError, match="split field day_idx"):
            qc.train_view(h, "hash")


@pytest.mark.parametrize("mode", ["w4", "w6", "w8"])
def test_bank_decodes_reference_codes_with_padding(tmp_path, mode):
    weights = torch.randn(37, 93)
    weights[0] = -1.25
    weights[1] = 0
    packed, params, _ = qc.metal.pack_matrix(weights, mode)
    (tmp_path / mode).mkdir()
    path = tmp_path / mode / "array"
    path.write_bytes(packed.tobytes() + params.tobytes())
    expected = qc.metal.unpack_matrix(packed, params, int(mode[1]), weights.shape[1])
    np.testing.assert_array_equal(qc.bank_values(tmp_path, "array", mode, weights.shape), expected)
    with path.open("ab") as stream:
        stream.write(b"x")
    with pytest.raises(ValueError, match="Malformed"):
        qc.bank_values(tmp_path, "array", mode, weights.shape)


def test_dyadic_channel_scale_fp32_exact():
    torch.manual_seed(439)
    x = torch.randn(256, 96)
    x[:, 1::6] *= 8
    layer, projection = nn.LayerNorm(96), nn.Linear(96, 384)
    s, _ = qc.scale_search(projection.weight.detach(), layer(x).detach(), dyadic=True)
    assert (s != 1).any()
    assert torch.equal(s.log2(), s.log2().round())
    before = projection(layer(x))
    qc.fold_scale(layer, [projection], s)
    assert torch.equal(before, projection(layer(x)))


def test_cache_parity_counts_bitwise_including_negative_zero():
    a = torch.zeros(2, 3, 4, 64)
    b = a.clone()
    b[0, 0, 1, 4] = -0.0
    b[1, 2, 2, 1:3] = torch.tensor([1.0, -2.0])
    assert qc.cache_parity([a], [b]) == dict(
        elements=a.numel(), changed=3, vectors=24, changed_vectors=2, squared_error=5.0, max_abs=2.0
    )
    with pytest.raises(ValueError):
        qc.cache_parity([a], [b[..., :63]])


def test_counts_rolling_sessions_and_overlap_work():
    events = [("wake", 32), ("rollover", 48), ("endpoint", 80), ("wake", 128), ("false_wake", 144)]
    # Decode quanta 2,3,4,5,8,9 plus the overlap at quantum 3.
    actual = qc.controller_work(events, 10)
    assert actual == dict(quanta=10, skipped=4, decoder_calls=7, rollover_decodes=1)
    row = dict(
        wake_mode="ctc_gated_decoder",
        arm="rolling_controller",
        suite="pure_silence",
        trial_ids=[1, 2],
        events=events,
        silence_quanta=10,
        idle_quanta=5,
        false_wakes=1,
    )
    result = qc.controller_sessions([row, dict(row, suite="chains")], {1: 64, 2: 80}, tail_bins=16)
    assert result["pure_silence"] == result["chains"] == dict(actual, clips=1, skip_share=0.4)
    with pytest.raises(ValueError):
        qc.controller_sessions([dict(row, idle_quanta=8)], {})
    with pytest.raises(ValueError):
        qc.controller_work([("wake", 16), ("wake", 32)], 2)
    with pytest.raises(ValueError):
        qc.controller_work([("rollover", 16)], 2)


def test_workload_includes_prefill_tails_and_batch_sharing():
    g = qc.Geometry.whisper("small")
    work = qc.work_totals(
        [
            vars(
                qc.Work(
                    prefill=10,
                    prompt_rows=42,
                    b1=4,
                    b3=5,
                    forced_calls=2,
                    forced_passes=3,
                    forced_rows=24,
                    forced_logits=10,
                )
            )
        ]
    )
    assert work["steps"] == 9 and work["transformer_rows"] == 85
    assert work["projection_rows"] == 39
    result = qc.workload_bytes(g, "w8", work, encoder_calls=12, recording_bins=150)
    w = g.size("w8")
    expected = (
        12 * w["encoder_bytes_per_chunk"]
        + 21 * w["decoder_bytes_per_pass"]
        + 22 * w["vocab_bytes_per_projection"]
    )
    assert result["logical_bytes"] == expected + 85 * (g.d + 4)
    assert result["bytes_per_second"] == result["logical_bytes"] / 3
    assert cli.make_sizes("small", profile={"split": "train", "tensors": g.profile("w6")})[
        "profile"
    ] == g.size("w6")
    with pytest.raises(ValueError):
        cli.make_sizes("small", profile={"split": "val", "tensors": g.profile("w6")})


def test_verify_requires_completed_train_fit_before_corpus(tmp_path):
    cli.write(tmp_path / "calibration.json", dict(split="train", packs={}))
    cli.write(tmp_path / "bundle_manifest.json", dict(split="val"))
    args = SimpleNamespace(pack=tmp_path, calibration=tmp_path / "calibration.json", val_only=True)
    with pytest.raises(ValueError, match="completed"):
        cli.verify_corpus(args)


def test_gpu_queue_contract_and_hash_guard(tmp_path, monkeypatch):
    import subprocess

    weights = tmp_path / "metal_weights.bin"
    weights.write_bytes(b"weights")
    for filename in qc.metal.SIDECARS:
        (tmp_path / filename).write_bytes(b"sidecar")
    bundle = dict(
        split="val",
        val_index_sha256="abc",
        is_architecture_stub=False,
        metal=dict(
            lookahead_bins=0,
            weight_sha256=qc.sha256(weights),
            weight_bytes=weights.stat().st_size,
            sidecar_sha256={filename: qc.sha256(tmp_path / filename) for filename in qc.metal.SIDECARS},
        ),
    )
    cli.write(tmp_path / "bundle_manifest.json", bundle)
    trial = dict(trial_id=2, bins=33, spikes_file="Spikes/trial_2.bin")
    cli.write(
        tmp_path / "cohort.json",
        dict(
            split="val",
            val_index_sha256="abc",
            dtype="fp32",
            bin_ms=20,
            chunk_bins=16,
            flush_bins=24,
            trials=[trial],
        ),
    )
    commands = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, check: commands.append((cmd, check)))
    args = SimpleNamespace(
        pack=tmp_path,
        corpus=tmp_path / "cohort.json",
        out=tmp_path / "run.json",
        replay=weights,
        val_only=True,
        ctc_gated=True,
        kv_cache="q8_0",
    )
    cli.queue_metal(args)
    [(cmd, check)] = commands
    assert cmd[:7] == ["gq", "submit", "--on", "mac", "--gpu", "--project", "bit"]
    assert check and "--val-only" in cmd and "beam3" in cmd and "confla3_075_hyst015" in cmd
    assert cmd[-3:] == ["--kv-cache", "q8_0", "--ctc-gated"]
    for filename in qc.metal.SIDECARS:
        (tmp_path / filename).write_bytes(b"changed")
        with pytest.raises(ValueError, match="sidecars"):
            cli.queue_metal(args)
        (tmp_path / filename).write_bytes(b"sidecar")
    weights.write_bytes(b"wrong")
    with pytest.raises(ValueError):
        cli.queue_metal(args)
    assert len(commands) == 1


def test_paired_report_refuses_changed_policy_ids_and_errors():
    row = dict(
        mode="beam3",
        trial=1,
        day=2,
        bins=55,
        reference="one word",
        text="one word",
        reference_words=2,
        word_edits=0,
        ids=[11, 12],
    )
    base = dict(
        split="val",
        completed=True,
        checkpoint_sha256="a",
        val_index_sha256="b",
        is_architecture_stub=False,
        policy="confla3_075_hyst015",
        max_tokens=48,
        final_flush_bins=24,
        n_heads=12,
        d_model=768,
        n_layers=12,
        quant="w8",
        trials=[row],
        modes={"beam3": dict(word_edits=0, reference_words=2)},
    )
    assert cli.paired_reports(base, base)["word_edit_delta"] == 0
    candidate = dict(
        base,
        quant="w4",
        trials=[dict(row, text="word", word_edits=1, ids=[12])],
        modes={"beam3": dict(word_edits=1, reference_words=2)},
    )
    assert cli.paired_reports(base, candidate)["word_edit_delta"] == 1
    fp16 = dict(candidate, quant="fp16")
    assert cli.paired_reports(fp16, base, reference_quant="fp16")["word_edit_delta"] == -1
    with pytest.raises(ValueError):
        cli.paired_reports(fp16, base)
    with pytest.raises(ValueError):
        cli.paired_reports(candidate, base, reference_quant="w4")
    for changes in (
        dict(checkpoint_sha256="wrong"),
        dict(policy="greedy"),
        dict(pacing_mode="other"),
        dict(split="train"),
        dict(trials=[dict(row, text="bad")]),
        dict(trials=[dict(row, day=5)]),
        dict(trials=[dict(row, trial=2)]),
    ):
        with pytest.raises(ValueError):
            cli.paired_reports(base, base | changes)


def test_byte_limited_search_accounts_for_descriptor_and_padding():
    g = qc.Geometry.whisper("small")
    scores = {k: dict(w4=0.0, w6=0.0, w8=0.0) for k in g.matrices}
    keys = ["enc.0.qkv", "vocab", "mid.0", "cross_kv"]
    for i, name in enumerate(keys):
        scores[name] = dict(w4=1.3 + i, w6=0.1 * i, w8=0.01)
    cap = g.size("w8")["weight_bytes"] * 65 // 100
    result = qc.allocate_bytes(g, scores, cap)
    assert g.size(result)["weight_bytes"] <= cap

    def objective(p):
        return sum(scores[k][p[k]] for k in keys)

    profiles = (
        g.profile("w4") | dict(zip(keys, modes, strict=True))
        for modes in itertools.product(qc.BITS, repeat=len(keys))
    )
    assert objective(result) == min(objective(p) for p in profiles if g.size(p)["weight_bytes"] <= cap)
    with pytest.raises(ValueError):
        qc.allocate_bytes(g, scores, g.size("w4")["weight_bytes"] - 1)
    spec = qc.make_profiles(g, scores, "fixture", "train", budgets=[], save_percent=[35])
    assert spec["save_35pct"]["tensors"] == result


@torch.inference_mode()
def test_pruning_keeps_rank_fit_only_and_restores_layer_objects(train):
    model, _ = tiny()
    decoder = model.whisper.model.decoder
    before = decoder.layers
    data = [
        qc.train_batch(model, TinyTokenizer(), train, indices)
        for indices in ([0, 1, 2, 3], [4, 5, 6, 7], [0, 4, 3, 7])
    ]
    a = qc.pruning_preview(model, data[:1], data[1:2], drop_counts=(1, 2))
    b = qc.pruning_preview(model, data[:1], data[2:], drop_counts=(1, 2))
    assert a["ranked_layers"] == b["ranked_layers"] and a["individual"] == b["individual"]
    assert a["joint"]["1"]["dropped"] == a["ranked_layers"][:1]
    assert a["joint"]["2"]["positions"] == 16 and decoder.layers is before
    with pytest.raises(ValueError):
        qc.pruning_preview(model, data[:1], data[1:], drop_counts=(3,))


def test_medium_cost_projection_matches_relative_depth_and_numel():
    small, medium = (qc.Geometry.whisper(k) for k in ("small", "medium"))
    scores = {name: dict.fromkeys(qc.BITS, i + 1.0) for i, name in enumerate(small.matrices)}
    lifted = qc.estimate_at_depth(small, medium, scores)
    assert set(lifted) == set(medium.matrices)
    assert lifted["enc.22.qkv"] == lifted["enc.23.qkv"]
    assert lifted["enc.22.qkv"]["w6"] == pytest.approx(scores["enc.11.qkv"]["w6"] * (1024 / 768) ** 2)
    assert lifted["cross_kv"]["w4"] == pytest.approx(scores["cross_kv"]["w4"] * 2 * (1024 / 768) ** 2)
    assert lifted["vocab"]["w8"] == pytest.approx(scores["vocab"]["w8"] * 1024 / 768)
    del scores["vocab"]
    with pytest.raises(ValueError):
        qc.estimate_at_depth(small, medium, scores)


def test_train_folds_and_calibration_export_under_cli(tmp_path, train, monkeypatch):
    import bit_experiments.fettuccine_data as data

    model, meta = tiny()
    root = tmp_path / "ckpt"
    root.mkdir()
    params = dict(checkpoint_sha256="fixture", val_index_sha256="eval", is_architecture_stub=True)
    cli.write(
        root / "run.json",
        dict(manifest=dict(past=[0], train_index_sha256=train.signature()), settings=dict(hf_model="fake")),
    )
    monkeypatch.setattr(cli, "load_checkpoint", lambda *a, **k: (model, meta, params))
    monkeypatch.setattr(data, "load_tokenizer", lambda x: TinyTokenizer())
    out = tmp_path / "calibration"
    argv = [
        "fit",
        "--val-only",
        "--checkpoint-dir",
        str(root),
        "--data",
        str(train.group.file.filename),
        "--out",
        str(out),
        "--trials",
        "4",
        "--sensitivity-trials",
        "4",
        "--frames",
        "6",
        "--budgets",
        "4.5",
        "--controls",
        "--dyadic",
    ]
    cli.main(argv)
    record = cli.read(out / "calibration.json")
    assert record["split"] == "train" and record["dyadic"] and record["rounding"] == "refine"
    assert record["activation_ids_sha256"] != record["sensitivity_ids_sha256"]
    assert record["trials"] == record["sensitivity_trials"] == 4
    for key, value in record["profiles"].items():
        assert cli.read(out / "profiles" / (key + ".json")) == value
        assert qc.sha256(out / "packs" / key / "metal_weights.bin") == record["packs"][key]["weight_sha256"]
        extracted = tmp_path / f"{key}.json"
        cli.main(
            [
                "profile",
                "--val-only",
                "--source",
                str(out / "calibration.json"),
                "--name",
                key,
                "--out",
                str(extracted),
            ]
        )
        assert extracted.read_bytes() == (out / "profiles" / (key + ".json")).read_bytes()
    record["profiles"]["pure_w4_awq"]["tensors"]["vocab"] = "w8"
    cli.write(tmp_path / "corrupt.json", dict(calibration=record))
    with pytest.raises(ValueError, match="digest"):
        cli.main(
            [
                "profile",
                "--val-only",
                "--source",
                str(tmp_path / "corrupt.json"),
                "--name",
                "pure_w4_awq",
                "--out",
                str(tmp_path / "corrupt_map.json"),
            ]
        )
    with pytest.raises(FileExistsError):
        cli.main(argv)


@torch.inference_mode()
def test_exact_pack_reader_matches_independent_w8_and_rejects_bad_fold(tmp_path):
    m, meta = tiny()
    prov = {"checkpoint_sha256": "fixture", "val_index_sha256": "eval", "is_architecture_stub": True}
    path = tmp_path / "fixture"
    qc.metal.export_pack(m, meta, prov, path, quant="w8", val_only=True)
    x = torch.randn(32, 512)
    original = deepcopy(m)
    encoded = qc.w8_networks(original)
    loaded = qc.packed_networks(m, path, prov)
    for a, b in zip(encoded[:2], loaded[:2], strict=True):
        assert a.state_dict().keys() == b.state_dict().keys()
        for key, v in a.state_dict().items():
            assert torch.equal(v, b.state_dict()[key]), key
    # The independent dense oracle recomputes sink attention. The app seeds
    # are made by the incremental checkpoint, which can round differently.
    with np.load(path / "sink_states.npz", allow_pickle=False) as sidecar:
        for key, tensor in loaded[2].items():
            np.testing.assert_array_equal(tensor, sidecar[key])
    raw = qc.frozen_features(original, encoded[0], loaded[2], x, 0)
    restored = qc.frozen_features(m, loaded[0], loaded[2], x, 0)
    for a, b in zip((raw[0], *raw[1]), (restored[0], *restored[1]), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    with pytest.raises(ValueError):
        qc.packed_networks(m, path, dict(prov, checkpoint_sha256="wrong"))
    with (path / "metal_weights.bin").open("r+b") as f:
        f.write(b"mutated")
    with pytest.raises(ValueError):
        qc.packed_networks(m, path, prov)


def test_exact_host_trace_with_partial_padded_flush_fifo_and_gate():
    trials = [dict(trial_id=33, bins=17)]
    trace = [[33, 16, 16, 2, 0, 0], [33, 17, 28, 3, 1, 2, 1, 2]]
    enc, w = qc.work_from_trace(trace, trials, capacity=28)
    assert qc.recording_work([17], capacity=28) == enc
    assert enc.calls == 2 and enc.valid_frames == 28 and enc.visible_frames == 48
    assert enc.self_pairs == sum(range(5, 21)) + sum(range(17, 29)) + 4 * 28
    assert w["skipped"] == w["prefill"] == 1 and w["b3"] == 2
    assert w["prefill_self_pairs"] == 6 and w["incremental_self_pairs"] == 3 * (4 + 5)
    assert w["forced_self_pairs"] == 10 + 15 and w["forced_logits"] == 5
    assert w["forced_rows"] == 9 and w["forced_calls"] == w["forced_passes"] == 2
    assert w["incremental_cross_frames"] == 2 * 28 and w["incremental_cross_pairs"] == 6 * 28
    assert w["prefill_cross_pairs"] == 3 * 28 and w["forced_cross_pairs"] == 9 * 28
    live, lw = qc.work_from_trace(trace, trials, capacity=28, full_only=True)
    assert (live.arrivals, live.recording_bins, live.calls, live.visible_frames) == (1, 16, 1, 20)
    assert lw["skipped"] == 1 and not lw["steps"] and not lw["prefill"] and not lw["forced_calls"]
    for corrupt in (
        trace[:-1],
        trace + [trace[0]],
        trace[::-1],
        [[33, 16, 16, 2, 0, 2], trace[-1]],
        [trace[0], [33, 17, 28, 2, 0, 0]],
        [trace[0], [33, 17, 28, 2, 1, 1, 5]],
    ):
        with pytest.raises(ValueError):
            qc.work_from_trace(corrupt, trials, capacity=28)


@pytest.mark.parametrize("arch", ["small", "medium"])
def test_exact_step_and_chunk_math_is_precision_independent(arch):
    g = qc.Geometry.whisper(arch)
    d = g.d
    step = qc.reference_cost(g, "w8")
    enc = step["encoder_chunk"]
    dec = step["incremental_step"]
    expected = 3 * (14 * g.dec * d * d + g.vocab * d + 2 * g.dec * d * (1028 + 16))
    assert dec["macs"] == expected and dec["flops"] == 2 * expected
    expected_kv = 3 * 4 * d * g.dec * (1028 + 16)
    assert dec["kv_bytes"] == expected_kv and dec["shared_kv_bytes"] == 4 * d * g.dec * (1028 + 16 * 3)
    assert enc["kv_bytes"] == 4 * d * g.enc * sum(range(1013, 1029))
    assert enc["shared_kv_bytes"] == 4 * d * g.enc * 1028
    assert enc["kv_write_bytes"] == 16 * 4 * d * (g.enc + g.dec)
    assert dec["kv_write_bytes"] == 3 * 4 * d * g.dec
    cross = qc.reference_cost(g, "w8", kv="q8_cross")
    assert cross["encoder_chunk"]["kv_bytes"] == enc["kv_bytes"]
    assert cross["incremental_step"]["kv_bytes"] == 3 * g.dec * (4 * d * 16 + (2 * d + 4 * g.heads) * 1028)
    assert cross["incremental_step"]["kv_write_bytes"] == dec["kv_write_bytes"]
    source = qc.reference_cost(g, "w8", kv="q8_source")
    assert source["incremental_step"] == cross["incremental_step"]
    assert source["encoder_chunk"]["kv_bytes"] * 128 == 66 * enc["kv_bytes"]
    matrices = sum(
        r * c for name, (r, c) in g.matrices.items() if name != "vocab" and not name.startswith("dec.")
    )
    assert enc["macs"] == 16 * (matrices + g.channels * (7 + 1 + 128) + g.classes * d) + 2 * d * g.enc * sum(
        range(1013, 1029)
    )
    greedy = qc.reference_cost(g, "w8", beam=1)["incremental_step"]
    assert dec["macs"] == 3 * greedy["macs"]
    assert dec["weight_bytes"] - greedy["weight_bytes"] == 2 * (3 * d + 4)
    for mode in ("w4", "w6", "w8", "fp16"):
        other = qc.reference_cost(g, mode, kv="q8_0")
        for k in ("encoder_chunk", "incremental_step"):
            assert other[k]["macs"] == step[k]["macs"]
            assert 128 * other[k]["kv_bytes"] == 66 * step[k]["kv_bytes"]
            assert other[k]["combined_bytes"] == other[k]["weight_bytes"] + other[k]["kv_bytes"]
        assert other["footprint"]["total_bytes"] == g.size(mode)["weight_bytes"] + sum(
            t["q8"] for t in g.kv_bytes().values()
        )
    assert qc.reference_cost(g, "w4")["encoder_chunk"]["weight_bytes"] < enc["weight_bytes"]
    with pytest.raises(ValueError):
        qc.reference_cost(g, "w6", source_bins=17)
    with pytest.raises(ValueError):
        qc.reference_cost(g, "w6", beam=2)
    with pytest.raises(ValueError):
        qc.reference_cost(g, "w6", kv="int4")


def test_adaptive_aggregates_account_for_reexpansion_and_forced_scoring():
    g = qc.Geometry.whisper("small")
    w = qc.Work()
    w.prompt(3, 44)
    w.step(1, 4, 44)
    w.step(3, 5, 44)
    w.tail(3, 9, 44)
    totals = qc.work_totals([vars(w)])
    enc = qc.recording_work([16])
    result = qc.operation_counts(g, "w4", enc, totals)
    assert totals["incremental_self_pairs"] == 4 + 15 and totals["incremental_cross_pairs"] == 4 * 44
    assert result["forced"]["kv_bytes"] == 4 * g.d * g.dec * (78 + 12 * 44)
    assert result["incremental"]["kv_bytes"] == 4 * g.d * g.dec * (19 + 4 * 44)
    assert result["per_incremental_step"]["macs"] == result["incremental"]["macs"] / 2
    for field in result["decoder"]:
        assert result["decoder"][field] == sum(result[k][field] for k in ("prefill", "incremental", "forced"))
        assert result["total"][field] == result["decoder"][field] + result["encoder"][field]
    blank = qc.operation_counts(g, "w4", enc, qc.work_totals([vars(qc.Work(skipped=1))]))
    assert blank["decoder"]["macs"] == blank["decoder"]["kv_bytes"] == blank["decoder"]["weight_bytes"] == 0
    assert not blank["per_incremental_step"] and blank["encoder"] == result["encoder"]


def test_native_full_chunk_accounting_has_distinct_position_and_centering_conventions():
    g = qc.Geometry.whisper("small")
    trace = [[9, 16, 16, 2, 1, 1], [9, 21, 45, 2, 1, 2, 3, 4]]
    enc, w = qc.work_from_trace(trace, [dict(trial_id=9, bins=21)], full_only=True)
    counts = qc.operation_counts(g, "w8", enc, w, kv="q8_cross")
    d = g.d
    kv = 4 * d * g.enc
    cross = (2 * d + 4 * g.heads) * g.dec
    sizes = g.size("w8")
    embedding = sizes["vocab_bytes_per_projection"] // g.vocab - 2
    sw = sizes["vocab_bytes_per_projection"] + sizes["decoder_bytes_per_pass"]
    front = sum(
        r * c for name, (r, c) in g.matrices.items() if not name.startswith("dec.") and name != "vocab"
    )
    linear = 14 * d * d * g.dec
    vocab = d * g.vocab
    # Construct these totals independently from one 16-bin append, two
    # prefix tokens, and three children, each with a length-three path.
    rows = {
        "encoder": (
            16 * (front + 135 * g.channels + d * g.classes) + 2 * d * g.enc * sum(range(5, 21)),
            sizes["encoder_bytes_per_chunk"] + 2 * 129 * g.channels,
            kv * 20,
            (kv + cross) * 16,
        ),
        "prefill": (2 * linear + vocab + 2 * d * g.dec * 43, sw + 2 * embedding, 2 * kv + cross * 20, 2 * kv),
        "expansion": (
            3 * (linear + vocab + 2 * d * g.dec * 23),
            sw + 3 * embedding,
            9 * kv + cross * 20,
            3 * kv,
        ),
    }
    rows["full_chunk"] = tuple(map(sum, zip(*rows.values(), strict=True)))
    native = dict(version=1, byte_convention="packed_tensor_and_visible_kv_payload")
    for phase, (macs, weights, reads, writes) in rows.items():
        native[phase] = dict(
            count=1,
            macs=dict(total=macs),
            flops=dict(total=2 * macs),
            read_bytes=dict(total=weights + reads),
            operands=dict(weight_bytes=weights, kv_read_bytes=reads, kv_write_bytes=writes),
        )
    assert cli.check_native_counters(native, g, enc, w, counts) == dict.fromkeys(rows, 1)
    native["expansion"]["operands"]["kv_read_bytes"] += 1
    with pytest.raises(ValueError, match="expansion"):
        cli.check_native_counters(native, g, enc, w, counts)


def test_checked_trace_matches_independent_timer_lengths_and_gate(tmp_path):
    trials = [dict(trial_id=41, bins=28)]
    trace = [[41, 16, 16, 2, 0, 0], [41, 28, 52, 2, 1, 3]]
    path = tmp_path / "counts.json"
    cli.write(path, trace)
    record = dict(
        steps_per_submission=1,
        indirect_searches=0,
        autoregressive_steps=3,
        search_submissions=4,
        gated_arrivals=1,
        arrivals=2,
        timing_ms=dict(decode_step_b3=dict(count=3), prefill=dict(count=1)),
    )
    enc, w = cli.checked_trace(path, trials, record)
    assert enc.calls == 4 and w["candidate_rows"] == 9
    for key in (
        "steps_per_submission",
        "indirect_searches",
        "autoregressive_steps",
        "search_submissions",
        "gated_arrivals",
        "arrivals",
    ):
        with pytest.raises(ValueError):
            cli.checked_trace(path, trials, record | {key: record[key] + 1})


def test_sizes_cli_exposes_lengths_beam_and_kv(capsys):
    cli.main(
        [
            "sizes",
            "--val-only",
            "--size",
            "medium",
            "--decoder-layers",
            "18",
            "--source-bins",
            "512",
            "--token-count",
            "8",
            "--beam",
            "1",
            "--kv-cache",
            "q8_0",
        ]
    )
    stats = json.loads(capsys.readouterr().out)
    g = qc.Geometry.whisper("medium", decoder_layers=18)
    assert stats["reference_cost"]["w6"] == qc.reference_cost(
        g, "w6", source_bins=512, token_count=8, beam=1, kv="q8_0"
    )


def test_cli_aggregate_keeps_counts_and_omits_all_references(tmp_path):
    g = qc.Geometry.whisper("small")
    chosen = g.profile("w4")
    train = dict(
        split="train",
        checkpoint_sha256="checkpoint",
        train_index_sha256="training",
        activation_ids_sha256="fold_samples",
        sensitivity_ids_sha256="kl_samples",
        frames_per_trial=24,
        profiles={"pure_w4_awq": {"tensors": chosen}},
        packs={"pure_w4_awq": dict(weight_sha256="control", weight_bytes=g.size("w4")["weight_bytes"])},
        geometry=vars(g),
        frontend="frame_ln_stationary",
    )
    trials = [
        dict(trial_id=i, bins=16, day=i, ref="private phrase", spikes_file=f"Spikes/trial_{i}.bin")
        for i in (0, 1)
    ]
    common = dict(split="val", checkpoint_sha256="checkpoint", val_index_sha256="validation")
    corpus = dict(common, trials=trials, dtype="fp32", chunk_bins=16, bin_ms=20, flush_bins=24)
    cli.write(tmp_path / "corpus.json", corpus)
    checked = dict(
        common,
        corpus_sha256=qc.sha256(tmp_path / "corpus.json"),
        trials=2,
        days=2,
        arrivals=2,
        reference_words=4,
        recording_bins=32,
        encoder_calls=6,
    )
    cli.write(tmp_path / "verified.json", checked)
    cli.write(tmp_path / "calibration.json", train)
    policy = dict(policy="confla3_075_hyst015", max_tokens=48, quant="w8")
    records = [
        dict(
            mode="beam3",
            trial=i,
            day=i,
            bins=16,
            reference="private phrase",
            text="private phrase",
            ids=[300, 301],
            word_edits=0,
            reference_words=2,
        )
        for i in (0, 1)
    ]
    timers = {key: dict(count=2) for key in ("full_chunk_b3", "prefill", "decode_step_b3", "causal_step")}
    timers["full_chunk_b3"]["count"] = 0  # Both recordings end in their first arrival.
    report = dict(
        common,
        **policy,
        is_architecture_stub=False,
        completed=True,
        final_flush_bins=24,
        n_heads=12,
        d_model=768,
        n_layers=12,
        trials=records,
        modes={"beam3": dict(word_edits=0, reference_words=4)},
        kernels=dict(
            weight_sha256="w8hash",
            weight_bytes=g.size("w8")["weight_bytes"],
            steps_per_submission=1,
            search_submissions=4,
            autoregressive_steps=2,
        ),
        live_chunks_measured=2,
        latency_ms=timers,
        task_work={"beam3": dict(elapsed_ms=300.0)},
        device_model="fixture",
        os="none",
        pacing_mode="off",
        max_thermal_state="normal",
    )
    cli.write(tmp_path / "reports/w8.json", report)
    cli.write(tmp_path / "traces/w8.json", [[i, 16, 40, 2, 1, 1] for i in (0, 1)])
    cli.write(
        tmp_path / "adaptive/settings.json",
        dict(
            common,
            **policy,
            work_schema=2,
            kv="fp16",
            flush_bins=24,
            corpus_sha256=checked["corpus_sha256"],
            taus=list(qc.TAUS),
            weight_sha256="w8hash",
        ),
    )
    with (tmp_path / "adaptive/trials.jsonl").open("w") as f:
        for i in (0, 1):
            work = qc.Work()
            work.prompt(2, 44)
            work.step(3, 3, 44)
            path = dict(vars(work), edits=0, ids=[300, 301])
            arms = {name: path for name in ("beam3", "gated", "pruned", *map(str, qc.TAUS))}
            print(
                json.dumps(
                    dict(
                        trial=i,
                        day=i,
                        words=2,
                        arrivals=1,
                        arms=arms,
                        static=dict(examined=5, changed=5, max_lp_delta=0.001),
                    )
                ),
                file=f,
            )
    out = tmp_path / "stats.json"
    argv = ["summarize", "--val-only", "--out", str(out)]
    for k in ("calibration", "corpus", "verified", "reports", "traces", "adaptive"):
        argv += ["--" + k, str(tmp_path / (k + ".json" if k in ("calibration", "corpus", "verified") else k))]
    cli.main(argv)
    result = cli.read(out)
    assert "private phrase" not in out.read_text()
    assert result["replay"]["w8"]["work"]["steps"] == 2
    assert result["adaptive"]["cross_fitted"]["trials"] == 2
    assert result["replay"]["w8"]["operations"] == result["adaptive"]["arms"]["beam3"]["operations"]
    assert result["cpu_vs_metal_work_difference"] == {}
    assert result["adaptive"]["cross_fitted"]["savings_vs_w8"]["calibrated"]["total"]["macs"] == 0
    for flag in ("val_only", "calibrate_ctc_on_train"):
        flags = dict(val_only=True, calibrate_ctc_on_train=True)
        flags[flag] = False
        cli.write(tmp_path / "session.json", dict(settings=flags))
        with pytest.raises(ValueError, match="training-calibrated"):
            cli.main([*argv, "--conversation", str(tmp_path / "session.json"), str(tmp_path / "missing")])
    cli.write(tmp_path / "reports/unfrozen.json", report)
    with pytest.raises(ValueError, match="No frozen pack"):
        cli.main(argv)
    (tmp_path / "reports/unfrozen.json").unlink()
    ablation = dict(train, rounding="basic", dyadic=False)
    cli.write(tmp_path / "ablated.json", ablation)
    cli.write(
        tmp_path / "reports/feedback_w4.json",
        dict(report, quant="w4", kernels={**report["kernels"], **train["packs"]["pure_w4_awq"]}),
    )
    cli.write(tmp_path / "traces/feedback_w4.json", cli.read(tmp_path / "traces/w8.json"))
    argv += ["--ablation", "feedback_w4", str(tmp_path / "ablated.json")]
    cli.main(argv)
    ablated = cli.read(out)["replay"]["feedback_w4"]
    assert ablated["weight_sha256"] == "control"
    assert ablated["savings_vs_w8"]["calibrated"]["total"]["weight_bytes"] > 0
    cli.write(tmp_path / "ablated.json", dict(ablation, activation_ids_sha256="changed"))
    with pytest.raises(ValueError, match="Unpaired calibration"):
        cli.main(argv)
    cli.write(tmp_path / "ablated.json", ablation)
    directory = tmp_path / "cache"
    settings = cli.read(tmp_path / "adaptive/settings.json")
    cli.write(directory / "settings.json", dict(settings, kv="cross", taus=[]))
    cache = dict(elements=20, changed=3, vectors=2, changed_vectors=1, squared_error=0.1, max_abs=0.2)
    with (directory / "trials.jsonl").open("w") as f:
        for line in (tmp_path / "adaptive/trials.jsonl").read_text().splitlines():
            row = json.loads(line)
            row["arms"] = {"beam3": row["arms"]["beam3"]}
            row["cross_cache"] = cache
            if row["trial"]:
                row["arms"]["beam3"].update(ids=[300], edits=1)
            print(json.dumps(row), file=f)
    argv += ["--cache-run", str(directory)]
    cli.write(
        tmp_path / "reports/q8_cross.json",
        dict(report, kernels=dict(report["kernels"], v2=dict(kv_cache="q8_cross"))),
    )
    cli.write(tmp_path / "traces/q8_cross.json", cli.read(tmp_path / "traces/w8.json"))
    cli.main(argv)
    compared = cli.read(out)["cache_diagnostics"]["cross"]
    assert compared["vs_w8_cpu"]["identical_ids"] == 1
    assert compared["vs_w8_cpu"]["word_edit_delta"] == 1
    assert compared["vs_q8_metal"] == dict(identical_ids=1, edit_delta=1)
    assert compared["cross_cache"]["changed"] == 6
    assert compared["arms"]["beam3"]["savings_vs_w8"]["calibrated"]["total"]["kv_bytes"] > 0
    for altered in (dict(weight_sha256=None), dict(kv="decoder"), dict(work_schema=1)):
        cli.write(tmp_path / "adaptive/settings.json", settings | altered)
        with pytest.raises(ValueError, match="protocol"):
            cli.main(argv)
    cli.write(tmp_path / "adaptive/settings.json", settings)
    proof = tmp_path / "proof"
    setup = dict(settings, taus=[])
    cutoffs = cli.certificate_source(tmp_path / "adaptive", setup, [0, 1])
    assert cutoffs["thresholds"] == {"0": "beam3", "1": "beam3"}
    with pytest.raises(ValueError, match="entire original cohort"):
        cli.certificate_source(tmp_path / "adaptive", setup, [0])
    cli.write(proof / "settings.json", dict(setup, certificate=cutoffs))
    with (proof / "trials.jsonl").open("w") as f:
        for line in (tmp_path / "adaptive/trials.jsonl").read_text().splitlines():
            row = json.loads(line)
            base = row["arms"]["beam3"]
            row["arms"] = dict(beam3=base, certified=base)
            row["certificate"] = vars(qc.CertificateCounts(arrivals=1))
            print(json.dumps(row), file=f)
    cli.main([*argv, "--certified-run", str(proof)])
    study = cli.read(out)["certification"]
    assert study["certificate"]["arrivals"] == 2
    assert study["arms"]["certified"]["savings_vs_w8"]["calibrated"]["total"]["macs"] == 0
    assert study["retained_prompt_estimate"]["operations"] == study["arms"]["certified"]["operations"]
    bad = dict(cutoffs, thresholds={"0": "0.45", "1": "beam3"})
    cli.write(proof / "settings.json", dict(setup, certificate=bad))
    with pytest.raises(ValueError, match="opposite-parity"):
        cli.certified_table(proof, tmp_path / "adaptive")
    cli.write(tmp_path / "reports/w8.json", dict(report, trials=records[:1]))
    with pytest.raises(ValueError):
        cli.main(argv)
