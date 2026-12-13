"""CPU-side bit layout, isolation and provenance regressions for the Metal export."""

import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest
import torch
from test_coreml_ane_v2d import ROOT
from test_coreml_ane_v2d import fixture as _fixture

from bit_experiments import coreml_ane_metal as metal
from bit_experiments import coreml_ane_quant as quant
from bit_experiments import coreml_ane_v2d as ane


def fixture(**kwargs):
    model = _fixture(**kwargs)
    model.wait_token_id = model.whisper.config.vocab_size - 1
    model.stop_mode = "nocaptions"
    return model


def tokens(model):
    return {
        "prefix_tokens": [2],
        "eos_id": 1,
        "wait_id": model.wait_token_id,
        "suppress_tokens": [],
        "begin_suppress_tokens": [],
        "tokenizer": {"model": {"vocab": {"x": 0}}, "decoder": {"type": "ByteLevel"}},
    }


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("mode", metal.QUANTS)
@pytest.mark.parametrize("columns", [1, 31, 32, 33, 64, 129, 768, 1024])
def test_unpack_matches_independent_scalar_reference(mode, columns):
    w = np.random.default_rng(738).normal(size=(7, columns)).astype("<f2")
    w[0] = 0
    w[1] = -1.75
    packed, scales, group = metal.pack_matrix(w, mode)
    bits = metal.QUANTS[mode]
    assert packed.nbytes == len(w) * ((columns + 31) // 32) * 32 * bits // 8
    actual = metal.unpack_matrix(packed, scales, bits, columns)
    if bits == 16:
        target = w
    elif bits == 8:
        target = quant._simulate(w, quant._Encoding("linear", 8, 0))[0]
    else:
        target = np.empty_like(w)
        for i in range(0, columns, group):
            block = w[:, i : i + group].astype("f4")
            a, b = block.min(1, keepdims=True), block.max(1, keepdims=True)
            scale = ((b - a) / ((1 << bits) - 1)).astype("f2").astype("f4")
            q = np.rint(np.divide(block - a, scale, out=np.zeros_like(block), where=scale != 0))
            target[:, i : i + group] = a + scale * q.clip(0, (1 << bits) - 1)
    np.testing.assert_array_equal(actual, target)
    np.testing.assert_array_equal(metal.pack_matrix(w, mode)[0], packed)


def test_w6_byte_order_and_nonfinite_guard():
    packed, _, _ = metal.pack_matrix(np.array([[0, 1, 2, 63]], dtype="f2"), "w6")
    assert packed[0, :3].tolist() == [64, 32, 252]
    for v in [np.nan, -np.inf]:
        with pytest.raises(ValueError, match="Nonfinite"):
            metal.pack_matrix([[1, v]], "w4")


def read_matrix(directory, spec):
    with (directory / metal.WEIGHTS).open("rb") as handle:
        handle.seek(spec["offset"])
        data = handle.read(spec["bytes"])
    r, c, bits = (spec[k] for k in ("rows", "cols", "bits"))
    width = (c + 31) // 32 * 32
    size = r * width * bits // 8
    packed = np.frombuffer(data[:size], dtype={16: "<f2", 8: "i1"}.get(bits, "u1")).reshape(r, -1)
    params = np.frombuffer(data[size : -2 * r], dtype="<f2").reshape(r, -1, 2)
    return metal.unpack_matrix(packed, params, bits, c), np.frombuffer(data[-2 * r :], dtype="<f2")


@pytest.mark.parametrize("mode", metal.QUANTS)
def test_export_has_one_vocab_and_folded_qkv(tmp_path, mode):
    model = fixture(vocab=163, d=48, heads=3)
    provenance = {
        "checkpoint_sha256": "test-weights",
        "val_index_sha256": "synthetic-val",
        "is_architecture_stub": True,
    }
    path = tmp_path / "weights"
    before = {k: v.clone() for k, v in model.state_dict().items()}
    meta = metal.export_pack(model, tokens(model), provenance, path, val_only=True, quant=mode)
    assert meta == json.loads((path / "bundle_manifest.json").read_text())
    assert meta["split"] == "val" and meta["schema_version"] == 3
    spec = meta["metal"]
    assert spec["weight_bytes"] % 16384 == 0
    assert (path / metal.WEIGHTS).stat().st_size == spec["weight_bytes"]
    assert hashlib.sha256((path / metal.WEIGHTS).read_bytes()).hexdigest() == spec["weight_sha256"]
    assert spec["sidecar_sha256"] == {
        name: hashlib.sha256((path / name).read_bytes()).hexdigest() for name in metal.SIDECARS
    }
    entries = spec["tensors"]
    assert [n for n in entries if "vocab" in n] == ["vocab"]
    assert entries["vocab"]["rows"] == 163
    assert entries["ctc"]["bits"] == 16
    assert all(t["offset"] % 256 == 0 for t in entries.values())
    assert not any("lora" in n for n in entries)
    attn = model.whisper.model.encoder.layers[0].self_attn
    w = torch.cat([ane._folded_weight(p)[0] for p in (attn.q_proj, attn.k_proj, attn.v_proj)])
    codes, scales, _ = metal.pack_matrix(w, mode)
    actual, bias = read_matrix(path, entries["enc.0.qkv"])
    np.testing.assert_array_equal(actual, metal.unpack_matrix(codes, scales, metal.QUANTS[mode], 48))
    np.testing.assert_array_equal(bias[48:96], 0)
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    with np.load(path / "sink_states.npz") as seeds:
        assert seeds["enc_k_cache"].shape == (1, 3, 4, 16)
        assert seeds["cross_v_cache"].dtype == np.float16
    with pytest.raises(FileExistsError):
        metal.export_pack(model, tokens(model), provenance, path, val_only=True, quant=mode)


def test_reject_unlocked_export_and_mismatched_encoder(tmp_path):
    model = fixture()
    provenance = {"checkpoint_sha256": "aaa", "val_index_sha256": "val", "is_architecture_stub": True}
    out = tmp_path / "pack"
    with pytest.raises(ValueError, match="validation-only"):
        metal.export_pack(model, tokens(model), provenance, out, val_only=False, quant="w8")
    (tmp_path / "bundle_manifest.json").write_text(json.dumps({"split": "val", "checkpoint_sha256": "bbb"}))
    with pytest.raises(ValueError, match="provenance"):
        metal.export_pack(
            model, tokens(model), provenance, out, val_only=True, quant="w8", hybrid_encoder=tmp_path
        )
    assert not out.exists()
    model.lookahead_bins = 1
    with pytest.raises(ValueError, match="noncausal"):
        metal.export_pack(model, tokens(model), provenance, out, val_only=True, quant="w8")
    assert not out.exists()


def test_cli_requires_val_only_before_loading(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/export_sirloin_metal_pack.py"),
            "--checkpoint-dir",
            str(tmp_path / "missing"),
            "--out",
            str(tmp_path / "out"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2 and "--val-only" in result.stderr
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "change,match",
    [
        ("unexpected_split", "provenance"),
        ("wrong_wait", "WAIT"),
        ("no_map", "physical"),
        ("legacy_stop", "WAIT"),
        ("prompt_overflow", "prompt"),
        ("untied", "untied"),
    ],
)
def test_bad_runtime_contract_never_publishes(tmp_path, change, match):
    model = fixture()
    meta = tokens(model)
    provenance = {"checkpoint_sha256": "weights", "val_index_sha256": "val", "is_architecture_stub": True}
    out = tmp_path / "bad"
    if change == "unexpected_split":
        provenance["split"] = "other"
    elif change == "wrong_wait":
        meta["wait_id"] = meta["eos_id"]
    elif change == "no_map":
        model.day_input = None
    elif change == "legacy_stop":
        model.stop_mode = "eos"
    elif change == "prompt_overflow":
        meta["prefix_tokens"] = [2] * 128
    elif change == "untied":
        model.whisper.proj_out.weight = torch.nn.Parameter(model.whisper.proj_out.weight.detach().clone() + 1)
    with pytest.raises(ValueError, match=match):
        metal.export_pack(model, meta, provenance, out, val_only=True, quant="w8")
    assert not out.exists()


def test_hybrid_uses_validated_original_encoder_only(tmp_path):
    model = fixture()
    provenance = {"checkpoint_sha256": "weights", "val_index_sha256": "val", "is_architecture_stub": True}
    source = tmp_path / "coreml"
    meta = tokens(model)
    schema = metal.export_pack(model, meta, provenance, source, val_only=True, quant="w8")
    schema.update(
        schema_version=2,
        arch_variant="ane_bc1s",
        attn_impl="matmul4d",
        pass2_max_bins=32,
        functions={
            "causal_step": {"package": ane.ENCODER},
            "pass2_bidir": {"package": ane.ENCODER},
            "prefill": {"package": ane.DECODER},
        },
    )
    del schema["metal"]
    (source / metal.WEIGHTS).unlink()
    for pack in [ane.ENCODER, ane.DECODER]:
        (source / pack).mkdir()
        (source / pack / "fixture").write_text(pack)
    (source / "bundle_manifest.json").write_text(json.dumps(schema))
    dest = tmp_path / "hybrid"
    spec = metal.export_pack(model, meta, provenance, dest, val_only=True, quant="w4", hybrid_encoder=source)
    assert (dest / ane.ENCODER / "fixture").read_text() == ane.ENCODER and not (dest / ane.DECODER).exists()
    assert spec["metal"]["encoder_quant"] == "w8" and spec["metal"]["quant_mode"] == "w4"
    assert all(k == "vocab" or k.startswith("dec.") for k in spec["metal"]["tensors"])
    assert set(spec["functions"]) == {"causal_step", "pass2_bidir"}
    for path in metal.SIDECARS:
        assert (dest / path).read_bytes() == (source / path).read_bytes()
    schema["day_affines"]["channel_order"].reverse()
    (source / "bundle_manifest.json").write_text(json.dumps(schema))
    with pytest.raises(ValueError, match="provenance"):
        metal.export_pack(
            model, meta, provenance, tmp_path / "wrong", val_only=True, quant="w4", hybrid_encoder=source
        )


def test_encoder_only_does_not_materialize_coreml_decoder(monkeypatch):
    model = fixture()

    def unexpected_decoder(*args, **kwargs):
        pytest.fail("Direct hybrid export should not construct a Core ML decoder")

    monkeypatch.setattr(ane, "Decoder", unexpected_decoder)
    functions = ane.build_functions(model, "ane_bc1s", "matmul4d", encoder_only=True, pass2_bins=32)
    assert set(functions) == {"causal_step", "pass2_bidir"}
    assert functions["causal_step"][0].network is functions["pass2_bidir"][0].network
    with pytest.raises(ValueError, match="matmul4d"):
        ane.build_functions(model, "ane_bc1s", "sdpa", encoder_only=True, pass2_bins=32)
    model.prefix_sink_bins = 3
    with pytest.raises(ValueError, match="four sinks"):
        ane.build_functions(model, "ane_bc1s", "matmul4d", encoder_only=True, pass2_bins=32)


def test_direct_hybrid_conversion(tmp_path):
    pytest.importorskip("coremltools")
    model = fixture(channels=256)
    provenance = {
        "checkpoint_sha256": "test-weights",
        "val_index_sha256": "val",
        "is_architecture_stub": True,
    }
    out = tmp_path / "hybrid"
    spec = metal.export_pack(
        model, tokens(model), provenance, out, val_only=True, quant="w6", build_hybrid_encoder="w8"
    )
    assert spec["pass2_max_bins"] == 64
    assert spec["metal"]["encoder_quant"] == "w8" and spec["quant"] == "w6"
    assert (out / ane.ENCODER).is_dir() and not (out / ane.DECODER).exists()
    assert spec["day_affines"]["channel_order"][:64] == list(range(32, 96))
    assert set(spec["functions"]) == {"causal_step", "pass2_bidir"}
    assert all(s["package"] == ane.ENCODER for s in spec["functions"].values())
    assert not any(k.startswith("enc.") for k in spec["metal"]["tensors"])


@pytest.mark.parametrize("source,build", [(None, "bad"), ("other", "w8")])
def test_invalid_hybrid_source_fails_before_conversion(tmp_path, source, build):
    model = fixture()
    with pytest.raises(ValueError, match="encoder source"):
        metal.export_pack(
            model,
            tokens(model),
            {},
            tmp_path / "bad",
            val_only=True,
            quant="w8",
            hybrid_encoder=source,
            build_hybrid_encoder=build,
        )
    assert not (tmp_path / "bad").exists()


V2_PROVENANCE = {
    "split": "val",
    "checkpoint_sha256": "a" * 64,
    "val_index_sha256": "b" * 64,
    "train_index_sha256": "c" * 64,
    "is_architecture_stub": True,
}


@pytest.mark.parametrize("channels", [256, 512])
def test_fp32_preprocess_preserves_day_transform_and_shares_matrices(tmp_path, channels):
    model = fixture(channels=channels, day_ids=(2, 5))
    a, b = tmp_path / "legacy", tmp_path / "precise"
    args = model, tokens(model), V2_PROVENANCE
    first = metal.export_pack(*args, a, val_only=True, quant="w8")
    second = metal.export_pack(*args, b, val_only=True, quant="w8", fp32_preprocess=True)
    assert first["day_affines"]["dtype"] == "<f2" and second["day_affines"]["dtype"] == "<f4"
    expected = np.concatenate(
        [x.detach().cpu().numpy().ravel() for day in (2, 5) for x in ane.day_affine(model, day)]
    )
    np.testing.assert_array_equal(np.fromfile(b / "day_affines.bin", "<f4"), expected)
    np.testing.assert_array_equal(np.fromfile(a / "day_affines.bin", "<f2"), expected.astype("<f2"))
    left, right = (f.read_bytes() for f in (a / metal.WEIGHTS, b / metal.WEIGHTS))
    assert len(left) == len(right)
    for name, t in second["metal"]["tensors"].items():
        start = t["offset"]
        extent = slice(start, start + t["bytes"])
        if name == "smooth":
            assert t["bits"] == 32 and t["bytes"] == 28
            taps = (-model.augment.grid.square() / (2 * model.augment.eval_smooth_sd**2)).exp()
            np.testing.assert_array_equal(
                np.frombuffer(right[extent], "<f4"), (taps / taps.sum()).numpy().ravel()
            )
        else:
            assert t == first["metal"]["tensors"][name] and left[extent] == right[extent]
    with pytest.raises(ValueError, match="standalone"):
        metal.export_pack(
            *args, tmp_path / "hybrid", val_only=True, quant="w8", fp32_preprocess=True, hybrid_encoder=a
        )


@pytest.mark.parametrize("entry", ["double_gelu", "single_gelu"])
@pytest.mark.parametrize("channels", [256, 512])
def test_native_revision_reuses_live_matrices(tmp_path, entry, channels):
    model = fixture(channels=channels)
    model.neural_entry_mode = entry
    original = model.prefix_sink.detach().numpy()[0].copy()
    a, b = tmp_path / "half", tmp_path / "compact"
    first, second = [
        metal.export_pack(
            model,
            tokens(model),
            V2_PROVENANCE,
            dest,
            val_only=True,
            quant="w8",
            kv_cache=kv,
        )
        for dest, kv in [(a, "fp16"), (b, "q8_0")]
    ]
    for meta in (first, second):
        assert meta["pass2_max_bins"] == meta["neural_capacity"] == 64
        assert meta["functions"] == {}
        assert meta["metal"]["version"] == 2
        assert meta["metal"].get("neural_entry_mode", "double_gelu") == entry
        assert meta["metal"]["quant_overrides"] == {}
    assert second["metal"]["kv_cache"] == "q8_0"
    assert first["metal"]["weight_sha256"] == second["metal"]["weight_sha256"]
    assert (a / metal.WEIGHTS).read_bytes() == (b / metal.WEIGHTS).read_bytes()
    with np.load(a / "sink_states.npz") as seeds:
        assert seeds["prefix_sink"].dtype == np.float32
        np.testing.assert_array_equal(seeds["prefix_sink"], original)
    assert not list(a.glob("*.mlpackage"))


def test_live_only_has_no_revision_inputs(tmp_path):
    model = fixture()
    model.mode_embedding = None
    meta = metal.export_pack(model, tokens(model), V2_PROVENANCE, tmp_path, val_only=True, quant="w8")
    assert meta["pass2_max_bins"] == 0
    with np.load(tmp_path / "sink_states.npz") as seeds:
        assert "prefix_sink" not in seeds


def test_training_profile_overrides_joint_tensors_and_mixed_defaults(tmp_path):
    model = fixture(d=48, heads=3, vocab=163)
    profile = {
        "split": "train",
        "checkpoint_sha256": V2_PROVENANCE["checkpoint_sha256"],
        "train_index_sha256": V2_PROVENANCE["train_index_sha256"],
        "tensors": {
            "dec.0.fc1": 8,
            "enc.0.qkv": "fp16",
            "vocab": "w4",
            "down.0.0": 16,
            "cross_kv": 6,
        },
    }
    source = tmp_path / "sensitivity.json"
    source.write_text(json.dumps(profile))
    dest = tmp_path / "trained"
    meta = metal.export_pack(
        model,
        tokens(model),
        V2_PROVENANCE,
        dest,
        quant="mixed_w4_w6",
        quant_profile=source,
        val_only=True,
    )
    spec = meta["metal"]
    assert meta["train_index_sha256"] == profile["train_index_sha256"]
    assert spec["quant_overrides"] == {
        "dec.0.fc1": 8,
        "enc.0.qkv": 16,
        "vocab": 4,
        "down.0.0": 16,
        "cross_kv": 6,
    }
    assert spec["quant_mode"] == meta["quant"] == "mixed_w4_w6"
    for name, t in spec["tensors"].items():
        default = 16 if t["raw"] or name == "ctc" else 4 if name.endswith((".fc1", ".fc2")) else 6
        assert t["bits"] == spec["quant_overrides"].get(name, default), name
    for name, weight, precision in [
        ("vocab", model.whisper.model.decoder.embed_tokens.weight, "w4"),
        ("dec.0.fc1", model.whisper.model.decoder.layers[0].fc1.weight, "w8"),
        ("enc.0.fc2", model.whisper.model.encoder.layers[0].fc2.weight, "w4"),
    ]:
        actual, _ = read_matrix(dest, spec["tensors"][name])
        packed, params, _ = metal.pack_matrix(weight, precision)
        expected = metal.unpack_matrix(packed, params, metal.QUANTS[precision], weight.shape[1])
        np.testing.assert_array_equal(actual, expected)


def test_quant_profile_keys_and_values_are_strict(tmp_path):
    source = tmp_path / "duplicate.json"
    source.write_text('{"dec.0.qkv": 4, "dec.0.qkv": 8}')
    with pytest.raises(ValueError, match="Duplicate"):
        metal.quant_overrides(source, V2_PROVENANCE)
    assert metal.quant_overrides({"vocab": 6, "cross_kv": "w8"}, V2_PROVENANCE) == {
        "vocab": "w6",
        "cross_kv": "w8",
    }
    profile = {
        "split": "train",
        "tensors": {"vocab": 6},
        "checkpoint_sha256": V2_PROVENANCE["checkpoint_sha256"],
        "train_index_sha256": V2_PROVENANCE["train_index_sha256"],
    }
    # Do not trust a provenance claim that cannot be independently checked.
    with pytest.raises(ValueError, match="training index"):
        metal.quant_overrides(profile, {"checkpoint_sha256": profile["checkpoint_sha256"]})
    with pytest.raises(ValueError, match="training index"):
        metal.quant_overrides(profile, {**V2_PROVENANCE, "train_index_sha256": "d" * 64})


@pytest.mark.parametrize(
    "profile,match",
    [
        ({"split": "val", "tensors": {"vocab": 4}}, "training-only"),
        ({"tensors": {"vocab": 8}}, "training-only"),
        (
            {"split": "train", "checkpoint_sha256": "bad", "tensors": {"vocab": 4}},
            "checkpoint",
        ),
        (
            {
                "split": "train",
                "checkpoint_sha256": "a" * 64,
                "train_index_sha256": "z",
                "tensors": {"vocab": 4},
            },
            "training index",
        ),
        ({"ctc": 4}, "protected"),
        ({"down.0.1.ln": 4}, "protected"),
        ({"enc.0.self_attn.q_proj": 4}, "Unknown"),
        ({"vocab": True}, "Invalid"),
        ({"vocab": 4.0}, "Invalid"),
        ({"vocab": "w3"}, "Invalid"),
        ({"vocab": "mixed_w4_w6"}, "Invalid"),
        ([], "nonempty"),
        ({}, "nonempty"),
    ],
)
def test_invalid_profile_is_atomic(tmp_path, profile, match):
    model = fixture()
    with pytest.raises(ValueError, match=match):
        metal.export_pack(
            model,
            tokens(model),
            V2_PROVENANCE,
            tmp_path / "bad",
            val_only=True,
            quant="w4",
            quant_profile=profile,
        )
    assert list(tmp_path.iterdir()) == []


def test_unknown_cache_cannot_be_published(tmp_path):
    model = fixture()
    with pytest.raises(ValueError, match="KV cache"):
        metal.export_pack(
            model,
            tokens(model),
            V2_PROVENANCE,
            tmp_path / "bad",
            val_only=True,
            quant="w8",
            kv_cache="int4",
        )
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("mode", ["q8_cross_blocks", "q11_0"])
def test_wide_cache_geometry_and_weight_independence(tmp_path, mode):
    small_heads = fixture()
    with pytest.raises(ValueError, match="64-wide"):
        metal.export_pack(
            small_heads,
            tokens(small_heads),
            V2_PROVENANCE,
            tmp_path / "invalid",
            val_only=True,
            quant="w8",
            kv_cache=mode,
        )
    assert not (tmp_path / "invalid").exists()
    model = fixture(d=128, heads=2)
    reports = []
    for cache in ("q8_0", mode):
        out = tmp_path / cache
        metal.export_pack(model, tokens(model), V2_PROVENANCE, out, val_only=True, quant="w8", kv_cache=cache)
        pack = json.loads((out / "bundle_manifest.json").read_text())["metal"]
        assert pack["kv_cache"] == cache
        reports.append(pack)
    assert reports[0]["weight_sha256"] == reports[1]["weight_sha256"]


def test_predecoded_token_bytes_cover_whisper_alphabet_and_variable_lengths(tmp_path):
    model = fixture()
    meta = tokens(model)
    model.whisper.config.eos_token_id = 4
    meta.update(eos_id=4, prefix_tokens=[5])
    meta["tokenizer"]["model"]["vocab"] = {"Ġhi": 1, "Ċ": 0, "Ā": 2, "Ã©": 3}
    metal.export_pack(model, meta, V2_PROVENANCE, tmp_path, val_only=True, quant="w8")
    with np.load(tmp_path / "sink_states.npz") as tensors:
        array = tensors["byte_decoder"]
        assert array.dtype == np.dtype("uint8") and array.ndim == 1
        control, payload = array.tobytes().split(b"\0", 1)
    header = json.loads(control)
    tokenizer = (tmp_path / "tokenizer_meta.json").read_bytes()
    assert json.loads(tokenizer) == meta
    assert header.pop("tokenizer_sha256") == hashlib.sha256(tokenizer).hexdigest()
    assert header == {k: v for k, v in meta.items() if k != "tokenizer"}
    assert payload == b"\1\0\n\3\0 hi\1\0\0\2\0\xc3\xa9"


@pytest.mark.parametrize("vocabulary", [{"abc": 0, "b": 0}, {"a": -1}, {"": 0}, {}, {"🙂": 0}, {"x": True}])
def test_invalid_byte_decoder_aborts_before_publishing(tmp_path, vocabulary):
    model = fixture()
    meta = tokens(model)
    meta["tokenizer"]["model"]["vocab"] = vocabulary
    with pytest.raises(ValueError, match="BPE"):
        metal.export_pack(model, meta, V2_PROVENANCE, tmp_path / "bad", val_only=True, quant="w8")
    assert list(tmp_path.iterdir()) == []
