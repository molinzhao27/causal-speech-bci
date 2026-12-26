"""CPU-only Android export, validation provenance, and native replay protocol checks."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
VERIFY = ROOT / "mobile/android_bci/verification"
sys.path[:0] = [str(VERIFY), str(ROOT / "scripts"), str(ROOT / "mobile/iphone_causal_bci/Verification")]
import convert_qwen35_linear as convert
import export_fettuccine_pack as fett
import export_qwen35_metal as q35
import make_android_fixtures as fixtures
import parity_metrics as gates
import qwen35_fixture as qfixture
import verify_android_parity as verify
from pack_io import read_json, sha256, write_json
from qwen35_parity import unpack as unpack_metal
from replay_cases import load_cases
from replay_runner import check_reports, variants

from bit_experiments import fettuccine_whisper as fw

INDEX = hashlib.sha256(b"val fixture").hexdigest()


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def test_original_metal_export_bytes():
    # Frozen from the pre-Android exporter, including tensor and final page padding.
    file = io.BytesIO()
    writer = q35.Writer(file)
    for bits in q35.BITS:
        x = (torch.arange(24 * 96).reshape(24, 96) % 1009 - 498) / 2048
        writer.tensor(f"layer.{bits}", x, bits)
    writer.tensor("norm", torch.tensor([2.0, 3.0, -0.75]))
    writer.align(16384)
    assert writer.sha.hexdigest() == "e86a800924ab6d8b988abe75a459d9a57cc1a096a56bfa2d329b58853867c307"
    assert [t["offset"] for t in writer.tensors.values()] == [0, 1536, 3584, 6144, 10752]
    assert writer.tensors["norm"] == {"offset": 10752, "bytes": 12, "rows": 1, "cols": 3, "bits": 0}


@pytest.mark.parametrize("bits", q35.BITS)
@pytest.mark.parametrize("refine", [0, 2, 4])
def test_linear_matrix_layout_and_dequantization(bits, refine):
    w = torch.randn(24, 96, generator=torch.Generator().manual_seed(901)) * 0.045
    w[0, :32] = 0.0
    w[1, 32:64] = -0.25
    w[2, :32] = torch.linspace(-1, 1, 32)
    packed = q35.pack_linear(w, bits, refine)
    metal = q35.pack_matrix(w, bits, refine)
    q, params = q35.quantize(w, bits, refine)
    n = w.numel() * bits // 8
    if bits == 16:
        assert packed.tobytes() == q.tobytes()
    else:
        raw = np.unpackbits(packed[:n], bitorder="little").reshape(-1, bits)
        np.testing.assert_array_equal(raw @ (1 << np.arange(bits)), q.ravel())
        assert packed[n:].tobytes() == params.tobytes()
    after = convert.unpack_linear(packed, bits, *w.shape)
    np.testing.assert_array_equal(after.view("u2"), unpack_metal(metal, bits, *w.shape).view("u2"))
    assert convert.unswizzle(metal, bits, *w.shape)[0].tobytes() == q.tobytes()


def make_qwen_panels(root, layout):
    root.mkdir()
    (root / convert.TOKENIZER).write_bytes(b"{}")
    rng = torch.Generator().manual_seed(9)
    with (root / convert.WEIGHTS).open("wb") as file:
        writer = q35.Writer(file, layout)
        for name, bits in zip(["vocab", "0.in", "0.out", "0.ff", "0.down"], [8, 4, 6, 16, 4]):
            writer.tensor(name, torch.randn(2056 if name == "vocab" else 24, 96, generator=rng), bits)
            writer.tensor(name + ".norm", torch.randn(96, generator=rng))
        writer.align(q35.PAGE)
        manifest = {
            "schema": 1,
            "groupSize": 32,
            "weightSHA256": writer.sha.hexdigest(),
            "weightBytes": file.tell(),
            "tensors": writer.tensors,
            "tokenizerSHA256": sha256(root / convert.TOKENIZER),
        }
    if layout == "linear":
        manifest = q35.linear_manifest(manifest, INDEX)
    write_json(root / convert.MANIFEST, manifest)
    return manifest


def test_streamed_converter_exact_across_panels(tmp_path, monkeypatch):
    old, direct, new = (tmp_path / n for n in ("old", "direct", "converted"))
    source = make_qwen_panels(old, "metal_simd")
    target = make_qwen_panels(direct, "linear")
    original = Path.read_bytes

    def guard(self):
        assert self.name != convert.WEIGHTS, "Whole-file weight read"
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", guard)
    converted = convert.convert(old, new, val_only=True, chunk_rows=16, val_index_sha256=INDEX)
    assert converted == target == read_json(new / convert.MANIFEST)
    assert sha256(new / convert.WEIGHTS) == target["weightSHA256"] != source["weightSHA256"]
    assert sha256(old / convert.WEIGHTS) == source["weightSHA256"]
    assert (old / convert.TOKENIZER).read_bytes() == (new / convert.TOKENIZER).read_bytes()
    with pytest.raises(ValueError, match="schema=1"):
        convert.convert(new, tmp_path / "redo", val_only=True)
    with pytest.raises(ValueError, match="val-only"):
        convert.convert(old, tmp_path / "redo", val_only=False)
    with (old / convert.WEIGHTS).open("r+b") as handle:
        handle.write(b"bad")
    with pytest.raises(ValueError, match="SHA-256"):
        convert.convert(old, tmp_path / "bad", val_only=True)
    assert not (tmp_path / "bad").exists()


def provenance(model):
    return {
        "split": "val",
        "checkpoint_sha256": fett.model_fingerprint(model),
        "val_index_sha256": INDEX,
        "is_architecture_stub": True,
    }


@pytest.mark.parametrize(
    "channels,condition,quant,kind,day_input",
    [
        (512, "zero_shot", "fp16", 0, False),
        (256, "ortho4x128", "w8", 1, True),
        (512, "shift_scale_ortho4x128", "w6", 1, True),
        (256, "affine", "w4", 2, False),
        (512, "latent_so", "mixed_w4_w6", 0, False),
        (256, "latent_shift_scale_so", "w8", 0, True),
        (512, "so512", "fp16", 2, True),
        (256, "ortho4x128_plus_latent_so", "mixed_w4_w6", 1, True),
    ],
)
def test_fettuccine_roundtrip(tmp_path, channels, condition, quant, kind, day_input):
    model, tokens = fett.make_synthetic(channels=channels, condition=condition, day_input=day_input)
    pack = tmp_path / "pack"
    prov = provenance(model)
    manifest = fett.export_pack(model, tokens, prov, pack, val_only=True, quant=quant)
    assert manifest == read_json(pack / fett.MANIFEST)
    assert manifest["pre_adapter_kind"] == kind
    assert manifest["channel_order"] == fw.array_channel_groups(channels).flatten().tolist()
    assert manifest["capacity_bins"] == 1500
    assert manifest["weight_bytes"] == (pack / fett.WEIGHTS).stat().st_size
    assert manifest["weight_sha256"] == sha256(pack / fett.WEIGHTS)
    assert manifest["has_day_input"] == day_input == (pack / fett.DAYS).exists()
    assert manifest["has_latent_adapter"] == ("latent" in condition)
    ts = manifest["tensors"]
    assert all(t["offset"] % 256 == 0 for t in ts.values())
    assert ts["enc.0.qkv"]["rows"] == 3 * manifest["d_model"]
    assert ts["cross_kv"]["rows"] == 2 * manifest["n_dec_layers"] * manifest["d_model"]
    assert ts["smooth"]["bits"] == 32 and ts["smooth"]["cols"] == 13
    assert ts["down.0.0.ln"]["raw"] and ts["enc.0.self_ln"]["raw"]
    assert ts["up.0"]["rows"] == 2 * manifest["widths"][-1]
    assert ts["enc.0.fc1"]["bits"] == {"w8": 8, "w6": 6, "w4": 4, "fp16": 16, "mixed_w4_w6": 4}[quant]
    if kind:
        assert ts["pre_adapter.weight"]["cols"] == (128 if kind == 1 else channels)
        assert ts["pre_adapter.weight"]["bits"] == 32
    if "latent" in condition:
        assert ts["latent_adapter.weight"]["bits"] == 32
    with np.load(pack / fett.SIDECARS, allow_pickle=False) as data:
        assert data["enc_embed_positions"].shape == (1500, manifest["d_model"])
        assert data["dec_embed_positions"].shape == (448, manifest["d_model"])
        assert data["byte_decoder"].dtype == np.uint8
    assert fett.model_fingerprint(model) == prov["checkpoint_sha256"]
    summary = fett.verify_roundtrip(model, pack, val_only=True, max_tokens=4)
    assert summary["bins"] == [320, 1500, 1723]
    assert summary["greedy_equal"] and summary["logits_max_abs"] < 0.0001
    assert summary["encoder_hidden_max_abs"] < 0.0005


@pytest.mark.parametrize(
    "arm",
    ["block_affine4x128", "shift_scale_so512", "lowrank_affine", "ortho4x128_shuffled", "closed_form_shift_scale"],
)
@torch.inference_mode()
def test_masked_recalibration_and_adaptive_windows(tmp_path, arm):
    model, meta = fett.make_synthetic(channels=256, condition=arm, day_input=True)
    fett.export_pack(model, meta, provenance(model), tmp_path, val_only=True)
    sim = fett.FettuccineSimulator(tmp_path, val_only=True)
    x = torch.randn(1723, 256)
    x[15] = -100
    pad = x.eq(-100).all(-1, keepdim=True)
    y = model.pre_adapter(x).masked_fill(pad, -100)
    y = model.day_input(y[None], [3]).masked_fill(pad, -100)
    y = model.augment(y).masked_fill(pad, 0)[0]
    got = sim.preprocess(x, 3)
    for i in (0, 12, 241, 666, 1499):
        first = i * len(x) // 1500
        last = ((i + 1) * len(x) + 1499) // 1500
        torch.testing.assert_close(got[:, i], y[first:last].mean(0), atol=3e-6, rtol=1e-5)
    short = sim.preprocess(x[:320], 3)
    assert not short[:, 320:].count_nonzero() and not short[:, 15].count_nonzero()
    # Unseen days and explicit interior -100 padding must have the same effect.
    padded = torch.nn.functional.pad(x[:320], (0, 0, 0, 1180), value=-100.0)
    torch.testing.assert_close(sim.preprocess(padded, -1), sim.preprocess(x[:320], 45))


def test_fettuccine_integrity_and_val_only(tmp_path):
    model, tokens = fett.make_synthetic()
    prov = provenance(model)
    for key, value in [("split", "train"), ("val_index_sha256", "bad"), ("checkpoint_sha256", "")]:
        with pytest.raises(ValueError):
            fett.export_pack(model, tokens, {**prov, key: value}, tmp_path, val_only=True)
    with pytest.raises(ValueError):
        fett.export_pack(model, tokens, prov, tmp_path, val_only=False)
    fett.export_pack(model, tokens, prov, tmp_path, val_only=True)
    with pytest.raises(FileExistsError):
        fett.export_pack(model, tokens, prov, tmp_path, val_only=True)
    with pytest.raises(ValueError, match="index mismatch"):
        fett.FettuccineSimulator(tmp_path, val_only=True, val_index_sha256="0" * 64)
    with (tmp_path / fett.WEIGHTS).open("r+b") as file:
        file.write(b"bad")
    with pytest.raises(ValueError, match="SHA-256"):
        fett.FettuccineSimulator(tmp_path, val_only=True)


def test_standalone_fettuccine_simulation(tmp_path):
    model, tokens = fett.make_synthetic(channels=128, condition="ortho4x128_plus_latent_so", day_input=True)
    prov = provenance(model)
    fett.export_pack(model, tokens, prov, tmp_path, val_only=True, quant="w6")
    raw = [torch.randn(33, 128, generator=torch.Generator().manual_seed(99))]
    ids = [tokens["prefix_tokens"]]
    with pytest.raises(ValueError, match="val-only"):
        fett.simulate_fettuccine_pack(tmp_path, raw, ids, val_only=False)
    got = fett.simulate_fettuccine_pack(
        tmp_path, raw, ids, day_ids=[8], max_tokens=3, val_index_sha256=prov["val_index_sha256"], val_only=True
    )
    fett.quantized_reference(model, "w6")
    with torch.inference_mode():
        hidden = model.encode(raw, day_ids=[8])
        output = model.whisper(encoder_outputs=hidden, decoder_input_ids=torch.tensor(ids), use_cache=False)
        expected = model.greedy(raw, ids[0], 3, day_ids=[8])
    torch.testing.assert_close(got["encoder_hidden"], hidden.last_hidden_state, atol=0.0001, rtol=0.0001)
    torch.testing.assert_close(got["logits"], output.logits, atol=0.0001, rtol=0.0001)
    assert got["greedy_ids"] == [expected[0].tokens]


@pytest.mark.parametrize("model", q35.MODELS)
def test_qwen_exporter_cli_and_direct_conversion(tmp_path, monkeypatch, model):
    """Use an offline two-layer snapshot to exercise the real exporter traversal."""
    import huggingface_hub
    from safetensors.torch import save_file

    d, ff, vocab = qfixture.D, qfixture.FF, qfixture.V
    monkeypatch.setitem(q35.MODELS, model, (d, ff))
    monkeypatch.setattr(q35, "LAYERS", qfixture.LAYERS)
    monkeypatch.setattr(q35, "VOCAB", vocab)
    monkeypatch.setattr(q35, "tokenizer_pack", lambda _: qfixture.tokenizer_spec())
    cfg = {
        "model_type": "qwen3_5_text",
        "hidden_size": d,
        "intermediate_size": ff,
        "num_hidden_layers": 24,
        "layer_types": q35.LAYERS,
        "head_dim": 256,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 16,
        "vocab_size": vocab,
        "eos_token_id": 248044,
        "attention_bias": False,
        "attn_output_gate": True,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": True,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25},
    }
    snapshot = tmp_path / "local-snapshot"
    snapshot.mkdir()
    write_json(snapshot / "config.json", {"text_config": cfg})
    shapes = {"embed_tokens.weight": (vocab, d), "norm.weight": (d,)}
    for i in range(2):
        for k in ("input_layernorm", "post_attention_layernorm"):
            shapes[f"layers.{i}.{k}.weight"] = (d,)
        for k in ("gate", "up", "down"):
            shapes[f"layers.{i}.mlp.{k}_proj.weight"] = (d, ff) if k == "down" else (ff, d)
    for k, shape in {
        "in_proj_qkv.weight": (6144, d),
        "in_proj_z.weight": (2048, d),
        "out_proj.weight": (d, 2048),
        "in_proj_a.weight": (16, d),
        "in_proj_b.weight": (16, d),
        "conv1d.weight": (6144, 1, 4),
        "A_log": (16,),
        "dt_bias": (16,),
        "norm.weight": (128,),
    }.items():
        shapes["layers.0.linear_attn." + k] = shape
    for k, shape in {
        "q_proj.weight": (4096, d),
        "k_proj.weight": (512, d),
        "v_proj.weight": (512, d),
        "o_proj.weight": (d, 2048),
        "q_norm.weight": (256,),
        "k_norm.weight": (256,),
    }.items():
        shapes["layers.1.self_attn." + k] = shape
    # Exact dyadic values keep the frozen bytes independent of the platform's normal RNG.
    tensors = {}
    for i, (key, shape) in enumerate(shapes.items()):
        codes = (17 * torch.arange(int(np.prod(shape)), dtype=torch.int32) + i) % 127
        tensors[q35.PREFIX + key] = (codes.view(shape) - 63).float() / 256
    save_file(tensors, snapshot / "weights.safetensors")
    write_json(snapshot / "model.safetensors.index.json", {"weight_map": dict.fromkeys(tensors, "weights.safetensors")})

    def local(name, *, local_files_only):
        assert local_files_only and name == model
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", local)
    for layout in ("default", *q35.LAYOUTS):
        dest = tmp_path / layout
        args = [
            "export",
            "--val-only",
            "--out",
            str(dest),
            "--bits",
            "4",
            "--attention-bits",
            "6",
            "--embedding-bits",
            "8",
            "--val-index-sha256",
            INDEX,
        ]
        if model != q35.SUPPORTED_MODELS[0]:
            args += ["--model", model]
        if layout != "default":
            args += ["--layout", layout]
        monkeypatch.setattr(sys, "argv", args)
        q35.main()
        if layout != "linear":
            manifest = read_json(dest / convert.MANIFEST)
            assert manifest["schema"] == 1 and "layout" not in manifest and "linearLayout" not in manifest
    converted = tmp_path / "converted"
    convert.convert(tmp_path / "default", converted, val_only=True, chunk_rows=24, val_index_sha256=INDEX)
    for name in (convert.MANIFEST, convert.TOKENIZER, convert.WEIGHTS):
        assert sha256(tmp_path / "default" / name) == sha256(tmp_path / "metal_simd" / name)
        assert sha256(converted / name) == sha256(tmp_path / "linear" / name)
    manifest = read_json(converted / convert.MANIFEST)
    assert manifest["schema"] == 2 and manifest["layout"] == "linear" and manifest["val_index_sha256"] == INDEX
    assert manifest["linearLayout"]["alignment"] == 256
    # Captured from the original offline traversal for both small models.
    # Each manifest hash covers the legacy JSON bytes and the two payload hashes.
    frozen = {
        "Qwen/Qwen3.5-0.8B-Base": (
            "7fe0e9daf585bc25013a07f80865316a021606c1eab4bfd0eac89d3e5c0ce075",
            "d4548c862215174a743f4810fd25161203b0c6bdd6f1ed6660bdae77c52e9d96",
        ),
        "Qwen/Qwen3.5-2B-Base": (
            "6fc1f2623ec6670dae18b509e68556260c48c617b0cb1f3c6826dc85cf891d89",
            "fddd642a5fa2033ebec94c56d9e2ceeb0c43a5c2f51da6f1ebdac3217034e7f4",
        ),
    }
    assert tuple(sha256(tmp_path / layout / convert.MANIFEST) for layout in q35.LAYOUTS) == frozen[model]
    with pytest.raises(ValueError, match="val-only"):
        q35.export(SimpleNamespace(val_only=False))


# Published Qwen Base configs and text-only safetensors shapes. Both use 16
# DeltaNet keys, including 9B, whose embedding and logits matrices are distinct.
WIDE_QWEN = [
    ("Qwen/Qwen3.5-4B-Base", 2560, 9216, True, 2_923_233_280),
    ("Qwen/Qwen3.5-9B-Base", 4096, 12288, False, 6_510_936_064),
]


def _wide_snapshot(root, monkeypatch, model, d, ff, tied, *, small=False):
    import huggingface_hub

    config = {
        "model_type": "qwen3_5_text",
        "hidden_size": d,
        "intermediate_size": ff,
        "num_hidden_layers": 32,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 8,
        "hidden_act": "silu",
        "attention_bias": False,
        "attn_output_gate": True,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "rms_norm_eps": 1e-6,
        "vocab_size": 248320,
        "eos_token_id": 248044,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10_000_000, "partial_rotary_factor": 0.25},
    }
    if tied:
        config["tie_word_embeddings"] = True  # 9B only declares this on the outer config.
    if small:
        d, ff = qfixture.D, qfixture.FF
        monkeypatch.setitem(q35.LARGE_MODELS, model, (d, ff))
        monkeypatch.setattr(q35, "VOCAB", qfixture.V)
        monkeypatch.setattr(q35, "LARGE_LAYERS", qfixture.LAYERS)
        config.update(hidden_size=d, intermediate_size=ff, vocab_size=qfixture.V, layer_types=qfixture.LAYERS)
    snapshot = root / "local-snapshot"
    snapshot.mkdir()
    write_json(snapshot / "config.json", {"text_config": config, "tie_word_embeddings": tied})
    shapes = {q35.PREFIX + "embed_tokens.weight": (q35.VOCAB, d), q35.PREFIX + "norm.weight": (d,)}
    if not tied:
        shapes["lm_head.weight"] = (q35.VOCAB, d)
    for i, kind in enumerate(config["layer_types"]):
        p = q35.PREFIX + f"layers.{i}."
        shapes[p + "input_layernorm.weight"] = shapes[p + "post_attention_layernorm.weight"] = (d,)
        shapes[p + "mlp.gate_proj.weight"] = shapes[p + "mlp.up_proj.weight"] = (ff, d)
        shapes[p + "mlp.down_proj.weight"] = (d, ff)
        if kind == "linear_attention":
            p += "linear_attn."
            shapes[p + "in_proj_qkv.weight"] = (8192, d)
            shapes[p + "in_proj_z.weight"] = (4096, d)
            shapes[p + "out_proj.weight"] = (d, 4096)
            shapes[p + "in_proj_a.weight"] = shapes[p + "in_proj_b.weight"] = (32, d)
            shapes[p + "conv1d.weight"] = (8192, 1, 4)
            shapes[p + "A_log"] = shapes[p + "dt_bias"] = (32,)
            shapes[p + "norm.weight"] = (128,)
        else:
            p += "self_attn."
            shapes[p + "q_proj.weight"] = (8192, d)
            shapes[p + "k_proj.weight"] = shapes[p + "v_proj.weight"] = (1024, d)
            shapes[p + "o_proj.weight"] = (d, 4096)
            shapes[p + "q_norm.weight"] = shapes[p + "k_norm.weight"] = (256,)
    write_json(snapshot / "model.safetensors.index.json", {"weight_map": dict.fromkeys(shapes, "text.safetensors")})

    def local(name, *, local_files_only):
        assert name == model and local_files_only
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", local)
    monkeypatch.setattr(q35, "tokenizer_pack", lambda _: qfixture.tokenizer_spec())
    return config, shapes, snapshot


def _wide_export(root, model, layout):
    args = SimpleNamespace(
        val_only=True,
        model=model,
        out=root,
        layout=layout,
        refine=2,
        bits=4,
        embedding_bits=8,
        attention_bits=None,
        val_index_sha256=INDEX,
    )
    q35.export(args)
    return read_json(root / convert.MANIFEST)


@pytest.mark.parametrize("model,d,ff,tied,size", WIDE_QWEN)
def test_wide_qwen_all_source_shapes_and_64bit_offsets(tmp_path, monkeypatch, model, d, ff, tied, size):
    """Traverse all 426/427 original tensors on PyTorch meta without allocating their payloads."""
    from contextlib import nullcontext

    from tablet_inputs import qwen_precision

    cfg, shapes, _ = _wide_snapshot(tmp_path, monkeypatch, model, d, ff, tied)
    assert len(shapes) == (426 if tied else 427)
    for key, wrong in (
        ("linear_num_key_heads", 32),
        ("linear_num_value_heads", 16),
        ("num_key_value_heads", 2),
        ("num_attention_heads", 8),
        ("tie_word_embeddings", not tied),
        ("layer_types", q35.LAYERS),
        ("num_hidden_layers", 24),
        ("linear_key_head_dim", 64),
        ("intermediate_size", 6144),
    ):
        with pytest.raises(ValueError, match=key):
            q35.validate_config(model, dict(cfg, **{key: wrong}))
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        q35.validate_config(model, cfg, tie_word_embeddings=not tied)

    class ShapeWriter(q35.Writer):
        def align(self, alignment):
            self.file.seek(-self.file.tell() % alignment, 1)

        def tensor(self, name, x, bits=0, refine=2):
            self.align(256)
            rows, cols = x.shape if x.ndim == 2 else (1, x.numel())
            assert x.is_meta
            length = rows * cols * {0: 1024, 4: 160, 8: 272}[bits] // 256
            self.tensors[name] = {"offset": self.file.tell(), "bytes": length, "rows": rows, "cols": cols, "bits": bits}
            self.file.seek(length, 1)

    source = SimpleNamespace(get_tensor=lambda key: torch.empty(shapes[key], device="meta"))
    monkeypatch.setattr(q35, "safe_open", lambda *a, **kw: nullcontext(source))
    monkeypatch.setattr(q35, "Writer", ShapeWriter)
    for layout in q35.LAYOUTS:
        manifest = _wide_export(tmp_path / layout, model, layout)
        convert.validate_model(manifest)
        tensors = manifest["tensors"]
        assert manifest["schema"] == (2 if layout == "linear" else 1)
        if tied and layout == "linear":
            assert qwen_precision(manifest, "4B") == "W4E8"
            with pytest.raises(ValueError, match="linearNumKeyHeads"):
                qwen_precision(dict(manifest, linearNumKeyHeads=32), "4B")
            with pytest.raises(ValueError, match="real linear"):
                qwen_precision(dict(manifest, is_architecture_stub=True), "4B")
        else:
            with pytest.raises(ValueError, match="real linear"):
                qwen_precision(manifest, "4B")
        assert manifest["weightBytes"] == size
        assert len(tensors) == (274 if tied else 275)
        assert manifest["tieWordEmbeddings"] is tied and ("lm_head" in tensors) != tied
        assert (manifest["linearNumKeyHeads"], manifest["linearNumValueHeads"]) == (16, 32)
        assert (manifest["numAttentionHeads"], manifest["numKeyValueHeads"]) == (16, 4)
        assert manifest["layerTypes"] == cfg["layer_types"]
        assert (tensors["31.down"]["offset"] > (1 << 32)) == (not tied)
        if not tied:
            assert tensors["lm_head"]["rows"] == 248320 and tensors["lm_head"]["bits"] == 8
        for i in range(32):
            delta = i % 4 != 3
            assert tensors[f"{i}.in"]["rows"] == (12288 if delta else 10240)
            assert tensors[f"{i}.out"]["cols"] == 4096
            assert tensors[f"{i}.ff"]["rows"] == 2 * ff and tensors[f"{i}.down"]["cols"] == ff
            if delta:
                assert tensors[f"{i}.conv"]["cols"] == 8192 and tensors[f"{i}.ab"]["rows"] == 64
                assert tensors[f"{i}.gate"]["cols"] == 192
    victim = "lm_head" if not tied else "31.qk"
    del tensors[victim]
    with pytest.raises(ValueError, match=victim):
        convert.validate_model(manifest)
    shapes[q35.PREFIX + "layers.0.linear_attn.in_proj_qkv.weight"] = (12288, d)
    with pytest.raises(ValueError, match=r"in_proj_qkv.weight.*8192"):
        _wide_export(tmp_path / "bad", model, "linear")
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("model,d,ff,tied,size", WIDE_QWEN)
def test_wide_qwen_safetensors_conversion_and_projection_order(tmp_path, monkeypatch, model, d, ff, tied, size):
    """Real W4E8 serialization with reduced hidden width and unscaled attention heads."""
    from safetensors.torch import save_file

    _, shapes, snapshot = _wide_snapshot(tmp_path, monkeypatch, model, d, ff, tied, small=True)
    gen = torch.Generator().manual_seed(835)
    tensors = {k: (torch.randn(shape, generator=gen) * 0.025).bfloat16() for k, shape in shapes.items()}
    save_file(tensors, snapshot / "text.safetensors")
    metal, direct, converted = [tmp_path / key for key in ("metal", "direct", "converted")]
    _wide_export(metal, model, "metal_simd")
    manifest = _wide_export(direct, model, "linear")
    assert manifest == convert.convert(metal, converted, val_only=True, chunk_rows=24, val_index_sha256=INDEX)
    for filename in (convert.MANIFEST, convert.TOKENIZER, convert.WEIGHTS):
        assert (direct / filename).read_bytes() == (converted / filename).read_bytes()
    packed = qfixture._unpack_tensors(direct, manifest)

    def param(name):
        return tensors[q35.PREFIX + name]

    def quantized(w, bits=4):
        codes, scales = q35.quantize(w, bits, 2)
        if bits == 8:
            data = codes.view("i1").astype("f4") * scales
        else:
            data = codes.astype("f4") * scales[:, :1] + scales[:, 1:]
        return torch.from_numpy(data.reshape(w.shape)).half().float()

    assert torch.equal(packed["vocab"], quantized(param("embed_tokens.weight"), 8))
    if not tied:
        assert torch.equal(packed["lm_head"], quantized(tensors["lm_head.weight"], 8))
        assert not torch.equal(packed["lm_head"], packed["vocab"])
    a = "layers.0.linear_attn."
    for key, actual in zip(("qkv", "z"), packed["0.in"].split([8192, 4096]), strict=True):
        assert torch.equal(actual, quantized(param(a + f"in_proj_{key}.weight")))
    assert torch.equal(packed["0.conv"], param(a + "conv1d.weight").squeeze(1).T.float())
    assert torch.equal(packed["0.ab"], torch.cat([param(a + f"in_proj_{k}.weight") for k in "ab"]).float())
    assert torch.equal(
        packed["0.gate"].flatten(), torch.cat([param(a + k) for k in ("A_log", "dt_bias", "norm.weight")]).float()
    )
    for key, actual in zip("qkv", packed["1.in"].split([8192, 1024, 1024]), strict=True):
        assert torch.equal(actual, quantized(param(f"layers.1.self_attn.{key}_proj.weight")))
    for i, key in enumerate(("gate", "up")):
        assert torch.equal(packed["1.ff"][i::2], quantized(param(f"layers.1.mlp.{key}_proj.weight")))
    if not tied:
        index = snapshot / "model.safetensors.index.json"
        mapping = read_json(index)
        del mapping["weight_map"]["lm_head.weight"]
        write_json(index, mapping)
        with pytest.raises(ValueError, match="lm_head.weight"):
            _wide_export(tmp_path / "missing", model, "linear")


@pytest.mark.parametrize("model", q35.LARGE_MODELS)
def test_wide_qwen_pytorch_trie_flat_streamed_and_output_head(tmp_path, model):
    original = qfixture.weights(127, model=model)
    corpus = {
        "split": "val",
        "val_index_sha256": INDEX,
        "candidates": ["", "yes", "yes a", "yes b", "yes"],
        "format": "rawLower",
    }
    tokenizer = qfixture.Tokenizer(qfixture.tokenizer_spec())
    sequences = [qfixture.tokenize(tokenizer, "rawLower", text) for text in corpus["candidates"]]
    for layout in q35.LAYOUTS:
        directory = tmp_path / layout
        manifest = qfixture.write_pack(directory, original, layout, INDEX, val_only=True, model=model)
        with pytest.raises(ValueError, match="output head"):
            qfixture._PackedWeights(directory, dict(manifest, tieWordEmbeddings=not manifest["tieWordEmbeddings"]))
        with pytest.raises(ValueError, match="layout"):
            qfixture._PackedWeights(directory, dict(manifest, layout="unexpected"))
        w = qfixture.load_tiny(directory, INDEX, val_only=True)
        scores = qfixture.score(w, sequences, trie=False)
        reference = qfixture.packed_reference(directory, manifest, corpus, val_only=True)
        streamed = qfixture.score(qfixture._PackedWeights(directory, manifest), sequences, trie=True)
        assert reference["scores"][0] == -50 and reference["scores"][1] == reference["scores"][-1]
        for flat, tree, panel in zip(scores[1], reference["token_scores"], streamed[1], strict=True):
            np.testing.assert_allclose(tree, flat, atol=1e-5, rtol=0)
            np.testing.assert_allclose(panel, tree, atol=1e-5, rtol=0)
        if model == q35.UNTIED_MODEL:
            # A 9B implementation that silently reuses the input table must fail this test.
            wrong = qfixture.score(dict(w, lm_head=w["vocab"]), sequences, trie=True)
            assert not np.allclose(wrong[0], scores[0])
        if layout == "metal_simd":
            baseline = reference
        else:
            assert reference == baseline
            # Use the original, pre-quantization synthetic checkpoint for
            # the same BF16 sentence and token gates as parity_metrics.qwen35.
            golden = qfixture.golden(w, original, tokenizer, corpus["format"], corpus["candidates"])
            for key, limit in (("scores", 0.18), ("token_scores", 0.07)):
                assert golden[key] == reference[key]
                actual = np.asarray(reference[key]) if key == "scores" else np.concatenate(reference[key])
                bf16 = golden["bf16_" + key]
                expected = np.asarray(bf16) if key == "scores" else np.concatenate(bf16)
                assert np.sqrt(np.mean((actual - expected) ** 2)) <= limit


def test_grouped_delta_matches_dense_pytorch_recurrence_and_gqa_sdpa():
    """Independent convolution, recurrent-state update and attention on a fork."""
    from torch.nn import functional as F

    weights = {key: value for key, (value, _) in qfixture.weights(159, model=q35.UNTIED_MODEL).items()}
    x = torch.randn(6, qfixture.D, generator=torch.Generator().manual_seed(17))
    parents = torch.tensor([-1, 0, 1, 1, 3, 4])
    depths = torch.tensor([0, 1, 2, 2, 3, 4])
    mixed = F.linear(x, weights["0.in"])
    actual = qfixture._delta(mixed, x, parents, depths, weights, "0.")
    full = F.linear(x, weights["1.in"])
    attended = qfixture._gqa(full, parents, depths, weights, "1.")
    for chain in ([0, 1, 2], [0, 1, 3, 4, 5]):
        length = len(chain)
        convolved = F.conv1d(mixed[chain, :8192].T[None], weights["0.conv"].T[:, None, :], padding=3, groups=8192)[
            0, :, :length
        ].T
        q, k, v = F.silu(convolved).view(length, 64, 128).split((16, 16, 32), 1)
        paired = torch.arange(32) // 2
        q = q[:, paired] / (q[:, paired].square().sum(-1, keepdim=True) + 1e-6).sqrt() / 128**0.5
        k = k[:, paired] / (k[:, paired].square().sum(-1, keepdim=True) + 1e-6).sqrt()
        a, b = F.linear(x[chain], weights["0.ab"]).chunk(2, -1)
        log_a, bias, norm = weights["0.gate"].split([32, 32, 128])
        decay = (-log_a.exp() * F.softplus(a + bias)).exp()
        state = torch.zeros(32, 128, 128)
        expected = []
        for t in range(length):
            state *= decay[t, :, None, None]
            error = v[t] - torch.einsum("hi,hij->hj", k[t], state)
            state += b[t, :, None, None].sigmoid() * torch.einsum("hi,hj->hij", k[t], error)
            y = torch.einsum("hi,hij->hj", q[t], state)
            expected.append(F.rms_norm(y, (128,), norm, eps=1e-6).flatten())
        expected = torch.stack(expected) * F.silu(mixed[chain, 8192:])
        torch.testing.assert_close(actual[chain], expected, rtol=2e-5, atol=2e-6)

        q, k, v = full[chain].split([8192, 1024, 1024], -1)
        q, gate = q.view(length, 16, 512).chunk(2, -1)
        qnorm, knorm = weights["1.qk"].chunk(2)
        angles = torch.outer(torch.arange(length).float(), 1e7 ** (-torch.arange(32).float() / 32))
        rotation = torch.polar(torch.ones_like(angles), angles)[:, None, :]

        def rope(t, scale, rotation=rotation):
            t = F.rms_norm(t, (256,), scale, eps=1e-6)
            z = torch.complex(t[..., :32], t[..., 32:64]) * rotation
            return torch.cat([z.real, z.imag, t[..., 64:]], -1).transpose(0, 1)

        repeated = torch.arange(16) // 4
        expected = (
            F.scaled_dot_product_attention(
                rope(q, qnorm),
                rope(k.view(length, 4, 256), knorm)[repeated],
                v.view(length, 4, 256).transpose(0, 1)[repeated],
                is_causal=True,
            ).transpose(0, 1)
            * gate.sigmoid()
        )
        torch.testing.assert_close(attended[chain], expected.flatten(1), rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("width", [9216, 12288])
def test_wide_converter_caps_panels_and_verifies_written_bytes(tmp_path, monkeypatch, width):
    import tracemalloc

    path = tmp_path / "metal"
    path.mkdir()
    (path / convert.TOKENIZER).write_bytes(b"{}")
    rows = convert.panel_rows(width, 1 << 30)
    assert rows % 8 == 0 and rows * width <= 1 << 20 < (rows + 8) * width
    raw = torch.randn(2 * rows + 8, width, generator=torch.Generator().manual_seed(7))
    with (path / convert.WEIGHTS).open("wb") as file:
        writer = q35.Writer(file)
        writer.tensor("vocab", raw, 4)
        writer.align(q35.PAGE)
        manifest = {
            "schema": 1,
            "groupSize": 32,
            "tensors": writer.tensors,
            "weightBytes": file.tell(),
            "weightSHA256": writer.sha.hexdigest(),
            "tokenizerSHA256": sha256(path / convert.TOKENIZER),
        }
    write_json(path / convert.MANIFEST, manifest)
    original_read = convert._read
    lengths = []

    def bounded(handle, offset, size):
        lengths.append(size)
        assert size <= 1 << 20
        return original_read(handle, offset, size)

    monkeypatch.setattr(convert, "_read", bounded)
    tracemalloc.start()
    try:
        result = convert.convert(path, tmp_path / "linear", val_only=True, chunk_rows=1 << 30)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 64 * (1 << 20)  # NumPy/Python scratch only, independent of interpreter and Torch imports.
    assert lengths.count(rows * width * 5 // 8) == 4  # two full source panels, each read twice
    direct = q35.pack_linear(raw, 4).tobytes()
    assert (tmp_path / "linear" / convert.WEIGHTS).read_bytes()[: len(direct)] == direct
    assert result["weightBytes"] == manifest["weightBytes"]

    def corrupt(handle, offset, size):
        blob = bounded(handle, offset, size)
        if handle.mode == "rb+" and offset == rows * width // 2:
            return bytes([blob[0] ^ 1]) + blob[1:]
        return blob

    monkeypatch.setattr(convert, "_read", corrupt)
    with pytest.raises(ValueError, match=f"bitwise verification at row {rows}"):
        convert.convert(path, tmp_path / "bad", val_only=True, chunk_rows=1 << 30)
    assert not (tmp_path / "bad").exists()


def save_local_backbone(directory, model, tokens):
    """Round-trip a genuine byte-level WhisperTokenizerFast with a tiny local vocabulary."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import WhisperTokenizerFast

    backbone = fett.WhisperForConditionalGeneration(deepcopy(model.whisper.config))
    backbone.config.suppress_tokens = backbone.config.begin_suppress_tokens = None
    backbone.save_pretrained(directory)
    eos = "<|endoftext|>"
    vocab = dict(tokens["tokenizer"]["model"]["vocab"])
    vocab.update(
        {
            eos: tokens["eos_id"],
            "<|startoftranscript|>": tokens["prefix_tokens"][0],
            "<|notimestamps|>": tokens["prefix_tokens"][1],
        }
    )
    if tokens["wait_id"] != -1:
        vocab["<|nocaptions|>"] = tokens["wait_id"]
    for i in range(tokens["eos_id"], model.whisper.config.vocab_size):
        if i not in vocab.values():
            vocab[f"<|extra{i}|>"] = i
    raw = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    tokenizer = WhisperTokenizerFast(tokenizer_object=raw, unk_token=eos, eos_token=eos, bos_token=eos, pad_token=eos)
    tokenizer.save_pretrained(directory)


def iphone_trial(folder, day=8):
    (folder / "Spikes").mkdir(exist_ok=True)
    samples = np.random.default_rng(124).standard_normal((159, 256)).astype("<f2")
    samples.tofile(folder / "Spikes/trial_0.bin")
    trial = {"trial_id": 0, "day": day, "bins": len(samples), "spikes_file": "Spikes/trial_0.bin", "ref": "yes"}
    path = folder / "iphone_benchmark_bundle.json"
    write_json(
        path,
        {"split": "val", "val_index_sha256": INDEX, "chunk_bins": 16, "bin_ms": 20, "max_tokens": 4, "trials": [trial]},
    )
    return path


def direct_case(tmp, pipeline, pack, source, *options):
    tmp.mkdir()
    args = verify.parser().parse_args(
        [
            "--val-only",
            "--" + pipeline,
            str(pack),
            "--corpus",
            str(source),
            "--out",
            str(tmp / "reports"),
            *map(str, options),
        ]
    )
    (case,) = verify.inputs(args, tmp)
    return case


def assert_matching_probes(a, b):
    assert a.golden["trials"] == b.golden["trials"]
    with np.load(a.npz, allow_pickle=False) as got, np.load(b.npz, allow_pickle=False) as expected:
        assert set(got.files) == set(expected.files)
        for k in expected.files:
            np.testing.assert_allclose(got[k], expected[k], atol=0.0001, rtol=0.0001)


def test_pinned_iphone_qwen_reference(tmp_path, monkeypatch):
    import qwen35_reference as qref

    pack = tmp_path / "qwen"
    manifest = qfixture.write_pack(pack, qfixture.weights(42), "metal_simd", q35.T15_VAL_INDEX_SHA256, val_only=True)
    name = next(iter(q35.MODELS))
    write_json(pack / convert.MANIFEST, dict(manifest, modelName=name, is_architecture_stub=True))
    source = tmp_path / "soup3_nbest_b16_val.json"
    rows = [
        {
            "trial": i,
            "fold": "AB"[i % 2],
            "b3": [{"text": "yes"}],
            "b8": [{"text": "i can"}],
            "b16": [{"text": "yes"}, {"text": "no"}],
        }
        for i in range(713)
    ]
    write_json(source, {"rows": rows})
    monkeypatch.setattr(qref, "NBEST", sha256(source))
    golden = tmp_path / "rawLower.json"
    packed = qfixture.load_tiny(pack, q35.T15_VAL_INDEX_SHA256, val_only=True)
    scores = qfixture.golden(
        packed, qfixture.weights(42), qfixture.Tokenizer(qfixture.tokenizer_spec()), "rawLower", ["i can", "no", "yes"]
    )
    bf16 = {
        "split": "val",
        "source": qref.NBEST,
        "format": "rawLower",
        "model": name,
        "scores": scores["bf16_scores"],
        "tokens": scores["bf16_token_scores"],
    }
    write_json(golden, bf16)
    args = "qwen35", pack, source, "--golden", golden
    case = direct_case(tmp_path / "normalized", *args)
    assert case.corpus["candidates"] == ["i can", "no", "yes"]
    assert case.corpus["val_index_sha256"] == q35.T15_VAL_INDEX_SHA256
    assert case.golden["bf16_token_scores"] == bf16["tokens"]
    assert len(case.golden["token_scores"]) == 3 and len(case.corpus["trials"]) == 713
    assert case.corpus["trials"][12] == {"trial": 12, "b3": [2], "b8": [0], "b16": [2, 1]}
    assert case.reference_source == "iphone_bf16_and_packed_pytorch" and case.synthetic
    report = protocol_capture(case, tmp_path / "capture")
    report.update(flat_scores=scores["flat_scores"], flat_token_scores=scores["flat_token_scores"])
    assert gates.qwen35(case.corpus, case.golden, report, report)["token_packed_max_abs"] == 0.0
    for i, mutation in enumerate(({"split": "train"}, {"model": "unrelated"}, {"source": "0" * 64})):
        write_json(golden, dict(bf16, **mutation))
        with pytest.raises(ValueError, match="iPhone BF16 validation"):
            direct_case(tmp_path / f"invalid-{i}", *args)
    write_json(golden, bf16)
    write_json(source, {"rows": rows[:-1]})
    with pytest.raises(ValueError, match="pinned T15"):
        direct_case(tmp_path / "wrong-digest", *args)


def test_local_checkpoint_and_fitted_day(tmp_path):
    model, tokens = fett.make_synthetic(channels=256, condition="ortho4x128")
    save_local_backbone(tmp_path / "backbone", model, tokens)
    info = {
        "settings": {"split": "val"},
        "manifest": {"val_index_sha256": INDEX},
        "in_channels": 256,
        "is_architecture_stub": True,
        "architecture": {"adapter_widths": list(fett.SHAPES["tiny"][-1]), "lora_rank": 4},
    }
    write_json(tmp_path / "run.json", info)
    checkpoint = tmp_path / "BEST.pt"
    torch.save(dict(info, model=fett.fd.learned_state(model)), checkpoint)
    daily = {
        "split": "val",
        "val_index_sha256": INDEX,
        "checkpoint_sha256": sha256(checkpoint),
        "day_id": 8,
        "condition": model.condition,
        "pre_adapter": model.pre_adapter.state_dict(),
        "latent_adapter": model.latent_adapter.state_dict(),
    }
    adapter = tmp_path / "daily.pt"
    torch.save(daily, adapter)
    loaded, meta, prov = fett.load_checkpoint(checkpoint, val_only=True, adapter=adapter)
    manifest = fett.export_pack(loaded, meta, prov, tmp_path / "pack", val_only=True)
    assert manifest["adapter_day"] == 8 and manifest["adapter_sha256"] == sha256(adapter)
    assert manifest["pre_adapter_kind"] == 1
    args = "fettuccine", tmp_path / "pack", iphone_trial(tmp_path)
    expected = direct_case(tmp_path / "checkpoint", *args, "--checkpoint-dir", tmp_path, "--adapter", adapter)
    with pytest.raises(ValueError, match="allow-pack-self-reference"):
        direct_case(tmp_path / "no-opt-in", *args)
    actual = direct_case(tmp_path / "standalone", *args, "--allow-pack-self-reference")
    assert actual.reference_source == "pack_self_reference" and expected.reference_source == "checkpoint"
    assert_matching_probes(actual, expected)
    iphone_trial(tmp_path, day=3)
    with pytest.raises(ValueError, match="recording day"):
        direct_case(tmp_path / "wrong-day", *args, "--allow-pack-self-reference")
    for mutated in ({"day": 2}, {"split": "train"}, {"checkpoint_sha256": "0" * 64}, {"day_id": -1}):
        torch.save({**daily, **mutated}, adapter)
        with pytest.raises(ValueError):
            fett.load_checkpoint(checkpoint, val_only=True, adapter=adapter)


def test_local_sirloin_checkpoint_and_iphone_spikes(tmp_path):
    live = fixtures.live
    model, tokens = live.make_model(channels=256, center_tau=9.5)
    save_local_backbone(tmp_path / "backbone", model, tokens)
    arch = {
        "prefix_sink_bins": 4,
        "day_input_mode": "shift_scale_ortho",
        "unet_causal_mode": "frame_ln_stationary",
        "causal_input_center_tau_bins": 9.5,
        "ctc_tap": "adapter",
        "dual_mask_bidir_prob": 0.15,
    }
    info = {
        "manifest": {"past": [3, 8], "val_index_sha256": INDEX},
        "in_channels": 256,
        "widths": list(model.widths),
        "is_architecture_stub": True,
        "max_source_positions": model.max_source_positions,
        "wait_token_id": tokens["wait_id"],
        "stop_mode": "nocaptions",
        "config": arch,
    }
    write_json(tmp_path / "run.json", info)
    torch.save(dict(info, model=live.cw.learned_state(model)), tmp_path / "BEST.pt")
    loaded, tokens, provenance = live.ref.load_metal_checkpoint(tmp_path)
    pack = tmp_path / "pack"
    live.metal.export_pack(
        loaded, tokens, provenance, pack, quant="w6", kv_cache="fp16", val_only=True, fp32_preprocess=True
    )
    args = "sirloin", pack, iphone_trial(tmp_path), "--kv-cache", "q8_cross_blocks"
    expected = direct_case(tmp_path / "checkpoint", *args, "--checkpoint-dir", tmp_path)
    with pytest.raises(ValueError, match="allow-pack-self-reference"):
        direct_case(tmp_path / "no-opt-in", *args)
    actual = direct_case(tmp_path / "standalone", *args, "--allow-pack-self-reference")
    assert actual.reference_source == "pack_self_reference" and expected.reference_source == "checkpoint"
    assert actual.corpus["ilme_day"] == 3 and actual.corpus["trials"][0]["day"] == 8
    assert actual.corpus["trials"][0]["future_cuts"] == [16, 32, 64, 96, 112, 128]
    assert_matching_probes(actual, expected)
    path = args[2]
    source = read_json(path)
    write_json(path, dict(source, flush_bins=17))
    flushed = direct_case(tmp_path / "flushed", *args, "--allow-pack-self-reference")
    row = flushed.corpus["trials"][0]
    assert flushed.corpus["flush_bins"] == 0 and row["num_bins"] == 176 and row["recorded_bins"] == 159
    assert row["revision_bins"] == actual.corpus["trials"][0]["revision_bins"]
    for key in ("spikes", "future_spikes"):
        raw = np.fromfile(flushed.path.parent / row[key], "<f4").reshape(-1, 256)
        assert not np.any(raw[-17:])
    with np.load(flushed.npz, allow_pickle=False) as got, np.load(actual.npz, allow_pickle=False) as base:
        assert got["trial_0_ctc_blank"].shape == (176,)
        np.testing.assert_array_equal(got["trial_0_pass2_logits"], base["trial_0_pass2_logits"])
    source["trials"][0]["spikes_file"] = "Spikes/trial_1.bin"
    write_json(path, source)
    with pytest.raises(ValueError, match="iPhone validation trial"):
        direct_case(tmp_path / "invalid-iphone-path", *args, "--allow-pack-self-reference")


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    root = tmp_path_factory.mktemp("android") / "fixtures"
    subprocess.run(
        [sys.executable, str(VERIFY / "make_android_fixtures.py"), "--out", str(root), "--val-only"],
        check=True,
        cwd=root.parent,
    )
    return root


@pytest.fixture(scope="module")
def cases(generated):
    return load_cases(generated, val_only=True)


def test_fixture_matrix_and_provenance(generated, cases):
    assert len(cases) == 44
    matrix = list(fixtures.sirloin_variants("full"))
    assert sum(len(v[4]) for v in matrix) == 96
    assert {v[0] for v in matrix} == {"tiny", "base", "small"}
    live = [c for c in cases if c.pipeline == "sirloin"]
    assert {c.kv_cache for c in live} == set(fixtures.live.metal.KV_MODES)
    assert {c.manifest["quant"] for c in live} == set(fixtures.live.metal.PACK_QUANTS)
    assert {c.manifest["day_affines"]["dtype"] for c in live} == {"<f2", "<f4"}
    assert {c.manifest["in_channels"] for c in live} == {256, 512}
    assert {c.manifest["metal"]["ctc_tap"] for c in live} == {"adapter", "encoder"}
    assert {c.manifest["metal"]["unet_causal_mode"] for c in live} == {"frame_ln", "frame_ln_stationary"}
    assert {c.manifest["metal"].get("neural_entry_mode", "double_gelu") for c in live} == {"double_gelu", "single_gelu"}
    assert {c.manifest["metal"]["center_tau"] for c in live} == {0.0, 9.5}
    assert any(c.manifest["metal"]["quant_overrides"] for c in live)
    for c in live:
        spec = c.manifest["metal"]
        assert spec["version"] == 2 and spec["tensors"]["ctc"]["bits"] == 16
        assert spec["tensors"]["smooth"]["bits"] == (32 if c.manifest["day_affines"]["dtype"] == "<f4" else 16)
        assert c.corpus["ilme_day"] == min(c.manifest["day_affines"]["day_ids"]) == 3
        assert c.corpus["ilme_bins"] == 64 and c.corpus["trials"][0]["day"] == 8
        trial = c.golden["trials"][0]
        assert trial["max_future_delta"] == 0.0 and trial["future_boundaries"] == 7
        assert trial["greedy"]["token_ids"] and trial["beam3"]["token_ids"] and trial["pass2"]["token_ids"]
        with np.load(c.npz, allow_pickle=False) as arrays:
            assert set(arrays["trial_0_ctc_blank_winner"]) == {0, 1}
            assert not np.array_equal(arrays["trial_0_ctc_nonblank"], 1 - arrays["trial_0_ctc_blank"])
    for ch in (256, 512):
        packs = [c for c in cases if c.pipeline == "fettuccine" and c.manifest["in_channels"] == ch]
        assert {c.manifest["condition"] for c in packs} == set(fixtures.CONDITIONS)
        assert all(c.manifest["day_affines"]["day_ids"] == [3, 8] for c in packs)
        assert len({c.manifest["checkpoint_sha256"] for c in packs}) == 1
        assert len({c.manifest["val_index_sha256"] for c in packs}) == 1
        assert all([t["num_bins"] for t in c.corpus["trials"]] == [320, 1500, 1723] for c in packs)
    assert read_json(generated / "fixtures.json")["is_architecture_stub"] is True


def test_references_rebuilt_from_pack_bytes(cases, tmp_path):
    """Invoke the real pack-only path and compare to separately quantized PyTorch goldens."""
    for case in cases:
        if not case.speech:
            continue
        checked = direct_case(tmp_path / case.name, case.pipeline, case.pack, case.path, "--allow-pack-self-reference")
        assert_matching_probes(checked, case)


@torch.inference_mode()
def test_shared_weights_do_not_accumulate_kv_rounding(cases):
    live = fixtures.live
    case = next(c for c in cases if c.pipeline == "sirloin" and c.kv_cache == "fp16")
    model, tokens = live.make_model(seed=case.manifest["fixture_seed"], entry="single_gelu")
    row = case.corpus["trials"][0]
    raw, future = (
        torch.from_numpy(np.fromfile(case.path.parent / row[key], "<f4").reshape(-1, 512))
        for key in ("spikes", "future_spikes")
    )

    def probe(source, networks):
        background = live.ilme(source, networks, tokens, case.corpus["ilme_paths"])
        return live.probe(
            source, networks, tokens, row, raw, case.corpus["max_tokens"], future=future, background=background
        )

    modes = ("fp16", "q8_cross_blocks", "q11_0", "q8_decoder")
    for kv, shared in live.cache_variants(model, case.manifest, modes, val_only=True):
        actual, arrays = probe(model, shared)
        # The iOS quantizer folds and rounds some shared parameters in place.
        # Start from the original floating point model for each independent run.
        fresh, _ = live.make_model(seed=case.manifest["fixture_seed"], entry="single_gelu")
        expected, independent = probe(fresh, live.prepare(fresh, case.manifest, val_only=True, kv_cache=kv))
        assert actual == expected
        assert arrays.keys() == independent.keys()
        for key in arrays:
            np.testing.assert_array_equal(arrays[key], independent[key])


def test_fixture_qwen_formats_and_studio(cases):
    qwens = [c for c in cases if c.pipeline == "qwen35"]
    assert {c.manifest["schema"] for c in qwens} == {1, 2}
    for fmt in qfixture.FORMATS:
        left, right = [c.golden for c in qwens if c.corpus["format"] == fmt]
        assert len(left["candidates"]) > 16
        assert left["scores"] == right["scores"] and left["token_scores"] == right["token_scores"]
        np.testing.assert_allclose(left["scores"], right["flat_scores"], atol=1e-5, rtol=0)
        assert left["ids"][6] == left["ids"][7]  # NFC-equivalent candidates.
        assert (left["scores"][0] == -50) == (fmt == "rawLower")
        assert left["scores"][1] == left["scores"][-1]
    (studio,) = [c for c in cases if c.pipeline == "studio"]
    rows = studio.golden["clips"]
    assert [r["wakes"] for r in rows] == [0, 0, 0, 1, 1]
    assert [r["effective_bins"] for r in rows[:3]] == [273, 128, 79]
    joined = studio.corpus["clips"][0]
    played = fixtures.studio.playback(joined, np.arange(joined["bins"]))
    np.testing.assert_array_equal(played[:144], np.r_[0:64, 153:233])
    np.testing.assert_array_equal(played[144:], played[:129])
    assert rows[-1]["rollovers"] == 1 and rows[-1]["arrivals"][-1]["hold_goal"] == 24
    assert rows[-2]["arrivals"][-1]["hold_goal"] == 48
    assert rows[-2]["arrivals"][-1]["endpoint"] == "quiet"
    assert sum(len(r["arrivals"]) for r in rows) == 173


def protocol_capture(case, directory):
    """Shape a known-good transport capture without needing a compiled replay."""
    directory.mkdir()
    policy = "confla3" if case.pipeline == "studio" else "unconstrained"
    report = dict(
        deepcopy(case.golden),
        backend="cpu",
        policy=policy,
        probes_enabled=True,
        fast_int8=False,
        closed_gate_backend="cpu",
    )
    write_json(
        directory / "provenance.json",
        {
            "binary_sha256": INDEX,
            "pack_sha256": case.pack_sha256,
            "corpus_sha256": sha256(case.path),
            "backend": "cpu",
            "reference_source": case.reference_source,
        },
    )
    if case.speech:
        probes = directory / "probes"
        probes.mkdir()
        with np.load(case.npz, allow_pickle=False) as arrays:
            for key, array in arrays.items():
                array.tofile(probes / (key + ".bin"))
    elif case.pipeline == "qwen35":
        tokens = np.concatenate(report["token_scores"]).astype("<f4")
        report["probability_sha256"] = hashlib.sha256(tokens.tobytes()).hexdigest()
        write_json(directory / "repeat.json", report)
    else:
        with np.load(case.npz, allow_pickle=False) as arrays:
            for i, clip in enumerate(report["clips"]):
                trace = arrays[f"clip_{i}_ctc_nonblank"]
                for j, arrival in enumerate(clip["arrivals"]):
                    end = min(len(trace), (j + 1) * 16)
                    arrival["score"] = float(sorted(trace[max(0, end - 32) : end])[-2])
        count = sum(len(c["arrivals"]) for c in report["sequences"])
        write_json(directory / "paired.json", dict(report, paired_arrivals=count, paired_mismatches=0))
    for name in variants(case.pipeline):
        data = no_probes(report)
        data["modes"] = "greedy"
        if name == "fast_int8":
            data["fast_int8"] = True
        if name == "confla3":
            data["policy"] = "confla3"
            for t in data["trials"]:
                t["greedy"] = t["confla3"]
        write_json(directory / (name + ".json"), data)
    write_json(directory / "report.json", report)
    return report


def no_probes(report):
    data = dict(deepcopy(report), probes_enabled=False)
    for row in data.get("trials", []):
        for k in ("future_boundaries", "max_future_delta", "ilme_logprobs"):
            row.pop(k, None)
    return data


def test_all_parity_reports_and_val_guard(tmp_path, generated, cases):
    outputs = tmp_path / "captures"
    outputs.mkdir()
    for case in cases:
        protocol_capture(case, outputs / case.name)
    base = [
        sys.executable,
        str(VERIFY / "verify_android_parity.py"),
        "--val-only",
        "--backend",
        "cpu",
        "--fixtures",
        str(generated),
        "--check-reports",
        str(outputs),
    ]
    good = tmp_path / "good.json"
    subprocess.run([*base, "--out", str(good)], check=True)
    checked = read_json(good)
    assert checked["passed"] and len(checked["cases"]) == 44
    assert checked["require_full_validation"] is False and checked["binary_sha256"] == INDEX
    assert checked["reference_source"] == "synthetic_pytorch"
    assert checked["pack_sha256"] == {c.name: sha256(c.pack_files[0]) for c in cases}
    assert all(c["weight_sha256"] and c["binary_sha256"] == INDEX for c in checked["cases"])
    failed = subprocess.run(
        [*base, "--out", str(tmp_path / "invalid.json"), "--require-full-validation"], check=False, capture_output=True
    )
    assert failed.returncode == 2 and b"Synthetic fixtures cannot certify" in failed.stderr
    with pytest.raises(ValueError, match="val-only"):
        load_cases(generated, val_only=False)
    with pytest.raises(ValueError, match="empty"):
        load_cases(generated, val_only=True, names=["unknown"])
    (outputs / cases[0].name / "probes/trial_0_pass2_logits.bin").unlink()
    bad = tmp_path / "bad.json"
    result = subprocess.run([*base, "--out", str(bad)], check=False, capture_output=True)
    assert result.returncode == 1 and not read_json(bad)["passed"]
    assert b"trial_0_pass2_logits.bin" in result.stderr


@pytest.mark.parametrize(
    "field,needle",
    [
        ("future", "future perturbation"),
        ("missing", "coverage"),
        ("blank", "ctc_blank"),
        ("nonblank", "ctc_nonblank"),
        ("winner", "blank-winner"),
        ("ids", "token IDs"),
        ("beam8", "beam8 token IDs"),
        ("ilme", "ILME"),
        ("index", "index mismatch"),
        ("nan", "Nonfinite"),
        ("shape", "byte count"),
    ],
)
def test_sirloin_rejects_corruptions(cases, tmp_path, field, needle):
    case = cases[0]
    folder = tmp_path / "capture"
    report = protocol_capture(case, folder)
    row = report["trials"][0]
    if field == "future":
        row["max_future_delta"] = 1e-30
    elif field == "missing":
        row["future_boundaries"] -= 1
    elif field in ("ids", "beam8"):
        row["beam3" if field == "ids" else "beam8"]["token_ids"].append(123)
    elif field == "index":
        report["val_index_sha256"] = "1" * 64
    elif field == "ilme":
        row["ilme_logprobs"][0] += 0.02
    else:
        probe = {
            "blank": "ctc_blank",
            "nonblank": "ctc_nonblank",
            "winner": "ctc_blank_winner",
            "nan": "logits",
            "shape": "encoder_hidden",
        }[field]
        path = folder / "probes" / ("trial_0_" + probe + ".bin")
        values = np.fromfile(path, "u1" if field == "winner" else "<f4")
        if field == "shape":
            values = values[:-1]
        elif field == "nan":
            values[0] = np.nan
        else:
            values[0] = 1.0 if values[0] < 0.5 else 0.0
        values.tofile(path)
    write_json(folder / "report.json", report)
    with pytest.raises(ValueError, match=needle):
        check_reports(case, folder, "cpu")


def test_separate_logit_gates():
    # Each mutation crosses just one of the three independent thresholds.
    x = np.ones(1000, dtype="f4")
    for expected, actual in (
        (x, x + np.eye(1, 1000)[0] * 0.06),
        (x, x + 0.006),
        (x * 0.01, x * 0.01 + np.tile([0.001, -0.001], 500)),
    ):
        with pytest.raises(ValueError, match="cosine"):
            gates.compare_tensor(expected, actual, "logits")
    assert gates.compare_tensor(x, x, "logits")["cosine"] == 1


def test_qwen_probability_hash_and_bf16_gates(cases, tmp_path):
    case = next(c for c in cases if c.pipeline == "qwen35" and c.corpus["format"] == "rawLower")
    report = protocol_capture(case, tmp_path / "qwen")
    with pytest.raises(ValueError, match="prompt format"):
        gates.qwen35(case.corpus, case.golden, report, dict(report, format="spokenPrompt"))
    repeat = dict(report, probability_sha256="a" * 64)
    with pytest.raises(ValueError, match="Nondeterministic"):
        gates.qwen35(case.corpus, case.golden, report, repeat)
    with pytest.raises(ValueError, match="does not match"):
        gates.qwen35(case.corpus, case.golden, repeat, repeat)
    changed = deepcopy(report)
    changed["flat_scores"][1] += 1.1e-5
    with pytest.raises(ValueError, match="trie vs flat"):
        gates.qwen35(case.corpus, case.golden, changed, changed)
    changed = deepcopy(report)
    changed["scores"][0] = 0.0
    with pytest.raises(ValueError, match="sentinel"):
        gates.qwen35(case.corpus, case.golden, changed, changed)
    changed = deepcopy(case.golden)
    changed["bf16_scores"][1] -= 1.0
    changed["bf16_token_scores"][1][0] -= 1.0
    with pytest.raises(ValueError, match="BF16 RMSE"):
        gates.qwen35(case.corpus, changed, report, report)


def test_studio_rejects_control_wakes_and_unstable_holds(cases, tmp_path):
    case = next(c for c in cases if c.pipeline == "studio")
    folder = tmp_path / "studio"
    report = protocol_capture(case, folder)
    paired = read_json(folder / "paired.json")
    with pytest.raises(ValueError, match="turn-end LM"):
        check_reports(case, folder, "cpu", rescore=True)
    altered = deepcopy(report)
    altered["clips"][0]["arrivals"][1]["score"] = 0.03
    with pytest.raises(ValueError, match="Studio CTC score"):
        gates.evaluate(case, altered, None, repeat=paired)
    with pytest.raises(ValueError, match="paired|Paired"):
        gates.studio(case.corpus, case.golden, report, paired=dict(paired, paired_mismatches=1))
    report["clips"][0]["arrivals"][1]["awake"] = True
    with pytest.raises(ValueError, match="false control"):
        gates.studio(case.corpus, case.golden, report, paired=paired)
    report = deepcopy(case.golden)
    report["clips"][-2]["arrivals"][-1]["hold_goal"] = 24
    with pytest.raises(ValueError, match="hold_goal"):
        gates.studio(case.corpus, case.golden, report, paired=paired)


def test_nonval_input_fails_before_opening_recordings(cases, tmp_path):
    from replay_cases import corpus_files, load_case

    case = cases[0]
    corpus = deepcopy(case.corpus)
    corpus["trials"][0].update(split="train", spikes="missing.f32")
    with pytest.raises(ValueError, match="Non-validation trial"):
        corpus_files(case.path, corpus, case.pipeline, case.manifest)
    corpus["trials"][0].update(split="val", spikes="../wrong-file.f32")
    with pytest.raises(ValueError, match="bundle path"):
        corpus_files(case.path, corpus, case.pipeline, case.manifest)
    path = tmp_path / "corpus.json"
    write_json(path, dict(case.corpus, split="train"))
    with pytest.raises(ValueError, match="split=val"):
        load_case("reject", case.pipeline, case.pack, path, tmp_path / "missing.json", val_only=True)


@pytest.mark.parametrize(
    "script",
    [
        VERIFY / name
        for name in (
            "convert_qwen35_linear.py",
            "export_fettuccine_pack.py",
            "make_android_fixtures.py",
            "verify_android_parity.py",
        )
    ]
    + [ROOT / "scripts/export_qwen35_metal.py"],
)
def test_cli_requires_val_only(script, tmp_path):
    result = subprocess.run(
        [sys.executable, str(script), "--out", str(tmp_path / "absent")], capture_output=True, check=False
    )
    assert result.returncode != 0 and b"--val-only" in result.stderr
    assert not (tmp_path / "absent").exists()


def executable(path, source):
    path.write_text(f"#!{sys.executable}\n" + source)
    path.chmod(0o700)
    return path


# These stand-ins exercise only argument construction, transport and validation
# of existing captures. Numerical parity is measured by the real native CLI.
REPLAY_TRANSPORT = r"""
import json, os, sys, shutil
from pathlib import Path
args = sys.argv[1:]
def option(key):
    return args[args.index(key)+1]
assert '--val-only' in args
backend = option('--backend')
assert backend in ('vulkan', 'cpu')
target = Path(option('--out'))
if '--self-test' in args:
    data = {'self_test': True, 'passed': True, 'split': 'val'}
else:
    pack = Path(option(next(key for key in ('--sirloin', '--fettuccine', '--qwen35') if key in args)))
    corpus = Path(option('--studio-pack' if '--studio-pack' in args else '--corpus'))
    assert pack.is_dir() and corpus.is_file() and json.loads(corpus.read_text())['split'] == 'val'
    source = Path(os.environ['CAPTURES']) / target.parent.name
    if '--probe-out' in args:
        assert option('--modes') == ('greedy,beam3,beam8,pass2' if '--sirloin' in args else 'greedy')
        if '--sirloin' in args:
            assert '--kv-cache' in args
        shutil.copytree(source / 'probes', option('--probe-out'))
    assert ('--paced' in args) == (target.name == 'paced.json')
    assert ('--paired-arrivals' in args) == (target.name == 'paired.json')
    timed = target.name in ('paced.json', 'unpaced.json')
    report = 'report.json' if timed else target.name
    data = json.loads((source / report).read_text())
    assert ('--no-probes' in args) == (timed or target.name in ('fast_int8.json', 'cpu_gate.json', 'confla3.json'))
    assert ('--fast-int8' in args) == (target.name == 'fast_int8.json')
    if target.name == 'fast_int8.json':
        assert backend == 'cpu'
    if target.name == 'cpu_gate.json':
        assert option('--closed-gate-backend') == 'cpu'
    if target.name == 'confla3.json' or '--studio-pack' in args:
        assert option('--policy') == 'confla3'
    if timed:
        data['probes_enabled'] = False
        for row in data.get('trials', []):
            for key in ('max_future_delta', 'future_boundaries', 'ilme_logprobs'):
                row.pop(key, None)
    source_data = json.loads(corpus.read_text())
    n = sum((row['num_bins'] + 15)//16 for row in source_data.get('trials', []))
    n += sum((row['bins'] + 15)//16 for row in source_data.get('clips', []))
    data.update(paced='--paced' in args, chunk_ms=[7]*n, chunks_over_320ms=0,
                latency_ms={'p50': 7, 'p95': 7, 'p99': 7, 'max': 7})
data['backend'] = backend
target.write_text(json.dumps(data))
"""


ADB_TRANSPORT = r"""
import os, sys, subprocess, json, shlex, shutil
from pathlib import Path
prefix = '/data/local/tmp/bci_verify'
root = Path(os.environ['DEVICE'])
args = sys.argv[1:]
with (root / 'calls').open('a') as f:
    f.write(json.dumps(args)+'\n')
def mapped(name):
    assert name.startswith(prefix+'/') or name == prefix
    path = (root / 'staging' / name[len(prefix):].lstrip('/')).resolve()
    assert path.is_relative_to(root)
    return path
if args == ['-d', 'get-serialno']:
    print('usb')
elif args[0] == 'connect':
    assert args[1] == '127.0.0.1:7788'
else:
    assert args[:2] == ['-s', os.environ['SERIAL']]
    cmd, *rest = args[2:]
    if cmd == 'get-state':
        print('device')
    elif cmd == 'shell':
        if rest == ['getprop']:
            print('[ro.serialno]: [abc123]')
            print('[persist.other]: [' + os.environ['SERIAL'] + ']')
            print('[ro.product.model]: [tablet]')
        elif rest[0] == 'settings':
            assert rest[2:4] == ['system', 'screen_off_timeout']
            if rest[1] == 'get':
                print(os.environ.get('OLD_TIMEOUT', '30000'))
        elif rest[0] == 'input':
            assert rest == ['input', 'keyevent', 'KEYCODE_WAKEUP']
        elif rest[0] in ('vulkaninfo', 'dumpsys', 'cmd'):
            print(' '.join(rest))
            if rest == ['vulkaninfo'] and os.environ['SERIAL'] == 'usb':
                sys.exit(1)
        else:
            argv = [str(mapped(a)) if a.startswith(prefix) else a for a in shlex.split(rest[0])]
            if argv[0] == 'rm':
                assert argv[1] == '-rf' and Path(argv[2]).is_relative_to(root / 'staging')
                shutil.rmtree(argv[2])
            else:
                assert argv[0] in ('chmod', 'mkdir') or Path(argv[0]).is_relative_to(root / 'staging')
                subprocess.run(argv, check=True)
    elif cmd == 'push':
        assert Path(rest[0]).is_file() and 'golden' not in Path(rest[0]).name
        shutil.copyfile(rest[0], mapped(rest[1]))
    else:
        assert cmd == 'pull'
        source = mapped(rest[0])
        (shutil.copytree if source.is_dir() else shutil.copyfile)(source, rest[1])
"""


def test_replay_process_local(cases, generated, tmp_path):
    captures = tmp_path / "capture"
    captures.mkdir()
    replay = executable(tmp_path / "bci_replay", REPLAY_TRANSPORT)
    args = [
        "--val-only",
        "--replay",
        str(replay),
        "--self-test",
        "--with-timing",
        "--fixtures",
        str(generated),
        "--backend",
        "cpu",
        "--out",
        str(tmp_path / "report.json"),
    ]
    for pipeline in fixtures.PIPELINES:
        case = next(c for c in cases if c.pipeline == pipeline)
        protocol_capture(case, captures / case.name)
        args.extend(("--case", case.name))
    subprocess.run(
        [sys.executable, str(VERIFY / "verify_android_parity.py"), *args],
        check=True,
        env=dict(os.environ, CAPTURES=str(captures)),
    )
    report = read_json(tmp_path / "report.json")
    assert report["passed"] and report["self_test"] and len(report["cases"]) == 4
    for c in report["cases"]:
        if c["pipeline"] in ("sirloin", "studio"):
            assert c["metrics"]["paced"]["chunks_over_320ms"] == 0
            assert c["metrics"]["unpaced"]["latency_ms"]["p95"] == 7


@pytest.mark.parametrize(
    "pipeline,variant,change,reason",
    [
        ("sirloin", "confla3", {"policy": "unconstrained"}, "policy"),
        ("sirloin", "fast_int8", {"fast_int8": False}, "fast-int8"),
        ("fettuccine", "fast_int8", {"fast_int8": False}, "fast-int8"),
        ("studio", "cpu_gate", {"closed_gate_backend": "vulkan"}, "closed gate"),
    ],
)
def test_alternative_replays_cannot_masquerade_as_requested_modes(cases, tmp_path, pipeline, variant, change, reason):
    case = next(c for c in cases if c.pipeline == pipeline)
    folder = tmp_path / "alternatives"
    protocol_capture(case, folder)
    path = folder / (variant + ".json")
    original = read_json(path)
    write_json(path, dict(original, **change))
    with pytest.raises(ValueError, match=reason):
        check_reports(case, folder, "cpu")
    if case.speech:
        original["trials"][0]["greedy"]["token_ids"].append(1)
        write_json(path, original)
        with pytest.raises(ValueError, match="token IDs differ"):
            check_reports(case, folder, "cpu")


def test_paced_replay_requires_correct_latency_and_search_results(cases, tmp_path):
    case = next(c for c in cases if c.pipeline == "sirloin")
    folder = tmp_path / "timing"
    report = protocol_capture(case, folder)
    count = sum((t["num_bins"] + 15) // 16 for t in case.corpus["trials"])
    milliseconds = list(range(count))
    p50, p95, p99 = np.percentile(milliseconds, [50, 95, 99]).tolist()
    trace = dict(
        no_probes(report),
        chunk_ms=milliseconds,
        chunks_over_320ms=0,
        latency_ms={"p50": p50, "p95": p95, "p99": p99, "max": milliseconds[-1]},
    )
    write_json(folder / "unpaced.json", dict(trace, paced=False))
    paced = dict(trace, paced=True)
    write_json(folder / "paced.json", paced)
    assert check_reports(case, folder, "cpu", timing=True)["paced"]["chunks"] == count
    with pytest.raises(ValueError, match="backend"):
        check_reports(case, folder, "vulkan", timing=True)
    for changed, message in (
        ({"paced": False}, "pacing mode"),
        ({"probes_enabled": True}, "ran parity probes"),
        ({"trials": report["trials"]}, "ran parity probes"),
        ({"chunk_ms": milliseconds[:-1]}, "chunk latency"),
        ({"chunks_over_320ms": 1}, "deadline count"),
        ({"latency_ms": dict(trace["latency_ms"], p95=p50)}, "percentiles"),
        ({"chunk_ms": milliseconds[:-1] + [321], "chunks_over_320ms": 1}, "exceeded 320"),
        ({"trials": [dict(trace["trials"][0], beam3={"token_ids": []})]}, "replay IDs"),
    ):
        write_json(folder / "paced.json", dict(paced, **changed))
        with pytest.raises(ValueError, match=message):
            check_reports(case, folder, "cpu", timing=True)


@pytest.mark.parametrize("transport,serial", [(["--usb"], "usb"), (["--connect", "127.0.0.1:7788"], "127.0.0.1:7788")])
def test_tablet_script_staging_and_capture(cases, generated, tmp_path, transport, serial):
    device, reports, captures = (tmp_path / n for n in ("device", "tablet reports", "captures"))
    device.mkdir()
    captures.mkdir()
    case = next(c for c in cases if c.pipeline == ("sirloin" if serial == "usb" else "studio"))
    protocol_capture(case, captures / case.name)
    replay = executable(tmp_path / "bci_replay", REPLAY_TRANSPORT)
    adb = executable(tmp_path / "adb", ADB_TRANSPORT)
    env = dict(
        os.environ, PYTHON=sys.executable, ADB=str(adb), DEVICE=str(device), CAPTURES=str(captures), SERIAL=serial
    )
    command = [
        "bash",
        str(VERIFY / "run_on_tablet.sh"),
        "--replay",
        str(replay),
        "--fixtures",
        str(generated),
        "--out",
        str(reports),
        "--case",
        case.name,
        *transport,
    ]
    failed = subprocess.run(command, env=env, capture_output=True, check=False)
    assert failed.returncode != 0 and b"--val-only" in failed.stderr and not (device / "calls").exists()
    subprocess.run([*command, "--val-only"], env=env, check=True)
    summary = read_json(reports / "summary.json")
    assert summary["passed"] and summary["self_test"] and summary["backend"] == "vulkan"
    assert summary["cases"][0]["metrics"]["paced"]["chunks_over_320ms"] == 0
    assert (reports / "vulkaninfo.txt").is_file()
    assert (reports / "vkjson.txt").is_file() == (serial == "usb")
    for state in ("before", "after"):
        for kind in ("battery", "thermal"):
            assert (reports / f"{kind}-{state}.txt").is_file()
    assert not any((device / "staging").iterdir())
    calls = [json.loads(row) for row in (device / "calls").read_text().splitlines()]
    assert (reports / "getprop.txt").read_text().strip() == "[ro.product.model]: [tablet]"
    updates = [row[-1] for row in calls if "settings" in row and "put" in row]
    assert updates == ["2147483647", "30000"] and any("KEYCODE_WAKEUP" in row for row in calls)
    pushes = [Path(row[3]) for row in calls if "push" in row]
    assert set(pushes) == {replay, *case.pack_files, *case.inputs}
    assert (reports / case.name / "paced.json").is_file()


@pytest.mark.parametrize("timeout", ["null", "120000"])
def test_tablet_script_restores_timeout_on_error(tmp_path, timeout):
    adb = executable(tmp_path / "adb", ADB_TRANSPORT)
    failure = executable(tmp_path / "fail", "raise SystemExit(23)\n")
    env = dict(os.environ, ADB=str(adb), DEVICE=str(tmp_path), SERIAL="usb", PYTHON=str(failure), OLD_TIMEOUT=timeout)
    command = [
        "bash",
        str(VERIFY / "run_on_tablet.sh"),
        "--val-only",
        "--replay",
        str(failure),
        "--usb",
        "--fixtures",
        "unused",
        "--out",
        str(tmp_path / "output"),
    ]
    result = subprocess.run(command, env=env, capture_output=True, check=False)
    assert result.returncode == 23
    calls = [json.loads(line) for line in (tmp_path / "calls").read_text().splitlines()]
    settings = [row[4:] for row in calls if "settings" in row]
    restore = (
        ["delete", "system", "screen_off_timeout"]
        if timeout == "null"
        else ["put", "system", "screen_off_timeout", timeout]
    )
    assert settings == [
        ["get", "system", "screen_off_timeout"],
        ["put", "system", "screen_off_timeout", "2147483647"],
        restore,
    ]


@pytest.mark.parametrize("channels", [256, 512])
def test_swap_daily_pre_adapter_without_replacing_backbone(cases, channels):
    arms = {
        c.manifest["condition"]: c
        for c in cases
        if c.pipeline == "fettuccine" and c.manifest["in_channels"] == channels
    }
    base = arms["zero_shot"]
    sim = fett.FettuccineSimulator(base.pack, val_only=True)
    neural_weights = sim.data["project"][0]
    row = base.corpus["trials"][0]
    x = np.fromfile(base.path.parent / row["spikes"], "<f4").reshape(-1, channels)
    ids = [row["decoder_input_ids"]]
    for condition in ("ortho4x128", "affine", "shift_scale_ortho4x128", "zero_shot"):
        arm = arms[condition]
        sim.set_pre_adapter(arm.pack if condition != "zero_shot" else None, val_only=True)
        assert sim.data["project"][0] is neural_weights
        if condition != "zero_shot":
            with pytest.raises(ValueError, match="recording day"):
                sim.preprocess(x, 3)
        result = sim.probe([x], ids, day_ids=[row["day"]], max_tokens=base.corpus["max_tokens"])
        with np.load(arm.npz, allow_pickle=False) as expected:
            for k in ("encoder_hidden", "logits"):
                np.testing.assert_allclose(result[k][0].numpy(), expected["trial_0_" + k], atol=0.0001)
        assert result["greedy_ids"][0] == arm.golden["trials"][0]["greedy"]["token_ids"]
    with pytest.raises(ValueError, match="latent"):
        sim.set_pre_adapter(arms["latent_so"].pack, val_only=True)
    other = next(c for c in cases if c.pipeline == "fettuccine" and c.manifest["in_channels"] != channels)
    with pytest.raises(ValueError, match="index mismatch"):
        sim.set_pre_adapter(other.pack, val_only=True)
    assert sim.pre_adapter is None


def test_native_replay_against_synthetic_pytorch(generated, tmp_path):
    """Auto-detect a native build or use BCI_REPLAY to select one explicitly."""
    explicit = os.getenv("BCI_REPLAY")
    if explicit:
        binary = Path(explicit).expanduser().resolve(strict=True)
    else:
        paths = [VERIFY.parent / "target" / profile / "bci_replay_rs" for profile in ("release", "debug")]
        binary = next((p for p in paths if p.is_file() and os.access(p, os.X_OK)), None)
        if not binary:
            pytest.skip("Build bci_replay_rs or set BCI_REPLAY to run native validation")
    output = tmp_path / "native"
    subprocess.run(
        [
            sys.executable,
            str(VERIFY / "verify_android_parity.py"),
            "--val-only",
            "--fixtures",
            str(generated),
            "--replay",
            str(binary),
            "--backend",
            "cpu",
            "--self-test",
            "--out",
            str(output),
        ],
        check=True,
        timeout=480,
    )
    summary = read_json(output / "summary.json")
    assert summary["passed"] and summary["self_test"] and summary["binary_sha256"] == sha256(binary)
    assert len(summary["cases"]) == 44
    for case in summary["cases"]:
        assert case["passed"] and case["reference_source"] == "synthetic_pytorch"
        for key in variants(case["pipeline"]):
            assert key in case["metrics"]
    # Existing captures must be tied to the same tested pack and executable.
    provenance = output / summary["cases"][-1]["name"] / "provenance.json"
    write_json(provenance, dict(read_json(provenance), binary_sha256="0" * 64))
    recheck = tmp_path / "offline.json"
    result = subprocess.run(
        [
            sys.executable,
            str(VERIFY / "verify_android_parity.py"),
            "--val-only",
            "--fixtures",
            str(generated),
            "--backend",
            "cpu",
            "--check-reports",
            str(output),
            "--out",
            str(recheck),
        ],
        capture_output=True,
        check=False,
    )
    assert result.returncode == 1 and b"Mixed replay binary hashes" in result.stderr
    assert not read_json(recheck)["passed"]


@pytest.mark.parametrize(
    "pipeline,channels,target",
    [
        ("sirloin", 512, 713),
        ("sirloin", 256, 440),
        ("fettuccine", 512, 713),
        ("fettuccine", 256, 440),
        ("studio", 512, 771),
    ],
)
def test_full_validation_prohibits_partial_unsupported_and_short_sets(pipeline, channels, target):
    key = "clips" if pipeline == "studio" else "trials"
    rows = [{"id": i, "num_bins": 1500} for i in range(target)]
    case = SimpleNamespace(
        synthetic=False, pipeline=pipeline, manifest={"in_channels": channels}, corpus={key: rows}, golden={}
    )
    with pytest.raises(ValueError, match="Expected all"):
        gates.full_validation(SimpleNamespace(**{**vars(case), "corpus": {key: rows[:-1]}}))
    if pipeline == "fettuccine":
        with pytest.raises(ValueError, match="overlength"):
            gates.full_validation(case)
        rows[-1]["num_bins"] += 1
    assert gates.full_validation(case) == target
    case.manifest["in_channels"] = 128
    with pytest.raises(ValueError, match="No expected"):
        gates.full_validation(case)


def test_full_qwen_counts_trials_not_unique_candidates():
    from qwen35_reference import NBEST

    rows = [{"trial": i, "b3": [0], "b8": [1], "b16": [0, 1]} for i in range(713)]
    corpus = {
        "split": "val",
        "val_index_sha256": q35.T15_VAL_INDEX_SHA256,
        "candidates": ["no", "yes"],
        "trials": rows,
        "source": NBEST,
    }
    case = SimpleNamespace(synthetic=False, pipeline="qwen35", manifest={}, golden={}, corpus=corpus)
    assert gates.full_validation(case) == 713
    corpus["trials"] = rows[:-1]
    with pytest.raises(ValueError, match="713"):
        gates.full_validation(case)
    corpus["trials"] = rows
    corpus["val_index_sha256"] = INDEX
    with pytest.raises(ValueError, match="index mismatch"):
        gates.full_validation(case)
    corpus["val_index_sha256"] = q35.T15_VAL_INDEX_SHA256
    rows[0]["trial"] = False
    with pytest.raises(ValueError, match="trial sequence"):
        gates.full_validation(case)
    rows[0]["trial"] = 0
    for ids in ([2], [0, 0], [False], []):
        rows[32]["b8"] = ids
        with pytest.raises(ValueError, match="mapping"):
            gates.full_validation(case)
    rows[32]["b8"] = [1]
    corpus["candidates"].append("z")
    with pytest.raises(ValueError, match="coverage"):
        gates.full_validation(case)


@pytest.mark.parametrize("field", ["hold", "stable", "woke", "rolled", "refreshed", "score_bits"])
@pytest.mark.parametrize("synthetic", [True, False])
def test_mandatory_studio_arrival_fields(cases, field, synthetic):
    case = deepcopy(next(c for c in cases if c.pipeline == "studio"))
    case.manifest["is_architecture_stub"] = synthetic
    report = deepcopy(case.golden)
    count = sum(len(c["arrivals"]) for c in report["sequences"])
    paired = dict(deepcopy(report), paired_arrivals=count, paired_mismatches=0)
    for rows in (case.golden["clips"], case.golden["sequences"], report["clips"], paired["sequences"]):
        row = rows[0]["arrivals"][0]
        saved = row.pop(field)
        with pytest.raises(ValueError, match=field):
            gates.evaluate(case, report, None, repeat=paired)
        row[field] = saved
    report["clips"][0]["arrivals"][0][field] = not saved if isinstance(saved, bool) else saved + 1
    with pytest.raises(ValueError, match=field):
        gates.evaluate(case, report, None, repeat=paired)


def test_qwen_combining_mark_pieces_and_required_packed_reference(cases, tmp_path):
    tok = qfixture.Tokenizer(qfixture.tokenizer_spec())
    assert tok.encode("x\u0301y") == [269]
    assert tok.split.findall(" हिन्दी x\u0301y") == [" हिन्दी", " x\u0301y"]
    case = next(c for c in cases if c.pipeline == "qwen35" and c.corpus["format"] == "rawLower")
    assert "x\u0301y" in case.corpus["candidates"]
    report = protocol_capture(case, tmp_path / "qwen")
    for key in ("token_scores", "scores"):
        missing = dict(case.golden)
        missing.pop(key)
        with pytest.raises(ValueError, match="packed"):
            gates.qwen35(case.corpus, missing, report, report)
    bad = deepcopy(case.golden)
    # Cancel the sentence delta, so only the token-level gate can catch this.
    i = next(i for i, row in enumerate(bad["token_scores"]) if len(row) >= 2)
    bad["token_scores"][i][0] -= 0.051
    bad["token_scores"][i][1] += 0.051
    with pytest.raises(ValueError, match="token vs packed"):
        gates.qwen35(case.corpus, bad, report, report)
    for layout in (1, 2):
        pack = next(c for c in cases if c.pipeline == "qwen35" and c.manifest["schema"] == layout)
        scores = qfixture.packed_reference(pack.pack, pack.manifest, case.corpus, val_only=True)
        np.testing.assert_allclose(scores["scores"], case.golden["scores"], rtol=0, atol=1e-5)
        np.testing.assert_allclose(
            np.concatenate(scores["token_scores"]), np.concatenate(case.golden["token_scores"]), rtol=0, atol=1e-5
        )


def test_no_pass2_pack_and_unknown_day(cases, tmp_path):
    import shutil

    import replay_runner
    from replay_cases import corpus_files

    case = cases[0]
    pack = tmp_path / "live-only"
    shutil.copytree(case.pack, pack)
    manifest = dict(deepcopy(case.manifest), pass2_max_bins=0)
    sidecar = pack / "sink_states.npz"
    with np.load(sidecar, allow_pickle=False) as arrays:
        live_seeds = {key: arrays[key] for key in arrays if key != "prefix_sink"}
    np.savez(sidecar, **live_seeds)
    manifest["metal"]["sidecar_sha256"][sidecar.name] = sha256(sidecar)
    write_json(pack / "bundle_manifest.json", manifest)
    checked = direct_case(tmp_path / "reference", "sirloin", pack, case.path, "--allow-pack-self-reference")
    assert "pass2" not in checked.golden["trials"][0] and "revision_bins" not in checked.corpus["trials"][0]
    with np.load(checked.npz, allow_pickle=False) as arrays:
        assert all("pass2" not in name for name in arrays)
    command = replay_runner.command(checked, pack, checked.path)
    assert command[command.index("--modes") + 1] == "greedy,beam3,beam8"
    protocol_capture(checked, tmp_path / "capture")
    assert "pass2_logits" not in check_reports(checked, tmp_path / "capture", "cpu")
    checked.corpus["trials"][0]["day"] = 99
    with pytest.raises(ValueError, match="recording day"):
        corpus_files(checked.path, checked.corpus, checked.pipeline, checked.manifest)


@pytest.mark.parametrize(
    "extra",
    [
        ["--report", "other"],
        ["--bci-replay", "other"],
        ["--out=other"],
        ["--out", "other"],
        ["--replay", "other"],
        ["--check-reports", "other"],
        ["--adb-serial", "x"],
        ["--case", "--report"],
        ["--only", "studio", "--out=override"],
        ["--no-unknown"],
    ],
)
def test_tablet_wrapper_rejects_option_injection(tmp_path, extra):
    adb = executable(tmp_path / "adb", "from pathlib import Path\nPath(__file__).with_suffix('.called').touch()\n")
    command = [
        "bash",
        str(VERIFY / "run_on_tablet.sh"),
        "--val-only",
        "--replay",
        str(adb),
        "--fixtures",
        "data",
        "--out",
        str(tmp_path / "out"),
        "--serial",
        "emulator",
        *extra,
    ]
    result = subprocess.run(command, env=dict(os.environ, ADB=str(adb)), capture_output=True, check=False)
    assert result.returncode == 2 and b"Usage" in result.stderr and not adb.with_suffix(".called").exists()


def test_export_staging_verifies_before_publication(tmp_path, monkeypatch):
    destination = tmp_path / "final"
    model, tokens = fett.make_synthetic()

    def reject(model, directory, **kwargs):
        assert directory != destination and not destination.exists()
        assert (directory / fett.MANIFEST).is_file() and (directory / fett.WEIGHTS).is_file()
        raise ValueError("deliberate parity failure")

    monkeypatch.setattr(fett, "verify_roundtrip", reject)
    with pytest.raises(ValueError, match="deliberate parity failure"):
        fett.export_pack(model, tokens, provenance(model), destination, val_only=True, verify=True)
    assert not list(tmp_path.iterdir())


def test_daily_schema_rejects_silent_finetune_fallbacks_and_mislabeled_states():
    model, _ = fett.make_synthetic(channels=256, condition="ortho4x128")
    daily = {
        "split": "val",
        "day_id": 8,
        "condition": model.condition,
        "checkpoint_sha256": INDEX,
        "val_index_sha256": INDEX,
        "pre_adapter": model.pre_adapter.state_dict(),
        "latent_adapter": model.latent_adapter.state_dict(),
    }
    for key in daily:
        with pytest.raises(ValueError):
            fett._restore_daily(model, {k: v for k, v in daily.items() if k != key})
    for altered in (
        {"unknown": True},
        {"condition": "invalid"},
        {"day": 8},
        {"pre_adapter": {}},
        {"pre_adapter": dict(daily["pre_adapter"], unused=torch.tensor(1))},
        {"pre_adapter": dict(daily["pre_adapter"], inverse=torch.zeros(256, dtype=torch.long))},
    ):
        with pytest.raises(ValueError):
            fett._restore_daily(model, dict(daily, **altered))
    for name in (*fw.FINETUNES, "lora_only"):
        with pytest.raises(ValueError, match="full model_state_dict"):
            fett._restore_daily(model, dict(daily, condition=name))
        model.configure(name, "off")
        full = dict(daily, condition=name, model_state_dict=deepcopy(model.state_dict()))
        del full["pre_adapter"], full["latent_adapter"]
        assert fett._restore_daily(model, full) == 8
        full["model_state_dict"].pop(next(iter(full["model_state_dict"])))
        with pytest.raises(ValueError, match="state keys"):
            fett._restore_daily(model, full)


@pytest.mark.parametrize("channels,dataset", [(512, "brandman_2024_text"), (256, "willett_2023_text")])
def test_supervised_daily_adapters_from_recalibration_to_export(tmp_path, channels, dataset):
    """A real optimizer step on earlier blocks, followed by a strict pack round trip."""
    import eval_fettuccine_recal as recal
    import h5py

    cache = tmp_path / "cache.h5"
    fd = fett.fd
    model, tokens = fett.make_synthetic(channels=channels)
    save_local_backbone(tmp_path / "backbone", model, tokens)
    with h5py.File(cache, "w") as h:
        h.attrs["dataset"] = dataset
        for name, block in (("train", 0), ("val", 1)):
            group = h.create_group(name)
            group["day_idx"] = [0, 1, 2]
            group["day"] = [json.dumps([2025, 1, i + 1]) for i in range(3)]
            group["sentence"] = ["ab"] * 3
            group["block"] = [block] * 3
            group["offsets"] = np.arange(4) * 32
            group["spikes"] = np.random.default_rng(7 + block).normal(size=(96, channels)).astype("<f4")
        split = fd.manifest(fd.CacheSplit(h, "train"), fd.CacheSplit(h, "val"), pretrain_max_day=0)
    info = {
        "manifest": split,
        "architecture": {"adapter_widths": list(fett.SHAPES["tiny"][-1]), "lora_rank": 4},
        "in_channels": channels,
        "dataset": dataset,
        "is_architecture_stub": True,
    }
    checkpoint = tmp_path / "BEST.pt"
    torch.save(dict(info, epoch=1, model=fd.learned_state(model)), checkpoint)
    write_json(tmp_path / "run.json", info)
    with pytest.raises(ValueError, match="split=val"):
        fett.load_checkpoint(checkpoint, val_only=True)
    write_json(tmp_path / "run.json", dict(info, settings={"split": "val"}))
    output, adapters = tmp_path / "results", tmp_path / "daily"
    conditions = [*fw.INPUT_ARMS, *fw.LATENT_ARMS]
    args = [
        "--val-only",
        "--cache",
        str(cache),
        "--checkpoint",
        str(checkpoint),
        "--out",
        str(output),
        "--regimes",
        "supervised",
        "--conditions",
        *conditions,
        "--seeds",
        "42",
        "--device",
        "cpu",
        "--adapt-epochs",
        "1",
        "--max-tokens",
        "2",
        "--budgets",
        "1",
        "--n-boot",
        "5",
    ]
    assert not hasattr(recal.parser().parse_args(args), "save_android_adapters_dir")
    opts = recal.parser().parse_args(args + ["--save-android-adapters-dir", str(adapters)])
    with pytest.raises(ValueError, match="--val-only"):
        recal.run(SimpleNamespace(**{**vars(opts), "split": "test"}))
    with pytest.raises(ValueError, match="separate"):
        recal.run(SimpleNamespace(**{**vars(opts), "save_android_adapters_dir": output}))
    recal.run(opts)
    assert len(list(adapters.rglob("*.pt"))) == 2 * len(conditions)
    assert len(list(output.rglob("*.pt"))) == 2  # Preserve original affine artifacts.
    for path in sorted(adapters.rglob("*.pt")):
        daily = torch.load(path, weights_only=True)
        assert daily["day_id"] in (1, 2) and daily["condition"] in conditions and daily["split"] == "val"
        assert path == adapters / daily["condition"] / "k1" / "s42" / f"day{daily['day_id']}.pt"
        assert daily["val_index_sha256"] == split["val_index_sha256"]
        assert daily["checkpoint_sha256"] == sha256(checkpoint)
        restored, tokens, source = fett.load_checkpoint(checkpoint, val_only=True, adapter=path)
        assert restored.condition == daily["condition"] and source["adapter_day"] == daily["day_id"]
        assert source["adapter_sha256"] == sha256(path)
        for name in ("pre_adapter", "latent_adapter"):
            state = getattr(restored, name).state_dict()
            assert all(torch.equal(v, daily[name][k]) and not v.requires_grad for k, v in state.items())
        if daily["day_id"] == 1:
            manifest = fett.export_pack(
                restored, tokens, source, tmp_path / daily["condition"], val_only=True, verify=True
            )
            assert manifest["adapter_day"] == 1 and manifest["condition"] == daily["condition"]
