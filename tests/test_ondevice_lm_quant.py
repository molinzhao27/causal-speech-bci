"""Unit tests for Track 3 on-device LM LoRA folding, SHA-256 invariance, and fake-quantization."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import eval_ondevice_lm_quant as qmod


def _make_synthetic_qwen35_snapshot(src_dir: Path, adapter_dir: Path, *, corrupt_target: str | None = None) -> None:
    src_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    g = torch.Generator().manual_seed(42)
    d = 64
    r = 8
    alpha = 16

    base_tensors: dict[str, torch.Tensor] = {
        "model.language_model.embed_tokens.weight": torch.randn(128, d, generator=g, dtype=torch.bfloat16),
        "model.language_model.norm.weight": torch.randn(d, generator=g, dtype=torch.bfloat16),
        # Layer 0: DeltaNet (linear_attn) — MUST stay bit-for-bit identical
        "model.language_model.layers.0.input_layernorm.weight": torch.randn(d, generator=g, dtype=torch.bfloat16),
        "model.language_model.layers.0.post_attention_layernorm.weight": torch.randn(d, generator=g, dtype=torch.bfloat16),
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": torch.randn(d, d, generator=g, dtype=torch.bfloat16),
        "model.language_model.layers.0.linear_attn.in_proj_z.weight": torch.randn(d, d, generator=g, dtype=torch.bfloat16),
        "model.language_model.layers.0.linear_attn.out_proj.weight": torch.randn(d, d, generator=g, dtype=torch.bfloat16),
        "model.language_model.layers.0.linear_attn.A_log": torch.randn(8, generator=g, dtype=torch.float32),
        "model.language_model.layers.0.mlp.gate_proj.weight": torch.randn(d, d, generator=g, dtype=torch.bfloat16),
        # Layer 3: Full attention — LoRA targets ONLY self_attn.{q,k,v,o}_proj
        "model.language_model.layers.3.input_layernorm.weight": torch.randn(d, generator=g, dtype=torch.bfloat16),
        "model.language_model.layers.3.self_attn.q_proj.weight": torch.randn(d, d, generator=g, dtype=torch.bfloat16),
        "model.language_model.layers.3.self_attn.k_proj.weight": torch.randn(32, d, generator=g, dtype=torch.bfloat16),
        "model.language_model.layers.3.self_attn.v_proj.weight": torch.randn(32, d, generator=g, dtype=torch.bfloat16),
        "model.language_model.layers.3.self_attn.o_proj.weight": torch.randn(d, d, generator=g, dtype=torch.bfloat16),
        "model.language_model.layers.3.self_attn.q_norm.weight": torch.randn(16, generator=g, dtype=torch.bfloat16),
        "model.language_model.layers.3.mlp.down_proj.weight": torch.randn(d, d, generator=g, dtype=torch.bfloat16),
    }
    shard_name = "model.safetensors-00001-of-00001.safetensors"
    save_file(base_tensors, str(src_dir / shard_name), metadata={"format": "pt"})

    (src_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: shard_name for k in base_tensors}}, indent=2),
        encoding="utf-8",
    )
    (src_dir / "config.json").write_text(
        json.dumps({"tie_word_embeddings": True, "text_config": {"hidden_size": d, "model_type": "qwen3_5_text"}}),
        encoding="utf-8",
    )
    (src_dir / "tokenizer.json").write_text(json.dumps({"dummy": True}), encoding="utf-8")

    adapter_tensors: dict[str, torch.Tensor] = {}
    for proj, out_dim in (("q_proj", d), ("k_proj", 32), ("v_proj", 32), ("o_proj", d)):
        prefix = f"base_model.model.model.language_model.layers.3.self_attn.{proj}"
        adapter_tensors[f"{prefix}.lora_A.weight"] = torch.randn(r, d, generator=g, dtype=torch.float32) * 0.05
        adapter_tensors[f"{prefix}.lora_B.weight"] = torch.randn(out_dim, r, generator=g, dtype=torch.float32) * 0.05

    if corrupt_target is not None:
        prefix = f"base_model.model.{corrupt_target}"
        adapter_tensors[f"{prefix}.lora_A.weight"] = torch.randn(r, d, generator=g, dtype=torch.float32) * 0.05
        adapter_tensors[f"{prefix}.lora_B.weight"] = torch.randn(d, r, generator=g, dtype=torch.float32) * 0.05

    save_file(adapter_tensors, str(adapter_dir / "adapter_model.safetensors"))
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({
            "peft_type": "LORA",
            "r": r,
            "lora_alpha": alpha,
            "use_dora": False,
            "use_rslora": False,
            "fan_in_fan_out": False,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        }),
        encoding="utf-8",
    )


def test_fold_qwen35_lora_exact_math_and_deltanet_sha256_invariance(tmp_path: Path) -> None:
    src = tmp_path / "src_snap"
    adapter = tmp_path / "adapter"
    dst = tmp_path / "dst_snap"
    _make_synthetic_qwen35_snapshot(src, adapter)

    report = qmod.fold_qwen35_lora_safetensors(src, adapter, dst, expected_lora_modules=4)
    assert report["scale"] == pytest.approx(2.0)
    assert report["folded_modules"] == 4
    assert report["deltanet_tensors_verified"] == 4
    assert report["embed_tensors_verified"] == 1
    assert report["mlp_tensors_verified"] == 2
    assert report["norm_tensors_verified"] == 5

    # Verify outer config.json text_config preserved verbatim
    assert json.loads((dst / "config.json").read_text()) == json.loads((src / "config.json").read_text())

    # Independently verify exact W <- (W.float() + 2.0 * (B @ A)).to(orig_dtype) and exact SHA-256 on untouched tensors
    shard = "model.safetensors-00001-of-00001.safetensors"
    with (
        safe_open(src / shard, framework="pt", device="cpu") as f_src,
        safe_open(dst / shard, framework="pt", device="cpu") as f_dst,
        safe_open(adapter / "adapter_model.safetensors", framework="pt", device="cpu") as f_ad,
    ):
        for key in f_src.keys():
            w_src = f_src.get_tensor(key)
            w_dst = f_dst.get_tensor(key)
            if ".self_attn." in key and key.endswith("_proj.weight"):
                base = "base_model.model." + key[: -len(".weight")]
                a = f_ad.get_tensor(base + ".lora_A.weight")
                b = f_ad.get_tensor(base + ".lora_B.weight")
                expected = (w_src.float() + 2.0 * (b.float() @ a.float())).to(w_src.dtype)
                assert torch.equal(w_dst, expected)
                assert not torch.equal(w_dst, w_src)
            else:
                assert qmod.tensor_raw_sha256(w_dst) == qmod.tensor_raw_sha256(w_src)


def test_fold_qwen35_lora_rejects_deltanet_target(tmp_path: Path) -> None:
    src = tmp_path / "src_snap"
    adapter = tmp_path / "adapter"
    dst = tmp_path / "dst_snap"
    _make_synthetic_qwen35_snapshot(
        src,
        adapter,
        corrupt_target="model.language_model.layers.0.linear_attn.out_proj",
    )
    with pytest.raises(ValueError, match="Refusing to fold non-self_attn tensor"):
        qmod.fold_qwen35_lora_safetensors(src, adapter, dst)


def test_stage_folded_hf_cache_layout(tmp_path: Path) -> None:
    snap = tmp_path / "folded_snap"
    snap.mkdir()
    (snap / "config.json").write_text("{}", encoding="utf-8")
    cache_root = tmp_path / "hf_cache"
    staged = qmod.stage_folded_hf_cache(snap, cache_root, model_id="Qwen/Qwen3.5-2B-Base", revision="folded")
    assert staged.is_symlink()
    assert (staged / "config.json").is_file()
    ref_file = cache_root / "models--Qwen--Qwen3.5-2B-Base" / "refs" / "main"
    assert ref_file.read_text(encoding="utf-8") == "folded"
    from huggingface_hub import snapshot_download

    resolved = Path(snapshot_download("Qwen/Qwen3.5-2B-Base", local_files_only=True, cache_dir=str(cache_root)))
    assert (resolved / "config.json").is_file()


def test_fake_quantize_group32_and_per_row_accuracy() -> None:
    g = torch.Generator().manual_seed(123)
    w = torch.randn(32, 128, generator=g, dtype=torch.bfloat16) * 0.1

    w_q8 = qmod.fake_quantize_group32_qwen_format(w, bits=8, refine=2)
    w_q4 = qmod.fake_quantize_group32_qwen_format(w, bits=4, refine=2)
    w_row8 = qmod.fake_quantize_per_row_w8(w)
    w_sym4 = qmod.fake_quantize_symmetric_group32_w4(w)

    for q in (w_q8, w_q4, w_row8, w_sym4):
        assert q.shape == w.shape
        assert q.dtype == w.dtype
        assert torch.isfinite(q).all()

    err_q8 = (w_q8.float() - w.float()).abs().mean().item()
    err_q4 = (w_q4.float() - w.float()).abs().mean().item()
    assert err_q8 < 0.002
    assert err_q4 < 0.015
    assert err_q8 < err_q4


def test_run_bci_replay_qwen_skip_existing_reuses_valid_json(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps({"candidates": ["hello world", "good morning"]}), encoding="utf-8")
    out_json = tmp_path / "report.json"
    out_json.write_text(
        json.dumps({"scores": [-5.0, -4.0], "vm_hwm_bytes": 1024 * 1024 * 100}),
        encoding="utf-8",
    )
    res = qmod.run_bci_replay_qwen(
        tmp_path / "missing_bin",
        tmp_path / "missing_pack",
        corpus,
        out_json,
        skip_existing=True,
    )
    assert res["reused_existing"] is True
    assert res["report"]["scores"] == [-5.0, -4.0]
    assert res["peak_rss_mib"] == pytest.approx(100.0)


def test_run_bci_replay_qwen_sharded_validates_multiple_of_16(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    texts = [f"sent {i}" for i in range(20)]
    corpus = tmp_path / "full.json"
    qmod.write_qwen_corpus(corpus, texts)
    with pytest.raises(ValueError, match="multiple of 16"):
        qmod.run_bci_replay_qwen_sharded(
            tmp_path / "missing_bin",
            tmp_path / "missing_pack",
            texts,
            corpus,
            tmp_path / "out.json",
            shard_size=10,
        )

    calls: list[int] = []

    def fake_run(bci_bin, pack_dir, sub_corpus, sub_out, **kwargs):
        cands = json.loads(Path(sub_corpus).read_text(encoding="utf-8"))["candidates"]
        calls.append(len(cands))
        scores = [-float(i) for i in range(len(cands))]
        rep = {"backend": "vulkan", "schema": 2, "weight_bytes": 100, "scores": scores, "flat_scores": scores}
        Path(sub_out).write_text(json.dumps(rep), encoding="utf-8")
        return {
            "report": rep,
            "wall_sec": 1.5,
            "peak_rss_bytes": 1024 * 1024 * 50,
            "peak_rss_mib": 50.0,
            "peak_footprint_bytes": 1024 * 1024 * 60,
            "peak_footprint_mib": 60.0,
        }

    monkeypatch.setattr(qmod, "run_bci_replay_qwen", fake_run)
    out_json = tmp_path / "merged.json"
    merged = qmod.run_bci_replay_qwen_sharded(
        tmp_path / "bin",
        tmp_path / "pack",
        texts,
        corpus,
        out_json,
        shard_size=16,
    )
    assert calls == [16, 4]
    assert len(merged["report"]["scores"]) == 20
    assert merged["wall_sec"] == pytest.approx(3.0)
    assert merged["peak_rss_mib"] == pytest.approx(50.0)
    assert out_json.is_file() and out_json.with_suffix(".meta.json").is_file()


def test_logprob_drift_stats_and_stratified_indices() -> None:
    ref = {"a": -10.0, "b": -20.0, "c": -30.0, "d": -40.0}
    cand = {"a": -10.5, "b": -19.5, "c": -31.0, "d": -39.0}
    stats = qmod.logprob_drift_stats(ref, cand, ["a", "b", "c", "d"])
    assert stats["n_texts"] == 4
    assert stats["max_abs_diff"] == pytest.approx(1.0)
    assert stats["median_abs_diff"] == pytest.approx(0.75)
    assert stats["pearson_r"] > 0.99

    pools = [{"day": i // 5, "id": i} for i in range(50)]
    idxs = qmod.select_stratified_trial_indices(pools, 10)
    assert len(idxs) == 10
    assert idxs[0] == 0 and idxs[-1] == 49
    assert qmod.select_stratified_trial_indices(pools, 100) == list(range(50))


def test_extract_timing_summary_warm_vs_all() -> None:
    rep = {
        "backend": "vulkan",
        "weight_bytes": 123456,
        "vm_hwm_bytes": 234567,
        "vm_rss_bytes": 200000,
        "mode_timings": {
            "trie": {"chunk_ms": [500.0, 100.0, 110.0, 120.0], "latency_ms": {"p50": 115.0}},
        },
        "incremental_batches": [
            {"lm_ms": 400.0, "cache_hit_tokens": 0},
            {"lm_ms": 100.0, "cache_hit_tokens": 4},
            {"lm_ms": 110.0, "cache_hit_tokens": 5},
        ],
        "incremental_sentence_max_abs": 0.0,
        "incremental_token_max_abs": 0.0,
    }
    summary = qmod.extract_timing_summary(rep)
    assert summary["modes"]["trie"]["all"]["count"] == 4
    assert summary["modes"]["trie"]["warm"]["count"] == 3
    assert summary["modes"]["trie"]["warm"]["p50_ms"] == pytest.approx(110.0)
    assert summary["incremental_lm_ms_warm"]["p50_ms"] == pytest.approx(105.0)
    assert summary["mean_cache_hit_tokens"] == pytest.approx(3.0)


def test_project_olmo2_pack_bytes_detects_untied_and_qk_norm() -> None:
    import types
    import torch.nn as nn

    class FakeAttn(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)
            self.q_norm = nn.RMSNorm(d)
            self.k_norm = nn.RMSNorm(d)

    class FakeLayer(nn.Module):
        def __init__(self, d: int, ff: int):
            super().__init__()
            self.self_attn = FakeAttn(d)
            self.post_attention_layernorm = nn.RMSNorm(d)
            self.post_feedforward_layernorm = nn.RMSNorm(d)
            self.gate_proj = nn.Linear(d, ff, bias=False)
            self.up_proj = nn.Linear(d, ff, bias=False)
            self.down_proj = nn.Linear(ff, d, bias=False)

    class FakeOlmo2(nn.Module):
        def __init__(self, v: int = 128, d: int = 64, ff: int = 128):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(v, d)
            self.model.layers = nn.ModuleList([FakeLayer(d, ff)])
            self.model.norm = nn.RMSNorm(d)
            self.lm_head = nn.Linear(d, v, bias=False)

        def get_input_embeddings(self):
            return self.model.embed_tokens

        def get_output_embeddings(self):
            return self.lm_head

    cfg = types.SimpleNamespace(
        model_type="olmo2",
        architectures=["Olmo2ForCausalLM"],
        num_hidden_layers=1,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=128,
        rms_norm_eps=1e-6,
        rope_theta=500000.0,
        tie_word_embeddings=False,
        attention_bias=False,
        mlp_bias=False,
    )
    model = FakeOlmo2()
    audit = qmod.project_olmo2_pack_bytes(model, cfg)
    assert audit["embed_and_lm_head_share_storage"] is False
    assert audit["arch_verification"]["full_projection_qk_norm"] is True
    assert audit["arch_verification"]["q_norm_weight_shape"] == [64]
    assert audit["arch_verification"]["has_pre_input_layernorm"] is False
    assert audit["arch_verification"]["post_norm_rmsnorm"] is True
    pb = audit["projected_pack_bytes"]
    assert pb["schema2_g32_w4e8_actual"] <= pb["schema2_g32_w8_actual"]
    assert pb["schema2_g32_w4e8_if_tied"] <= pb["schema2_g32_w4e8_actual"]

    base_state = {k: v.detach().cpu().clone() for k, v in model.named_parameters()}
    for mode in ("schema2_w8", "schema2_w4e8", "per_row_w8", "sym_g32_w4_per_row_e8"):
        counts = qmod.apply_fake_quant_olmo2(base_state, model, mode=mode)
        assert counts["embed_quantized"] == 2
        assert counts["linear_quantized"] == 7
        assert counts["fp_kept"] == 5
        for p in model.parameters():
            assert torch.isfinite(p).all()
