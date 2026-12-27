"""Unit tests for Track 3.3 (surprisal gating, cross-family LM pooling, decontamination)
and Track 4.4 (shrinkage moment-matching invariants, chronological ordering, zero-label gating).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_days39_44_unsup_adapt as adapt
import eval_surprisal_multilm as mlm


# ---------------------------------------------------------------------------
# Track 3.3 tests: formatting, surprisal gating, zero reference leakage, pooling
# ---------------------------------------------------------------------------

def test_format_sent_period_matches_wave4_rules():
    assert mlm.format_sent_period("streaming season is opening boys") == "Streaming season is opening boys."
    assert mlm.format_sent_period("i think i'm going to miss i") == "I think I'm going to miss I."
    assert mlm.format_sent_period("in the middle of it") == "In the middle of it."
    assert mlm.format_sent_period("  hello world  ") == "Hello world."
    assert mlm.format_sent_period("") == ""


def test_surprisal_gating_low_and_high_regimes():
    # Low surprisal: u = 3.0 << tau = 8.5 -> g ~ 0 -> nearly pure sentence LM
    u_low = mlm.observable_surprisal("this is a normal sentence", -15.0)
    assert math.isclose(u_low, 3.0, rel_tol=1e-9)
    g_low = mlm.surprisal_gate(u_low, tau=8.5, scale=0.5)
    assert g_low < 1e-4

    sc_low = mlm.gated_lm_contribution(
        sent_logp=-15.0, unigram_logp=-30.0, u=u_low,
        lam_sent=0.60, eta=0.50, tau=8.5, scale=0.5, lam_uni=0.40,
    )
    assert math.isclose(sc_low, 0.60 * -15.0, abs_tol=1e-2)

    # High surprisal: u = 14.0 >> tau = 8.5 -> g ~ 1 -> annealed sentence LM + unigram prior
    u_high = mlm.observable_surprisal("apple river jump blue chair", -70.0)
    assert math.isclose(u_high, 14.0, rel_tol=1e-9)
    g_high = mlm.surprisal_gate(u_high, tau=8.5, scale=0.5)
    assert g_high > 0.9999

    sc_high = mlm.gated_lm_contribution(
        sent_logp=-70.0, unigram_logp=-40.0, u=u_high,
        lam_sent=0.60, eta=0.50, tau=8.5, scale=0.5, lam_uni=0.40,
    )
    expected_high = (1.0 - 0.50) * 0.60 * -70.0 + 0.50 * 0.40 * -40.0
    assert math.isclose(sc_high, expected_high, abs_tol=1e-2)

    # Midpoint: u == tau -> g == 0.5 exactly
    assert math.isclose(mlm.surprisal_gate(8.5, tau=8.5, scale=1.0), 0.5, rel_tol=1e-12)


def test_surprisal_zero_reference_leakage():
    """Changing ledger reference text / edits MUST NOT change observable surprisal or gate."""
    ledger_a = {
        "id": 7, "day": 13, "block": 4, "words": 4, "bins": 300,
        "text": ["true reference sentence here", "apple blue chair jump", "apple blue chair dump"],
        "edits": [0, 4, 4],
    }
    ledger_b = {
        "id": 7, "day": 13, "block": 4, "words": 4, "bins": 300,
        "text": ["COMPLETELY DIFFERENT REF", "apple blue chair jump", "apple blue chair dump"],
        "edits": [0, 1, 2],
    }
    nbest = {
        "text": [1, 2],
        "beam": {"C32": [0, 1], "F8": [1, 0]},
        "forced": {"C": [-10.0, -11.0], "F": [-10.5, -10.2], "bg": [-20.0, -20.5]},
    }
    pool_a = mlm.build_trial_pool(ledger_a, nbest, ("C32", "F8"), 0.25)
    pool_b = mlm.build_trial_pool(ledger_b, nbest, ("C32", "F8"), 0.25)
    assert pool_a["ac_top1_text"] == pool_b["ac_top1_text"] == "apple blue chair jump"
    assert pool_a["ac_top1_pos"] == pool_b["ac_top1_pos"] == 0
    np.testing.assert_allclose(pool_a["acoustic"], pool_b["acoustic"])
    u_a = mlm.observable_surprisal(pool_a["ac_top1_text"], -44.0)
    u_b = mlm.observable_surprisal(pool_b["ac_top1_text"], -44.0)
    assert u_a == u_b == 11.0


def test_cross_family_simplex_and_mbr_selection():
    grid = mlm.simplex_grid(3, step=0.25)
    assert len(grid) == 15  # C(4+3-1, 3-1) = C(6,2) = 15
    for w in grid:
        assert math.isclose(sum(w), 1.0, abs_tol=1e-12)
        assert all(x >= 0.0 for x in w)

    # MBR should pick consensus candidate over outlier with slightly higher MAP
    # Candidate 0: "a b c" (outlier, score 0.0)
    # Candidate 1: "x y z" (consensus, score -0.05)
    # Candidate 2: "x y w" (close to 1, score -0.06)
    texts = ["a b c", "x y z", "x y w"]
    toks = [t.split() for t in texts]
    dmat = np.array([[mlm.word_distance(a, b) for b in toks] for a in toks], dtype=np.float64)
    scores = np.array([0.0, -0.05, -0.06], dtype=np.float64)
    assert mlm.select_map(scores) == 0
    assert mlm.select_mbr(scores, dmat, temperature=1.0) == 1


def test_exact_equal_length_batch_scoring_matches_batch_size_1():
    """Verify score_sequences_exact_batches gives bit-accurate parity vs batch_size=1."""
    torch.manual_seed(0)

    class TinyLM(torch.nn.Module):
        def __init__(self, vocab=32, dim=16):
            super().__init__()
            self.emb = torch.nn.Embedding(vocab, dim)
            self.head = torch.nn.Linear(dim, vocab)

        def forward(self, input_ids, use_cache=False):
            # Causal cumulative mean so position t depends strictly on 0..t
            e = self.emb(input_ids)
            h = e.cumsum(dim=1) / torch.arange(1, e.shape[1] + 1, device=e.device)[None, :, None]
            return type("Out", (), {"logits": self.head(h)})()

    model = TinyLM().eval()
    seqs = [
        ([1, 5, 7, 9, 2], 1),
        ([1, 8, 3, 4, 2], 1),
        ([1, 2, 6, 10, 11, 12, 2], 2),
        ([1, 2, 15, 16, 17, 18, 2], 2),
        ([1, 4, 2], 1),
    ]
    single = [mlm.score_sequences_exact_batches(model, [s], torch.device("cpu"), batch_size=1)[0] for s in seqs]
    batched = mlm.score_sequences_exact_batches(model, seqs, torch.device("cpu"), batch_size=4)
    np.testing.assert_allclose(batched, single, atol=1e-6, rtol=1e-6)


def test_4gram_decontamination_removes_all_overlaps():
    val_refs = [
        "the quick brown fox jumps over the lazy dog",
        "good morning",
    ]
    train_sents = [
        "the quick brown fox jumps over the lazy dog",  # verbatim
        "yesterday the quick brown fox ran away",        # shares 4-gram "the quick brown fox"
        "good morning",                                  # short exact
        "completely unrelated spoken sentence today",    # clean
        "another fresh sentence about neural decoding",  # clean
    ]
    kept, stats = mlm.decontaminate_train_sentences(train_sents, val_refs, ngram_order=4)
    assert kept == [
        "completely unrelated spoken sentence today",
        "another fresh sentence about neural decoding",
    ]
    assert stats["removed_exact"] == 2
    assert stats["removed_ngram"] == 1
    lm = mlm.SmoothedSpokenNgramLM(kept)
    assert math.isfinite(lm.score("another fresh sentence"))


def test_wave4_baseline_parity_when_json_present():
    wave4_path = ROOT / "results/paper1/wave4_accuracy_ablations.json"
    if not wave4_path.exists():
        pytest.skip("wave4_accuracy_ablations.json not available")
    wave4 = json.loads(wave4_path.read_text())
    rows, beams = wave4["ledger"]["trials"], wave4["nbest"]["trials"]
    pools = [mlm.build_trial_pool(r, n, ("C32", "F8"), mlm.WAVE4_W_PASS2) for r, n in zip(rows, beams, strict=True)]
    emats = mlm.precompute_edit_matrices(pools)
    map_ed = mbr_ed = orc_ed = 0
    for i, (r, n, tr) in enumerate(zip(rows, beams, pools, strict=True)):
        w8 = dict(zip(n["lm_text"], n["w8"]["period"], strict=True))
        lm = np.array([w8[j] for j in tr["text_ids"]], dtype=np.float64)
        sc = tr["acoustic"] - mlm.WAVE4_GAMMA_BG * tr["bg"] + mlm.WAVE4_LAMBDA_LM * lm + mlm.WAVE4_BETA_WORD * tr["n_words"]
        map_ed += int(tr["edits"][mlm.select_map(sc)])
        mbr_ed += int(tr["edits"][mlm.select_mbr(sc, emats[i], temperature=1.0)])
        orc_ed += int(tr["edits"].min())
    assert map_ed == 167
    assert mbr_ed == 165
    assert orc_ed == 67


# ---------------------------------------------------------------------------
# Track 4.4 tests: shrinkage moment matching invariants & zero-label ordering
# ---------------------------------------------------------------------------

def test_shrinkage_moment_matching_invariants():
    torch.manual_seed(123)
    c = 512
    ref_raw = torch.randn(400, c) * 1.3 + 0.4
    # Drifted target block: shifted mean & scaled variance
    drift_shift = torch.linspace(-0.8, 0.8, c)
    drift_scale = torch.linspace(0.6, 1.8, c)
    src_raw = torch.randn(300, c) * (1.3 * drift_scale) + (0.4 + drift_shift)

    ref_mean, ref_std = adapt.compute_frame_moments([ref_raw])
    src_mean, src_std = adapt.compute_frame_moments([src_raw])

    # 1. alpha == 0.0 must be exact identity
    out_0 = adapt.transform_with_shrinkage_moments(src_raw, src_mean, src_std, ref_mean, ref_std, alpha=0.0)
    torch.testing.assert_close(out_0, src_raw, atol=1e-6, rtol=1e-6)

    # 2. alpha == 1.0 must match target mean and std exactly
    out_1 = adapt.transform_with_shrinkage_moments(src_raw, src_mean, src_std, ref_mean, ref_std, alpha=1.0)
    m1, s1 = adapt.compute_frame_moments([out_1])
    torch.testing.assert_close(m1, ref_mean, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(s1, ref_std, atol=1e-4, rtol=1e-4)

    # 3. Monotonic distance reduction toward ref_mean as alpha increases 0 -> 0.25 -> 0.5 -> 0.75 -> 1.0
    mean_dists = []
    for a in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = adapt.transform_with_shrinkage_moments(src_raw, src_mean, src_std, ref_mean, ref_std, alpha=a)
        ym, _ = adapt.compute_frame_moments([y])
        mean_dists.append(float((ym - ref_mean).norm().item()))
    for d_prev, d_next in zip(mean_dists, mean_dists[1:]):
        assert d_next < d_prev + 1e-5

    # 4. Zero-variance dead channel must remain finite and safe
    dead_src = src_raw.clone()
    dead_src[:, 0] = 0.0
    dead_ref = ref_raw.clone()
    dead_ref[:, 0] = 0.0
    dm, ds = adapt.compute_frame_moments([dead_src])
    rm, rs = adapt.compute_frame_moments([dead_ref])
    out_dead = adapt.transform_with_shrinkage_moments(dead_src, dm, ds, rm, rs, alpha=1.0)
    assert torch.isfinite(out_dead).all()

    # 5. Direct InputRecalibration match_moments parity (when transformers is available)
    try:
        from bit_experiments.fettuccine_whisper import InputRecalibration
    except ImportError:
        InputRecalibration = None
    if InputRecalibration is not None:
        recal = InputRecalibration("closed_form_shift_scale", in_channels=c)
        adapt.apply_shrinkage_moment_match(recal, src_mean, src_std, ref_mean, ref_std, alpha=0.5)
        out_recal = recal(src_raw)
        out_fn = adapt.transform_with_shrinkage_moments(src_raw, src_mean, src_std, ref_mean, ref_std, alpha=0.5)
        torch.testing.assert_close(out_recal, out_fn, atol=1e-6, rtol=1e-6)


def test_chronological_order_and_unsupervised_pseudo_labels():
    blocks = np.array([5, 3, 5, 3])
    phys = np.array([10, 20, 2, 5])
    assert adapt.chronological_order([0, 1, 2, 3], blocks, phys) == [3, 1, 2, 0]

    # Unsupervised pseudo-label selection uses ONLY acoustic/LM scores, zero references
    decoded = [
        {
            "texts": ["hello world", "hello word"],
            "forced_C": [-5.0, -9.0],
            "forced_F": [-5.2, -9.1],
            "forced_bg": [-15.0, -15.0],
            "ctc_confidence": -0.1,
        },
        {
            "texts": ["uncertain a", "uncertain b"],
            "forced_C": [-8.0, -8.05],
            "forced_F": [-8.0, -8.02],
            "forced_bg": [-15.0, -15.0],
            "ctc_confidence": -1.5,
        },
    ]
    texts, confs = adapt.pick_unsupervised_pseudo_labels(decoded, lm_scores_by_text=None)
    assert texts == ["hello world", "uncertain a"]
    assert confs[0] > confs[1]  # Higher margin & CTC confidence ranks higher


def test_select_pseudo_source_handles_none_and_float_warm_alpha():
    base = {0: {"c32_top1_text": "base"}}
    mm05 = {0: {"c32_top1_text": "mm05"}}
    arms = {"baseline_zero_shot": base, "mm_offline_a0.5": mm05}
    assert adapt.select_pseudo_source(arms, base, "offline", None) is base
    assert adapt.select_pseudo_source(arms, base, "causal", None) is base
    assert adapt.select_pseudo_source(arms, base, "offline", 0.5) is mm05
    assert adapt.select_pseudo_source(arms, base, "causal", 0.5) is base


# ---------------------------------------------------------------------------
# Worker C tests: --phase0-work merging, seed reuse, spoken LoRA filtering & loss
# ---------------------------------------------------------------------------

def test_phase0_work_extraction_merges_val_and_matched_train_and_blocks_test(tmp_path):
    p0 = tmp_path / "_phase0_work"
    (p0 / "crosslm").mkdir(parents=True)
    (p0 / "matched").mkdir(parents=True)
    (p0 / "cohort.json").write_text(json.dumps({"val_only": True}))
    (p0 / "crosslm" / "proposals-abc.json").write_text(
        json.dumps({"val_only": True, "texts": ["alpha beta", "gamma delta"], "words": ["alpha", "beta", "gamma", "delta"]})
    )
    (p0 / "shard-0.jsonl").write_text(
        json.dumps({"split": "val", "trial": 0, "texts": ["alpha beta", "val only phrase"]}) + "\n"
    )
    (p0 / "matched" / "shard-0.jsonl").write_text(
        json.dumps({"split": "train", "trial": 16, "texts": ["matched train cal", ""]}) + "\n"
    )
    texts, words = mlm.extract_phase0_work_texts(p0)
    assert texts == ["alpha beta", "gamma delta", "matched train cal", "val only phrase"]
    assert set(words) == {"alpha", "beta", "cal", "delta", "gamma", "matched", "only", "phrase", "train", "val"}

    # Extra texts JSON merges cleanly with wave4 + phase0_work
    extra_json = tmp_path / "extra.json"
    extra_json.write_text(json.dumps({"val_only": True, "texts": ["extra unseen utterance"]}))
    fake_wave4 = {
        "ledger": {"trials": [{"text": ["ref", "wave4 cand"]}]},
        "nbest": {"trials": [{"lm_text": [1]}]},
    }
    union_texts, union_words = mlm.collect_scoring_targets(
        fake_wave4, phase0_work=p0, extra_texts_json=extra_json
    )
    assert union_texts == [
        "alpha beta",
        "extra unseen utterance",
        "gamma delta",
        "matched train cal",
        "val only phrase",
        "wave4 cand",
    ]
    assert "wave4" in union_words and "utterance" in union_words

    # Merged phase0_multilm_scores.json export reports exact coverage
    caches = {
        "olmo2_1b": {
            "model_key": "olmo2_1b",
            "model_id": "allenai/OLMo-2-0425-1B",
            "text_scores": {t: -float(i + 1) for i, t in enumerate(union_texts)},
            "word_scores": {w: -2.0 for w in union_words},
        }
    }
    out_p = mlm.export_phase0_multilm_scores(tmp_path / "out", caches, union_texts, union_words)
    exported = json.loads(out_p.read_text())
    assert exported["val_only"] is True
    assert exported["text_count"] == len(union_texts)
    assert exported["coverage"]["olmo2_1b"]["texts_missing"] == 0
    assert exported["scores"]["olmo2_1b"] == [-1.0, -2.0, -3.0, -4.0, -5.0, -6.0]

    # Must strictly refuse BIT-test rows in shards
    (p0 / "shard-1.jsonl").write_text(json.dumps({"split": "test", "trial": 0, "texts": ["forbidden"]}) + "\n")
    with pytest.raises(ValueError, match="Forbidden split"):
        mlm.extract_phase0_work_texts(p0)


def test_seed_cache_reuse_merges_without_reloading(tmp_path):
    seed_a = tmp_path / "seed_a"
    seed_b = tmp_path / "seed_b"
    seed_a.mkdir()
    seed_b.mkdir()
    (seed_a / "opt_6_7b.json").write_text(
        json.dumps(
            {
                "model_key": "opt_6_7b",
                "model_id": "facebook/opt-6.7b",
                "sent_prefix_ids": [2],
                "word_prefix_ids": [2],
                "text_scores": {"hello world": -5.5},
                "word_scores": {"hello": -2.0, "world": -3.0},
            }
        )
    )
    (seed_b / "opt_6_7b-deadbeef.json").write_text(
        json.dumps(
            {
                "model_key": "opt_6_7b",
                "model_id": "facebook/opt-6.7b",
                "sent_prefix_ids": [2],
                "word_prefix_ids": [2],
                "text_scores": {"second sentence": -6.25},
                "word_scores": {"second": -2.5, "sentence": -3.5},
            }
        )
    )
    dest = tmp_path / "merged" / "opt_6_7b.json"
    res = mlm.score_hf_model_on_wave4(
        "opt_6_7b",
        "facebook/opt-6.7b",
        ["hello world", "second sentence"],
        ["hello", "second", "sentence", "world"],
        dest,
        device_str="cpu",
        seed_cache_dirs=[seed_a, seed_b],
    )
    assert res["val_only"] is True
    assert res["reused_from_seed"] is True
    assert res["text_scores"] == {"hello world": -5.5, "second sentence": -6.25}
    assert dest.exists()


def test_spoken_qwen_lora_target_filtering_freezes_deltanet_and_embeddings():
    import train_spoken_qwen_lora as sq

    class FakeDeltaNetBlock(torch.nn.Module):
        def __init__(self, d=16):
            super().__init__()
            self.in_proj_qkv = torch.nn.Linear(d, d)
            self.in_proj_z = torch.nn.Linear(d, d)
            self.out_proj = torch.nn.Linear(d, d)
            # Decoy name inside linear_attn that must STILL be rejected!
            self.q_proj = torch.nn.Linear(d, d)

    class FakeSelfAttn(torch.nn.Module):
        def __init__(self, d=16):
            super().__init__()
            self.q_proj = torch.nn.Linear(d, d)
            self.k_proj = torch.nn.Linear(d, d)
            self.v_proj = torch.nn.Linear(d, d)
            self.o_proj = torch.nn.Linear(d, d)

    class FakeMLP(torch.nn.Module):
        def __init__(self, d=16):
            super().__init__()
            self.gate_proj = torch.nn.Linear(d, d)
            self.up_proj = torch.nn.Linear(d, d)
            self.down_proj = torch.nn.Linear(d, d)

    class FakeHybridQwen(torch.nn.Module):
        def __init__(self, vocab=32, d=16):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.language_model = torch.nn.Module()
            self.model.language_model.embed_tokens = torch.nn.Embedding(vocab, d)
            layer0 = torch.nn.Module()
            layer0.linear_attn = FakeDeltaNetBlock(d)
            layer0.mlp = FakeMLP(d)
            layer3 = torch.nn.Module()
            layer3.self_attn = FakeSelfAttn(d)
            layer3.mlp = FakeMLP(d)
            self.model.language_model.layers = torch.nn.ModuleList([layer0, layer3])
            # Decoy visual & mtp blocks that must NEVER receive LoRA
            self.model.visual = torch.nn.Module()
            self.model.visual.self_attn = FakeSelfAttn(d)
            self.mtp = torch.nn.Module()
            self.mtp.self_attn = FakeSelfAttn(d)
            self.lm_head = torch.nn.Linear(d, vocab, bias=False)

    fake = FakeHybridQwen()
    targets = sq.select_full_attention_lora_targets(fake)
    assert targets == [
        "model.language_model.layers.1.self_attn.k_proj",
        "model.language_model.layers.1.self_attn.o_proj",
        "model.language_model.layers.1.self_attn.q_proj",
        "model.language_model.layers.1.self_attn.v_proj",
    ]

    peft = pytest.importorskip("peft")
    cfg = peft.LoraConfig(r=4, lora_alpha=8, lora_dropout=0.05, target_modules=targets, bias="none")
    wrapped = peft.get_peft_model(fake, cfg)
    stats = sq.assert_only_full_attention_trainable(wrapped)
    assert stats["trainable_tensors"] == 8  # 4 projections * (lora_A + lora_B)

    # Confirm DeltaNet, embeddings, visual, mtp, and lm_head all remain 100% frozen
    for name, param in wrapped.named_parameters():
        if any(bad in name for bad in ("linear_attn", "embed_tokens", "visual", "mtp", "lm_head", "mlp")):
            assert not param.requires_grad, f"{name} must stay frozen!"

    # Test save_pretrained -> unload -> PeftModel.from_pretrained -> merge_and_unload round-trip!
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        wrapped.save_pretrained(td)
        base_clean = wrapped.unload()
        reloaded = peft.PeftModel.from_pretrained(base_clean, td, is_trainable=False)
        merged = reloaded.merge_and_unload()
        sq.assert_zero_lora_modules(merged)


def test_spoken_qwen_lora_distill_loss_and_cleaning():
    import train_spoken_qwen_lora as sq

    # Cleaning strips URLs, disfluencies, DailyDialog punctuation artifacts, and keeps 4-16 word clean sentences
    cleaned = sq.clean_spoken_sentence("Speaker 1: Uh , I don ' t know what you mean ! Visit https://example.com today .")
    assert cleaned == ["i don't know what you mean"]
    assert sq.clean_spoken_sentence("too short") == []
    assert sq.clean_spoken_sentence("The birch canoe slid on the smooth planks.") == []  # Harvard canary blocked

    # Exact loss test: when student_logits == ref_logits, KL == 0 and teacher_mse matches analytical value
    torch.manual_seed(7)
    B, T, V = 2, 6, 11
    ref_logits = torch.randn(B, T, V)
    student_logits = ref_logits.clone().requires_grad_(True)
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6], [1, 2, 7, 8, 9, 0]], dtype=torch.long)
    # Seq 0 has prefix=2, candidate tokens at 2..5 (4 tokens); seq 1 has prefix=2, candidate tokens at 2..4 (3 tokens, last padded)
    loss_mask = torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0, 0.0]], dtype=torch.float32)

    # Compute exact student seq logp to set teacher_logp = seq_logp + 2.0 * n_tok => norm_diff = -2.0 => mse = 4.0
    lp = torch.log_softmax(ref_logits[:, :-1, :], dim=-1).gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    seq_lp = (lp * loss_mask).sum(dim=-1)
    seq_len = loss_mask.sum(dim=-1)
    teacher_lp = seq_lp + 2.0 * seq_len

    total, m = sq.compute_spoken_distill_loss(
        student_logits, ref_logits, input_ids, loss_mask, teacher_lp,
        ce_weight=0.5, kl_weight=0.5, teacher_mse_weight=0.25,
    )
    assert math.isclose(m["kl"], 0.0, abs_tol=1e-6)
    assert math.isclose(m["teacher_mse"], 4.0, rel_tol=1e-5)
    expected_ce = float(-(lp * loss_mask).sum() / loss_mask.sum())
    assert math.isclose(m["ce"], expected_ce, rel_tol=1e-5)
    assert math.isclose(m["loss"], 0.5 * expected_ce + 0.5 * 0.0 + 0.25 * 4.0, rel_tol=1e-5)
    total.backward()
    assert student_logits.grad is not None and torch.isfinite(student_logits.grad).all()
