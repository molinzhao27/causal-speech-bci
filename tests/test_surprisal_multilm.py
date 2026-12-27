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
