"""Small CPU checks for Qwen packing, trie recurrence and held-out scoring."""
from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "mobile/iphone_causal_bci/Verification")]
from export_qwen35_metal import LAYERS, MODELS, Writer, pack_matrix, quantize, validate_config
from qwen35_metrics import cross_validate, grid, group, picks, probability_hash, risks, validate_scores
from qwen35_parity import unpack
from qwen35_reference import pinned, sentence, tokenize, validation


@pytest.mark.parametrize("bits,tile", [(4, 160), (6, 224), (8, 272), (16, 512)])
def test_pack_inverse_multiple_row_and_channel_panels(bits, tile):
    w = torch.randn(24, 96, generator=torch.Generator().manual_seed(193)) * .037
    w[0, :32] = 0
    w[4, 32:64] = -.125
    w[12, :32] = torch.linspace(-.25, .25, 32)
    encoded = pack_matrix(w, bits)
    assert encoded.shape == (9, tile)
    q, p = quantize(w, bits, 2)
    if bits == 16:
        expected = q
    elif bits == 8:
        expected = q.view(np.int8).astype("f") * p
    else:
        expected = q.astype("f") * p[:, :1] + p[:, 1:]
    actual = unpack(encoded, bits, *w.shape)
    np.testing.assert_array_equal(actual, expected.astype(np.float16).reshape(w.shape))
    rel = np.linalg.norm(actual - w.numpy()) / np.linalg.norm(w.numpy())
    assert rel < {4: .087, 6: .022, 8: .007, 16: .0003}[bits]


def test_calibration_free_affine_refinement_reduces_mse():
    x = torch.randn(32, 128, generator=torch.Generator().manual_seed(7))
    errors = [np.linalg.norm(unpack(pack_matrix(x, 4, depth), 4, *x.shape) - x.numpy()) for depth in (0, 2)]
    assert errors[1] < errors[0]


@pytest.mark.parametrize("w,bits", [(torch.ones(7, 32), 4), (torch.ones(8, 20), 4),
                                    (torch.ones(8, 32), 5), (torch.full((8, 32), float("nan")), 8)])
def test_bad_panel(w, bits):
    with pytest.raises(ValueError):
        pack_matrix(w, bits)


def test_export_offsets_covered_by_hash():
    f = io.BytesIO()
    writer = Writer(f)
    writer.tensor("weights", torch.ones(8, 32), 4)
    writer.tensor("scalar", torch.tensor([1., 2., 3., 4.]))
    writer.align(16384)
    assert writer.tensors["weights"]["bytes"] == 160
    assert writer.tensors["scalar"]["offset"] == 256
    assert f.tell() == 16384 and hashlib.sha256(f.getvalue()).digest() == writer.sha.digest()
    np.testing.assert_array_equal(np.frombuffer(f.getvalue(), "<f4", offset=256, count=4), [1, 2, 3, 4])


@pytest.mark.parametrize("model", MODELS)
def test_validate_config(model):
    d, ff = MODELS[model]
    cfg = dict(model_type="qwen3_5_text", hidden_size=d, intermediate_size=ff, num_hidden_layers=24,
               layer_types=LAYERS, head_dim=256, num_attention_heads=8, num_key_value_heads=2,
               linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
               linear_num_key_heads=16, linear_num_value_heads=16, vocab_size=248320,
               eos_token_id=248044, attention_bias=False, attn_output_gate=True, hidden_act="silu",
               rms_norm_eps=1e-6, tie_word_embeddings=True,
               rope_parameters=dict(rope_type="default", rope_theta=10000000, partial_rotary_factor=.25))
    validate_config(model, cfg)
    for key, value in [("num_hidden_layers", 23), ("tie_word_embeddings", False), ("num_key_value_heads", 8),
                       ("layer_types", LAYERS[::-1]), ("rope_parameters", dict(cfg["rope_parameters"], rope_theta=10000))]:
        with pytest.raises(ValueError):
            validate_config(model, {**cfg, key: value})


@pytest.mark.parametrize("depth", [1, 8, 32, 128])
def test_factored_delta_matches_dense_recurrence_with_forks(depth):
    # Regression for decay before BOTH the read and the rank-one correction.
    rng = np.random.default_rng(84)
    parents = list(range(-1, depth - 1)) + [depth // 2, depth, 0, depth + 2, depth - 1]
    q, k, v = rng.normal(size=(3, len(parents), 128))
    scale = lambda a: a / np.sqrt((a * a).sum(axis=-1, keepdims=True) + 1e-6)
    q = scale(q) / np.sqrt(128.)
    k = scale(k)
    beta, decay = rng.uniform(.1, 1., (2, len(parents)))
    dense = {-1: np.zeros((128, 128))}
    for t, p in enumerate(parents):
        s = dense[p] * decay[t]
        dense[t] = s + beta[t] * np.outer(k[t], v[t] - k[t] @ s)
        query, y, i = q[t].copy(), np.zeros(128), t
        while i != -1:
            c = beta[i] * (query @ k[i])
            y += c * v[i]
            query = decay[i] * (query - c * k[i])
            i = parents[i]
        np.testing.assert_allclose(y, q[t] @ dense[t], atol=2e-16)


def test_sentence_prompt_and_independent_bpe_seams():
    assert sentence("i'm in illinois and i'll try it") == "I'm in illinois and I'll try it"
    assert sentence("he said i won't") == "He said I won't"
    assert sentence("") == ""

    class Tok:
        bos_token_id = None
        eos_token_id = 77

        def encode(self, text, *, add_special_tokens):
            assert add_special_tokens is False
            return {'The person said: "': [11, 12], '."': [13], "I'll go": [20, 21]}[text]

    assert tokenize(Tok(), "spokenPrompt", "i'll go") == ([77, 11, 12, 20, 21, 13], 3)


def test_acoustic_duplicates_keep_strongest_background():
    beam = [dict(text="yes", tokens=[1], raw_logp=-3), dict(text="no", tokens=[2], raw_logp=-4),
            dict(text="yes", tokens=[3], raw_logp=-2)]
    texts, ac, bg = group(beam, {json.dumps([i]): -10 * i for i in (1, 2, 3)})
    assert texts == ["yes", "no"]
    np.testing.assert_allclose(ac, [np.logaddexp(-3, -2), -4])
    np.testing.assert_array_equal(bg, [-30, -20])


@pytest.mark.parametrize("mbr", [False, True])
def test_vectorized_grid_preserves_original_order_and_word_mbr(mbr):
    texts = ["yes", "yes please", "no", "could you repeat that"]
    dist = risks(texts)
    assert dist[0, 1] == 1 and dist[3, 0] == 4
    cfg = grid(mbr)
    assert len(cfg) == (1029 if mbr else 343)
    ac, bg, lm = np.random.default_rng(72).normal(size=(3, 4))
    expected = []
    for g, lam, beta, t in cfg:
        raw = ac - g * bg + lam * lm + beta * np.array([1, 2, 1, 4])
        p = np.exp((raw - raw.max()) / t)
        expected.append(np.argmin(dist @ (p / p.sum())) if mbr else np.argmax(raw))
    assert picks(texts, ac, bg, lm, cfg, dist if mbr else None).tolist() == expected


def test_cv_selects_on_opposite_fold_and_breaks_ties_in_order():
    cfg = grid(False)[:3]
    costs = np.array([[0, 0, 10], [3, 1, 0], [0, 0, 2], [2, 1, 0]])
    result = cross_validate(costs, np.array(list("ABAB")), cfg)
    assert result["edits"] == 17
    assert result["folds"]["tune_A_eval_B"]["beta"] == -1
    assert result["folds"]["tune_B_eval_A"]["beta"] == .5


def test_frozen_bf16_settings_preserve_fold_isolation():
    settings = grid(False)[:2]
    bf16 = np.array([[0, 1], [2, 0]])
    metal = np.array([[3, 0], [0, 4]])
    folds = np.array(["A", "B"])
    assert cross_validate(metal, folds, settings)["edits"] == 7
    frozen = cross_validate(metal, folds, settings, selection=bf16)
    assert frozen["edits"] == 0
    assert frozen["folds"]["tune_A_eval_B"]["beta"] == -1
    assert frozen["folds"]["tune_B_eval_A"]["beta"] == 0
    with pytest.raises(ValueError, match="fold"):
        cross_validate(metal, np.array(["A", "A"]), settings)
    with pytest.raises(ValueError, match="inconsistent"):
        cross_validate(metal, folds, settings, selection=bf16[:1])


def test_raw_empty_is_a_sentinel_and_other_scores_must_be_finite():
    ref = dict(model="model", format="rawLower", scores=[-50, -2], tokens=[[], [-2.]])
    trial = dict(trial=0, indices=[0, 1], scores=[-50, -2], tokens=[[], [-2.]])
    run = dict(model="model", format="rawLower", beam=8, rows=[trial])
    fixture = [{"b8": [{"text": ""}, {"text": "b"}]}]
    result = validate_scores(run, ref, {"": 0, "b": 1}, fixture, 8)
    assert result["sentence"]["n"] == 2 and result["token"]["n"] == 1
    for tokens in [[[], [float("nan")]], [[], []]]:
        trial["tokens"] = tokens
        with pytest.raises(ValueError):
            validate_scores(run, ref, {"": 0, "b": 1}, fixture, 8)


def test_probability_hash_covers_token_order_and_ignores_latency():
    trial = dict(trial=0, indices=[3], scores=[-3.], tokens=[[-1., -2.]], ms=5)
    digest = probability_hash([trial])
    assert probability_hash([{**trial, "ms": 18}]) == digest
    assert probability_hash([{**trial, "tokens": [[-2., -1.]]}]) != digest
    assert probability_hash([{**trial, "indices": [7]}]) != digest
    assert probability_hash([{**trial, "scores": [-3.00000000001]}]) != digest


def test_unverified_input_and_incomplete_or_reordered_scores_rejected(tmp_path):
    path = tmp_path / "soup3_nbest_b16_val.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="pinned"):
        validation(tmp_path)
    assert pinned(path, hashlib.sha256(path.read_bytes()).hexdigest()) == {}
    ref = dict(model="model", format="raw", scores=[-1, -2], tokens=[[-1], [-2]])
    report = dict(model="model", format="raw", beam=8, rows=[])
    fixture = [{"b8": [{"text": "a"}, {"text": "b"}]}]
    for indices, scores in [([1, 0], [-2, -1]), ([0], [-1]), ([0, 1], [-2, -2])]:
        report["rows"] = [dict(trial=0, indices=indices, scores=scores, tokens=ref["tokens"])]
        with pytest.raises(ValueError):
            validate_scores(report, ref, {"a": 0, "b": 1}, fixture, 8)
