"""CPU unit tests for standalone 41-phoneme CTC architectures, BLANK=0/SIL=40 encoding,
exact blank-sum subtraction, prefix & lexicon beam decoding, and reference-free span repair.
"""
from __future__ import annotations

import json
import math

import h5py
import numpy as np
import pytest
import torch

from bit_experiments.phoneme_ctc_decoder import (
    BLANK_ID,
    N_VOCAB,
    PHONEME_TO_ID,
    PHONEME_VOCAB,
    SIL_ID,
    CausalTable11Augment,
    PhonemeEncoder,
    PronunciationTrie,
    StandalonePhonemeCTC,
    adapt_days39_44_trials,
    align_hypothesis_word_frames,
    all_blank_log_sum,
    build_ctc_encoder,
    compute_ctc_loss,
    compute_frame_moments,
    compute_shrinkage_affine,
    detect_uncertain_spans,
    ensemble_frame_log_probs,
    ensemble_sequence_phoneme_decode,
    greedy_decode_phonemes,
    load_phoneme_ctc_checkpoint,
    phoneme_lexicon_beam_search,
    phoneme_prefix_beam_search,
    propose_span_repairs,
    save_phoneme_ctc_checkpoint,
    score_candidates_ctc,
    weighted_phoneme_distance,
)

TOY_LEXICON = {
    "hello": [["HH", "AH", "L", "OW"]],
    "world": [["W", "ER", "L", "D"]],
    "cat": [["K", "AE", "T"]],
    "bat": [["B", "AE", "T"]],
    "pasquale": [["P", "AE", "S", "K", "W", "AA", "L"]],
    "biswell": [["B", "IH", "Z", "W", "EH", "L"]],
    "zoology": [["Z", "UW", "AA", "L", "AH", "JH", "IY"]],
    "urology": [["Y", "UH", "R", "AA", "L", "AH", "JH", "IY"]],
    "craigslist": [["K", "R", "EY", "G", "Z", "L", "IH", "S", "T"]],
    "bracelets": [["B", "R", "EY", "S", "L", "AH", "T", "S"]],
    "ash": [["AE", "SH"]],
    "trays": [["T", "R", "EY", "Z"]],
    "ashtrays": [["AE", "SH", "T", "R", "EY", "Z"]],
    "see": [["S", "IY"]],
    "book": [["B", "UH", "K"]],
    "ball": [["B", "AO", "L"]],
}


def _toy_encoder() -> PhonemeEncoder:
    return PhonemeEncoder(word_to_phones={w: prons[0] for w, prons in TOY_LEXICON.items()})


def _toy_trie() -> PronunciationTrie:
    return PronunciationTrie.from_word_prons(TOY_LEXICON)


def _make_peaked_log_probs(frame_tokens: list[int], peak: float = 10.0) -> np.ndarray:
    """Create sharp synthetic (T, 41) log-posteriors peaking at `frame_tokens[t]`."""
    t_len = len(frame_tokens)
    logits = np.zeros((t_len, N_VOCAB), dtype=np.float64)
    for t, tok in enumerate(frame_tokens):
        logits[t, tok] = peak
    m = logits.max(axis=-1, keepdims=True)
    lp = logits - (m + np.log(np.exp(logits - m).sum(axis=-1, keepdims=True)))
    return lp.astype(np.float32)


def test_vocab_and_blank_sil_encoding_contract():
    assert BLANK_ID == 0
    assert SIL_ID == 40
    assert N_VOCAB == 41
    assert PHONEME_VOCAB[0] == "BLANK"
    assert PHONEME_VOCAB[40] == "SIL"

    enc = _toy_encoder()
    words, seq, spans = enc.encode_words_with_spans("Hello, World!")
    assert words == ["hello", "world"]
    expected = [
        PHONEME_TO_ID["HH"], PHONEME_TO_ID["AH"], PHONEME_TO_ID["L"], PHONEME_TO_ID["OW"],
        SIL_ID,
        PHONEME_TO_ID["W"], PHONEME_TO_ID["ER"], PHONEME_TO_ID["L"], PHONEME_TO_ID["D"],
        SIL_ID,
    ]
    assert seq == expected
    # Every word followed by inter-word or utterance-final SIL=40
    assert seq[spans[0][1]] == SIL_ID
    assert seq[spans[1][1]] == SIL_ID
    assert seq[-1] == SIL_ID
    assert BLANK_ID not in seq
    assert enc.encode_text("") == []
    assert enc.split_by_sil(seq) == [
        (PHONEME_TO_ID["HH"], PHONEME_TO_ID["AH"], PHONEME_TO_ID["L"], PHONEME_TO_ID["OW"]),
        (PHONEME_TO_ID["W"], PHONEME_TO_ID["ER"], PHONEME_TO_ID["L"], PHONEME_TO_ID["D"]),
    ]


def test_blank_sum_subtraction_exactness_and_invariance():
    enc = _toy_encoder()
    # Build sharp posteriors for "cat" -> K AE T SIL
    k, ae, t_ph = PHONEME_TO_ID["K"], PHONEME_TO_ID["AE"], PHONEME_TO_ID["T"]
    tokens = [BLANK_ID, k, BLANK_ID, ae, ae, BLANK_ID, t_ph, BLANK_ID, SIL_ID, BLANK_ID]
    lp = _make_peaked_log_probs(tokens, peak=8.0)

    expected_b = float(lp[:, BLANK_ID].astype(np.float64).sum())
    assert math.isclose(all_blank_log_sum(lp), expected_b, rel_tol=1e-6)

    scores = score_candidates_ctc(lp, ["cat", "bat", ""], enc)
    sc_cat, sc_bat, sc_empty = scores

    # Exact blank subtraction identity: raw_sub == log_lik - B, norm_sub == raw_sub / n_units
    assert math.isclose(sc_cat["blank_sum"], expected_b, rel_tol=1e-6)
    assert math.isclose(sc_cat["raw_sub"], sc_cat["log_lik"] - expected_b, rel_tol=1e-5)
    assert math.isclose(sc_cat["norm_sub"], sc_cat["raw_sub"] / 4.0, rel_tol=1e-5)
    assert sc_cat["n_units"] == 4 and sc_cat["n_phonemes"] == 3
    # True sequence explains frames dramatically better than all-blank (raw_sub > 0) and beats "bat"
    assert sc_cat["raw_sub"] > 15.0
    assert sc_cat["raw_sub"] > sc_bat["raw_sub"] + 4.0
    # Empty sequence equals all-blank path exactly -> raw_sub == 0
    assert math.isclose(sc_empty["log_lik"], expected_b, rel_tol=1e-6)
    assert sc_empty["raw_sub"] == 0.0

    # Padding trailing high-blank frames leaves blank-subtracted score invariant (up to tiny blank prob eps)
    lp_padded = np.concatenate([lp, _make_peaked_log_probs([BLANK_ID] * 40, peak=12.0)], axis=0)
    sc_cat_pad = score_candidates_ctc(lp_padded, ["cat"], enc)[0]
    # Raw log_lik shifts by 40 frames of blank mass, whereas blank-subtracted raw_sub is invariant!
    assert abs(sc_cat_pad["raw_sub"] - sc_cat["raw_sub"]) < 0.05


def test_prefix_beam_search_and_repeated_phoneme_handling():
    # Sequence with repeated phoneme separated by BLANK: K BLANK K SIL vs adjacent K K SIL
    k, ae = PHONEME_TO_ID["K"], PHONEME_TO_ID["AE"]
    # Emit K, BLANK, K, AE, SIL (with high-blank folding frames)
    frames = [BLANK_ID, BLANK_ID, k, BLANK_ID, BLANK_ID, k, BLANK_ID, ae, SIL_ID, BLANK_ID]
    lp = _make_peaked_log_probs(frames, peak=9.0)
    hyps = phoneme_prefix_beam_search(lp, beam_width=16)
    assert hyps
    assert hyps[0].phoneme_ids == (k, k, ae, SIL_ID)
    assert hyps[0].words_by_sil == [(k, k, ae)]
    assert hyps[0].raw_sub > 10.0

    # Without blank between Ks, collapses to single K
    frames_single = [BLANK_ID, k, k, BLANK_ID, ae, SIL_ID]
    lp_single = _make_peaked_log_probs(frames_single, peak=9.0)
    hyps_single = phoneme_prefix_beam_search(lp_single, beam_width=16)
    assert hyps_single[0].phoneme_ids == (k, ae, SIL_ID)


def test_lexicon_beam_search_and_fuzzy_neighbors():
    trie = _toy_trie()
    enc = _toy_encoder()

    # Decode a 2-word non-grammatical list: "pasquale zoology" directly from phoneme posteriors
    seq = enc.encode_text("pasquale zoology")
    frames = [BLANK_ID]
    for tok in seq:
        frames.extend([tok, BLANK_ID])
    lp = _make_peaked_log_probs(frames, peak=9.0)

    lex_hyps = phoneme_lexicon_beam_search(lp, trie, beam_width=24)
    assert lex_hyps
    assert lex_hyps[0].text == "pasquale zoology"
    assert lex_hyps[0].n_words == 2

    # Weighted phonetic confusion distance: voicing pair P/B closer than P/Z
    assert weighted_phoneme_distance([PHONEME_TO_ID["P"]], [PHONEME_TO_ID["B"]]) < weighted_phoneme_distance(
        [PHONEME_TO_ID["P"]], [PHONEME_TO_ID["Z"]]
    )
    # Fuzzy neighbor lookup recovers "pasquale" even with one voicing substitution B for P
    noisy_pasquale = [PHONEME_TO_ID["B"], PHONEME_TO_ID["AE"], PHONEME_TO_ID["S"], PHONEME_TO_ID["K"],
                      PHONEME_TO_ID["W"], PHONEME_TO_ID["AA"], PHONEME_TO_ID["L"]]
    nbrs = trie.find_neighbors(noisy_pasquale, top_k=5, max_dist=1.5)
    assert any(w == "pasquale" for w, _, _ in nbrs)

    # 2-word split recovery for "ash trays" when inter-word SIL was dropped
    merged = enc.encode_word("ash") + enc.encode_word("trays")
    splits = trie.find_split_neighbors(merged, top_k=5, max_dist=0.5)
    assert any(phrase == "ash trays" for phrase, _ in splits)


def test_reference_free_span_alignment_and_repair():
    enc = _toy_encoder()
    trie = _toy_trie()

    # True neural acoustics correspond to "see pasquale" (never passed to repair!)
    true_seq = enc.encode_text("see pasquale")
    frames = [BLANK_ID, BLANK_ID]
    for tok in true_seq:
        frames.extend([tok, tok, BLANK_ID])
    lp = _make_peaked_log_probs(frames, peak=8.5)

    # Whisper N-best pool only contains the wrong proper noun "biswell" (zero reference in pool!)
    candidates = [
        ("see biswell", -5.0),
        ("see ball", -6.2),
    ]

    # Step 1: Word frame alignment uses ONLY the hypothesis "see biswell", never any reference
    wf = align_hypothesis_word_frames(lp, "see biswell", enc)
    assert len(wf) == 2
    assert wf[0].word == "see" and wf[0].local_phone_edits == 0
    assert wf[1].word == "biswell" and wf[1].local_phone_edits >= 2

    # Step 2: Uncertainty detector flags "biswell" cleanly
    spans = detect_uncertain_spans(lp, candidates, enc)
    assert any(sp.words == ("biswell",) for sp in spans)

    # Step 3: Span repair proposes "see pasquale" strictly from (lp, candidates, trie) with zero reference access
    res = propose_span_repairs(lp, candidates, enc, trie, include_lexicon_beam=False)
    prop_texts = [p["text"] for p in res["proposals"]]
    assert "see pasquale" in prop_texts
    top_prop = res["proposals"][0]
    assert top_prop["text"] == "see pasquale"
    assert top_prop["is_novel"] is True
    assert top_prop["delta_raw_sub"] > 10.0


def test_gru_and_conformer_shared_stride4_and_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(0)
    trials = [torch.randn(101, 128), torch.randn(73, 128)]
    day_ids = [0, 2]
    enc = _toy_encoder()
    targets = [enc.encode_text("cat"), enc.encode_text("hello world")]

    gru = StandalonePhonemeCTC(
        arch="gru",
        in_channels=128,
        day_ids=[0, 1, 2],
        day_input_mode="shift_scale_ortho",
        backbone_kwargs={"hidden_size": 32, "num_layers": 3, "dropout": 0.1, "input_dropout": 0.1, "inter_layer": 2},
    )
    conf = StandalonePhonemeCTC(
        arch="conformer",
        in_channels=128,
        day_ids=[0, 1, 2],
        day_input_mode="shift_scale_ortho",
        backbone_kwargs={"d_model": 32, "num_layers": 4, "num_heads": 4, "ffn_mult": 2, "conv_kernel": 7, "inter_layer": 2},
    )

    # Exact shared stride=4 frame grid across both architectures!
    lp_g, len_g, inter_g = gru(trials, day_ids=day_ids)
    lp_c, len_c, inter_c = conf(trials, day_ids=day_ids)
    assert len_g.tolist() == [26, 19]
    assert len_c.tolist() == [26, 19]
    assert lp_g.shape == (2, 26, N_VOCAB)
    assert lp_c.shape == (2, 26, N_VOCAB)
    assert inter_g is not None and inter_c is not None

    # CTC loss + backward finite on both architectures
    for m, lp, ln, ilp in ((gru, lp_g, len_g, inter_g), (conf, lp_c, len_c, inter_c)):
        loss, n_tok = compute_ctc_loss(lp, ln, targets, inter_log_probs=ilp, inter_weight=0.3)
        assert n_tok == len(targets[0]) + len(targets[1])
        assert torch.isfinite(loss)
        loss.backward()

    # Frame-level ensemble matches exact shape & sums to 1 in probability space
    eval_g = gru.predict_log_probs(trials, day_ids=day_ids)
    eval_c = conf.predict_log_probs(trials, day_ids=day_ids)
    ens0 = ensemble_frame_log_probs([eval_g[0], eval_c[0]], weights=[0.5, 0.5])
    assert ens0.shape == (26, N_VOCAB)
    assert np.allclose(np.exp(ens0).sum(axis=-1), 1.0, atol=1e-5)

    # Checkpoint save/load exact parity
    ckpt_path = tmp_path / "conf.pt"
    save_phoneme_ctc_checkpoint(ckpt_path, conf, meta={"epoch": 1})
    reloaded, meta = load_phoneme_ctc_checkpoint(ckpt_path)
    assert meta["epoch"] == 1
    eval_c2 = reloaded.predict_log_probs(trials, day_ids=day_ids)
    assert np.allclose(eval_c[0], eval_c2[0], atol=1e-5)
    assert greedy_decode_phonemes(eval_c[0]) == greedy_decode_phonemes(eval_c2[0])


def test_padding_invariance_long_recordings_and_day_orthogonality():
    torch.manual_seed(7)
    # Test both architectures for: (a) zero padding leakage between short & long trials in a batch,
    # (b) long recordings > 1500 bins with zero compression, (c) exact SO(128) orthogonality of day_input.
    short_trial = torch.randn(65, 128)
    long_trial = torch.randn(1620, 128)  # > 1500 bins -> 405 stride-4 frames!

    for arch, kw in (
        ("gru", {"hidden_size": 24, "num_layers": 2, "dropout": 0.0, "input_dropout": 0.0, "inter_layer": 1}),
        ("conformer", {"d_model": 24, "num_layers": 2, "num_heads": 4, "ffn_mult": 2, "conv_kernel": 7, "dropout": 0.0, "drop_path": 0.0, "inter_layer": 1}),
    ):
        model = StandalonePhonemeCTC(
            arch=arch,
            in_channels=128,
            day_ids=[0, 5],
            day_input_mode="shift_scale_ortho",
            backbone_kwargs=kw,
        ).eval()

        # Non-trivial day rotation: verify Q^T Q == I and det(Q) == +1
        with torch.no_grad():
            model.day_input.skew_raw.normal_(0.0, 0.3)
            q = model.day_input._rotations(torch.tensor([0, 1]))
            eye = torch.eye(128).expand_as(q)
            assert torch.allclose(q.mT @ q, eye, atol=1e-5)
            assert torch.allclose(torch.linalg.det(q), torch.ones(2, 1), atol=1e-5)

        alone = model.predict_log_probs([short_trial], day_ids=[0])[0]
        batched = model.predict_log_probs([short_trial, long_trial], day_ids=[0, 5])
        assert alone.shape == (17, N_VOCAB)
        assert batched[0].shape == (17, N_VOCAB)
        assert batched[1].shape == (405, N_VOCAB)
        assert np.allclose(alone, batched[0], atol=1e-4), f"{arch} leaked padding into short trial"


def test_infeasible_length_candidate_handled_cleanly():
    enc = _toy_encoder()
    # Only 3 frames: cannot fit "craigslist" (10 units incl. SIL)
    lp = _make_peaked_log_probs([BLANK_ID, PHONEME_TO_ID["K"], BLANK_ID], peak=5.0)
    res = score_candidates_ctc(lp, ["craigslist", ""], enc)
    assert res[0]["valid"] is False
    assert math.isfinite(res[0]["raw_sub"])
    assert res[1]["valid"] is True and res[1]["raw_sub"] == 0.0


def test_phase_shifted_ctc_ensemble_preserves_spikes():
    # Two CTC models emit the exact same phoneme sequence ("cat" -> K AE T SIL) shifted by 2 frames!
    k, ae, t_ph = PHONEME_TO_ID["K"], PHONEME_TO_ID["AE"], PHONEME_TO_ID["T"]
    m1_toks = [BLANK_ID, BLANK_ID, k, BLANK_ID, ae, BLANK_ID, t_ph, BLANK_ID, SIL_ID, BLANK_ID, BLANK_ID, BLANK_ID]
    m2_toks = [BLANK_ID, BLANK_ID, BLANK_ID, BLANK_ID, k, BLANK_ID, ae, BLANK_ID, t_ph, BLANK_ID, SIL_ID, BLANK_ID]
    lp1 = _make_peaked_log_probs(m1_toks, peak=10.0)
    lp2 = _make_peaked_log_probs(m2_toks, peak=10.0)

    ens = ensemble_frame_log_probs([lp1, lp2], align_lags=True, max_lag=3, mode="mixture")
    assert greedy_decode_phonemes(ens)[0] == [k, ae, t_ph, SIL_ID]
    assert np.allclose(np.exp(ens).sum(axis=-1), 1.0, atol=1e-5)

    # Even with non-uniform spike timings where frame alignment fails, sequence-level CTC ensembling is exact!
    m3_toks = [BLANK_ID, k, BLANK_ID, BLANK_ID, BLANK_ID, ae, BLANK_ID, t_ph, BLANK_ID, BLANK_ID, SIL_ID, BLANK_ID]
    lp3 = _make_peaked_log_probs(m3_toks, peak=10.0)
    seq_ens, seq_score = ensemble_sequence_phoneme_decode([lp1, lp2, lp3])
    assert seq_ens == [k, ae, t_ph, SIL_ID]
    assert seq_score > 15.0


@pytest.mark.parametrize("arch", ("conformer", "gru"))
def test_strict_fp64_future_perturbation_jacobian_is_exact_zero(arch):
    """Bug #5 strict fp64 causal audit: perturbing future input bins t >= 4*(k+1) has EXACT 0.0
    Jacobian and EXACT 0.0 forward diff on output frames 0..k for both causal Conformer and causal GRU,
    while acausal counterparts have strictly nonzero future Jacobian (negative control)."""
    torch.manual_seed(123)
    in_ch = 128
    seq_len = 64  # 16 stride-4 frames (0..15)
    backbone_kw = (
        {"d_model": 32, "num_layers": 3, "num_heads": 4, "ffn_mult": 2, "conv_kernel": 7, "dropout": 0.0, "drop_path": 0.0, "inter_layer": 2}
        if arch == "conformer"
        else {"hidden_size": 24, "num_layers": 3, "dropout": 0.0, "input_dropout": 0.0, "inter_layer": 2}
    )

    causal_model = StandalonePhonemeCTC(
        arch=arch,
        in_channels=in_ch,
        day_ids=[0, 1],
        day_input_mode="shift_scale_ortho",
        backbone_kwargs=backbone_kw,
        causal=True,
    ).double().eval()
    assert isinstance(causal_model.augment, CausalTable11Augment)
    if arch == "gru":
        assert causal_model.backbone.bidirectional is False

    # Non-trivial day rotation & gain/bias
    with torch.no_grad():
        causal_model.day_input.skew_raw.normal_(0.0, 0.25)
        causal_model.day_input.delta_gain.normal_(0.0, 0.1)
        causal_model.day_input.bias.normal_(0.0, 0.1)

    # Check exact fp64 Jacobian == 0.0 across multiple cutoffs k (including batched unequal lengths!)
    for k in (0, 3, 7, 11):
        t_future = 4 * (k + 1)
        x = torch.randn(seq_len, in_ch, dtype=torch.float64, requires_grad=True)
        lp, out_len, inter_lp = causal_model([x], day_ids=[0])
        assert lp.dtype == torch.float64
        assert out_len.tolist() == [seq_len // 4]
        assert inter_lp is not None and inter_lp.dtype == torch.float64

        # Random linear combination of all outputs at frames 0..k (main + inter head)
        w_main = torch.randn_like(lp[0, : k + 1])
        w_inter = torch.randn_like(inter_lp[0, : k + 1])
        scalar = (lp[0, : k + 1] * w_main).sum() + (inter_lp[0, : k + 1] * w_inter).sum()
        (grad_x,) = torch.autograd.grad(scalar, x)

        future_grad_max = float(grad_x[t_future:].abs().max().item())
        past_grad_max = float(grad_x[:t_future].abs().max().item())
        assert future_grad_max == 0.0, f"{arch} causal leaked future grad {future_grad_max} at cutoff k={k}"
        assert past_grad_max > 0.0, f"{arch} causal has degenerate zero past grad at cutoff k={k}"

        # Finite-difference future perturbation check in fp64 (exact 0.0 diff)
        x_pert = x.detach().clone()
        x_pert[t_future:] += 50.0 * torch.randn_like(x_pert[t_future:])
        with torch.no_grad():
            lp_base, _, _ = causal_model([x.detach()], day_ids=[0])
            lp_pert, _, _ = causal_model([x_pert], day_ids=[0])
        assert float((lp_base[0, : k + 1] - lp_pert[0, : k + 1]).abs().max().item()) == 0.0

    # Also verify batched unequal-length padding invariance in causal mode
    x_short = torch.randn(41, in_ch, dtype=torch.float64)
    x_long = torch.randn(88, in_ch, dtype=torch.float64)
    with torch.no_grad():
        lp_alone, len_alone, _ = causal_model([x_short], day_ids=[0])
        lp_batch, len_batch, _ = causal_model([x_short, x_long], day_ids=[0, 1])
    assert len_alone.tolist() == [11] and len_batch.tolist() == [11, 22]
    assert float((lp_alone[0, :11] - lp_batch[0, :11]).abs().max().item()) < 1e-12

    # Verify CausalTable11Augment in training mode (delay-only jitter + left-only smoothing) has zero future reads
    aug = CausalTable11Augment(
        channel_gain_sd=0.0,
        channel_offset_sd=0.0,
        white_noise_sd=0.0,
        mask_channel_prob=0.0,
        mask_time_prob=0.0,
        jitter_steps=8,
        smooth_sd_range=(1.0, 1.0),
    ).train()
    x_aug = torch.randn(1, 40, 16, dtype=torch.float64, requires_grad=True)
    torch.manual_seed(99)
    y_aug = aug(x_aug)
    (g_aug,) = torch.autograd.grad((y_aug[0, :20] * torch.randn_like(y_aug[0, :20])).sum(), x_aug)
    assert float(g_aug[0, 20:].abs().max().item()) == 0.0

    # Negative control: acausal model MUST have strictly nonzero future Jacobian
    acausal_model = StandalonePhonemeCTC(
        arch=arch,
        in_channels=in_ch,
        day_ids=[0, 1],
        day_input_mode="shift_scale_ortho",
        backbone_kwargs=backbone_kw,
        causal=False,
    ).double().eval()
    x_ac = torch.randn(seq_len, in_ch, dtype=torch.float64, requires_grad=True)
    lp_ac, _, _ = acausal_model([x_ac], day_ids=[0])
    (grad_ac,) = torch.autograd.grad((lp_ac[0, :4] * torch.randn_like(lp_ac[0, :4])).sum(), x_ac)
    assert float(grad_ac[16:].abs().max().item()) > 1e-6, f"Negative control failed for acausal {arch}"


def test_char28_and_bpe129_vocab_checkpoint_roundtrip_and_scoring(tmp_path):
    torch.manual_seed(11)
    train_corpus = [
        "hello world today",
        "the cat sat on the mat",
        "the weather is very nice today",
        "hello cat and hello world",
        "neural speech decoding works well",
        "decoding neural speech every day",
    ] * 4

    # 1. char28
    char_enc = build_ctc_encoder("char28")
    assert char_enc.vocab_size == 28
    assert char_enc.decode_ids(char_enc.encode_text("Hello, World!")) == "hello world"

    # 2. bpe129 deterministic train-only fit
    bpe_enc1 = build_ctc_encoder("bpe129", train_sentences=train_corpus)
    bpe_enc2 = build_ctc_encoder("bpe129", train_sentences=train_corpus)
    assert bpe_enc1.to_dict() == bpe_enc2.to_dict()
    assert 28 < bpe_enc1.vocab_size <= 129
    assert bpe_enc1.decode_ids(bpe_enc1.encode_text("Hello, World!")) == "hello world"

    trials = [torch.randn(80, 128), torch.randn(64, 128)]
    for vtype, enc, causal in (
        ("char28", char_enc, False),
        ("char28", char_enc, True),
        ("bpe129", bpe_enc1, False),
    ):
        model = StandalonePhonemeCTC(
            arch="conformer",
            in_channels=128,
            day_ids=[0, 1],
            backbone_kwargs={"d_model": 32, "num_layers": 2, "num_heads": 4, "ffn_mult": 2, "conv_kernel": 7, "inter_layer": 1, "vocab_size": enc.vocab_size},
            causal=causal,
            vocab_type=vtype,
            tokenizer_dict=enc.to_dict(),
        )
        lp, out_len, inter_lp = model(trials, day_ids=[0, 1])
        assert lp.shape == (2, 20, enc.vocab_size)
        targets = [enc.encode_text("hello world"), enc.encode_text("the cat")]
        loss, n_tok = compute_ctc_loss(lp, out_len, targets, inter_log_probs=inter_lp)
        assert n_tok > 0 and torch.isfinite(loss)
        loss.backward()

        ckpt_p = tmp_path / f"{vtype}_{int(causal)}.pt"
        save_phoneme_ctc_checkpoint(ckpt_p, model, meta={"epoch": 3})
        reloaded, _ = load_phoneme_ctc_checkpoint(ckpt_p)
        assert reloaded.vocab_type == vtype
        assert reloaded.vocab_size == enc.vocab_size
        assert reloaded.causal == causal
        reloaded_enc = reloaded.build_encoder()
        assert reloaded_enc.to_dict() == enc.to_dict()

        lps_a = model.predict_log_probs(trials, day_ids=[0, 1])
        lps_b = reloaded.predict_log_probs(trials, day_ids=[0, 1])
        assert np.allclose(lps_a[0], lps_b[0], atol=1e-5)

        sc = score_candidates_ctc(lps_b[0], ["hello world", "the cat", ""], reloaded_enc)
        assert all(math.isfinite(row["raw_sub"]) and math.isfinite(row["norm_sub"]) for row in sc)
        assert sc[2]["raw_sub"] == 0.0


def test_legacy_checkpoint_backwards_compatibility(tmp_path):
    """Checkpoints saved by running 1909963/1909993 lack causal/vocab_type/tokenizer_dict in config."""
    torch.manual_seed(5)
    model = StandalonePhonemeCTC(
        arch="gru",
        in_channels=128,
        day_ids=[0, 1],
        backbone_kwargs={"hidden_size": 24, "num_layers": 2, "dropout": 0.1, "input_dropout": 0.1, "inter_layer": 1},
    ).eval()
    legacy_cfg = {
        k: v
        for k, v in model.config_dict().items()
        if k not in ("causal", "vocab_type", "tokenizer_dict")
    }
    p = tmp_path / "legacy_best.pt"
    torch.save({"config": legacy_cfg, "model": model.state_dict(), "meta": {"epoch": 10}}, p)

    reloaded, meta = load_phoneme_ctc_checkpoint(p)
    assert meta["epoch"] == 10
    assert reloaded.causal is False
    assert reloaded.vocab_type == "phoneme41"
    assert reloaded.vocab_size == N_VOCAB
    trial = torch.randn(60, 128)
    assert np.allclose(
        model.predict_log_probs([trial], day_ids=[0])[0],
        reloaded.predict_log_probs([trial], day_ids=[0])[0],
        atol=1e-6,
    )


def test_days39_44_shrinkage_moment_matching_causal_and_offline():
    torch.manual_seed(21)
    c = 16
    ref_trials = [torch.randn(50, c) for _ in range(5)]
    ref_m, ref_s = compute_frame_moments(ref_trials)

    # Shifted day-39 validation trials (mean +2.0, std * 1.8) + untouched day-10 trial
    t_day10 = torch.randn(40, c)
    t_d39_0 = torch.randn(40, c) * 1.8 + 2.0
    t_d39_1 = torch.randn(45, c) * 1.8 + 2.0
    t_d39_2 = torch.randn(50, c) * 1.8 + 2.0
    trials = [t_day10, t_d39_0, t_d39_1, t_d39_2]
    days = [10, 39, 39, 39]
    blocks = [1, 2, 2, 2]
    phys = [0, 10, 20, 30]
    train_moments = {39: (ref_m, ref_s)}

    # mode="none" -> exact identity
    out_none = adapt_days39_44_trials(trials, days, blocks, phys, train_moments, mode="none", alpha=0.75)
    for a, b in zip(trials, out_none, strict=True):
        assert torch.equal(a, b)

    # mode="causal" -> day 10 untouched; first trial on day 39 exact identity; trial 1 invariant to perturbing trial 2!
    out_c1 = adapt_days39_44_trials(trials, days, blocks, phys, train_moments, mode="causal", alpha=0.75)
    assert torch.equal(out_c1[0], t_day10)
    assert torch.equal(out_c1[1], t_d39_0)
    assert not torch.allclose(out_c1[2], t_d39_1)

    trials_pert = [t_day10, t_d39_0, t_d39_1, t_d39_2 + 100.0]
    out_c2 = adapt_days39_44_trials(trials_pert, days, blocks, phys, train_moments, mode="causal", alpha=0.75)
    assert torch.equal(out_c1[2], out_c2[2]), "Causal moment matching leaked future trial!"

    # mode="offline" -> day 10 untouched; day 39 trials shifted closer to ref mean
    out_off = adapt_days39_44_trials(trials, days, blocks, phys, train_moments, mode="offline", alpha=0.75)
    assert torch.equal(out_off[0], t_day10)
    raw_err = (compute_frame_moments([t_d39_0, t_d39_1, t_d39_2])[0] - ref_m).abs().mean()
    off_err = (compute_frame_moments(out_off[1:])[0] - ref_m).abs().mean()
    assert off_err < 0.4 * raw_err


def _write_synthetic_h5(path, in_channels: int = 128):
    rng = np.random.default_rng(42)
    train_sents = [
        "hello world",
        "the cat sat",
        "hello cat",
        "world today",
        "the world today",
        "cat sat today",
    ]
    val_sents = ["hello world", "the cat sat", "world today"]
    day_date_map = {0: "[2024, 1, 1]", 1: "[2024, 1, 2]", 39: "[2025, 2, 10]"}
    with h5py.File(path, "w") as f:
        f.attrs["dataset"] = "brandman_2024_text"
        f.attrs["in_channels"] = in_channels
        for split, sents, days, blocks, ptrials in (
            ("train", train_sents, [0, 0, 1, 1, 39, 39], [1, 1, 1, 1, 1, 1], [0, 1, 0, 1, 0, 1]),
            ("val", val_sents, [0, 1, 39], [2, 2, 2], [5, 6, 7]),
        ):
            grp = f.create_group(split)
            lens = [60, 64, 68, 72, 60, 64][: len(sents)]
            offs = np.zeros(len(sents) + 1, dtype=np.int64)
            offs[1:] = np.cumsum(lens)
            spikes = rng.standard_normal((int(offs[-1]), in_channels)).astype(np.float32)
            grp.create_dataset("spikes", data=spikes)
            grp.create_dataset("offsets", data=offs)
            grp.create_dataset("day_idx", data=np.asarray(days, dtype=np.int64))
            grp.create_dataset("block", data=np.asarray(blocks, dtype=np.int64))
            grp.create_dataset("trial_num", data=np.asarray(ptrials, dtype=np.int64))
            grp.create_dataset("sentence", data=np.asarray(sents, dtype=h5py.string_dtype("utf-8")))
            grp.create_dataset("day", data=np.asarray([day_date_map[d] for d in days], dtype=h5py.string_dtype("utf-8")))


def test_phase0_work_scoring_and_train_tmp_out(tmp_path):
    """End-to-end smoke test for:
      1. `train_all45_phoneme_ctc.py` with `--tmp-out`, `--vocab-type bpe129`, `--causal`, `--kernel-size 7`
      2. `eval_phoneme_span_ger.py --phase0-work ... --phase0-only --adapt-days39-44 causal`
      3. `eval_wer2_phase0.load_sidecar(..., kind='phone')` compatibility on 100% of unique texts.
    """
    import importlib.util

    cache_p = tmp_path / "synth.h5"
    _write_synthetic_h5(cache_p, in_channels=128)

    # 1. Train causal char28 & causal bpe129 models via --tmp-out
    scripts_dir = (
        torch.hub._get_torch_home() if False else None
    )
    repo_root = (
        __import__("pathlib").Path(__file__).resolve().parents[1]
    )
    train_spec = importlib.util.spec_from_file_location("train_ctc_mod", repo_root / "scripts" / "train_all45_phoneme_ctc.py")
    train_mod = importlib.util.module_from_spec(train_spec)
    train_spec.loader.exec_module(train_mod)

    final_char = tmp_path / "final_char"
    scratch_char = tmp_path / "scratch_char"
    rc = train_mod.main([
        "--cache", str(cache_p),
        "--out", str(final_char),
        "--tmp-out", str(scratch_char),
        "--arch", "conformer",
        "--vocab-type", "char28",
        "--causal",
        "--d-model", "32",
        "--num-layers", "2",
        "--num-heads", "4",
        "--ffn-mult", "2",
        "--kernel-size", "7",
        "--inter-layer", "1",
        "--epochs", "1",
        "--batch-size", "2",
        "--eval-batch-size", "2",
        "--device", "cpu",
        "--val-only",
    ])
    assert rc == 0
    assert (final_char / "BEST.pt").exists()
    assert (final_char / "log.jsonl").exists()
    assert (final_char / "summary.json").exists()
    assert not (final_char / "LAST.pt").exists(), "LAST.pt must NEVER be copied to --out when --tmp-out is used"
    assert (scratch_char / "LAST.pt").exists()

    final_bpe = tmp_path / "final_bpe"
    rc2 = train_mod.main([
        "--cache", str(cache_p),
        "--out", str(final_bpe),
        "--arch", "gru",
        "--vocab-type", "bpe129",
        "--causal",
        "--hidden-size", "24",
        "--num-layers", "2",
        "--inter-layer", "1",
        "--epochs", "1",
        "--batch-size", "2",
        "--eval-batch-size", "2",
        "--device", "cpu",
        "--val-only",
    ])
    assert rc2 == 0
    assert (final_bpe / "BEST.pt").exists()

    # 2. Build synthetic _phase0_work + _phase0_work/matched
    p0_dir = tmp_path / "_phase0_work"
    matched_dir = p0_dir / "matched"
    matched_dir.mkdir(parents=True)
    sig_val = "sig_val_test"
    sig_train = "sig_train_test"
    (p0_dir / "cohort.json").write_text(json.dumps({"val_only": True, "calibration": [0, 2, 4]}))
    (p0_dir / "model-0.json").write_text(json.dumps({"signature": sig_val}))
    (matched_dir / "model-0.json").write_text(json.dumps({"signature": sig_train}))
    (matched_dir / "profile.json").write_text(json.dumps({"noise_sd": 0.9}))

    train_shard = [
        {"split": "train", "trial": 0, "day": 0, "bins": 60, "signature": sig_train, "texts": ["hello world", "hello cat", ""]},
        {"split": "train", "trial": 2, "day": 1, "bins": 68, "signature": sig_train, "texts": ["hello cat", "world today"]},
        {"split": "train", "trial": 4, "day": 39, "bins": 60, "signature": sig_train, "texts": ["the world today", "the cat sat"]},
    ]
    val_shard = [
        {"split": "val", "trial": 0, "day": 0, "bins": 60, "signature": sig_val, "texts": ["hello world", "hello world", "hello cat"]},
        {"split": "val", "trial": 1, "day": 1, "bins": 64, "signature": sig_val, "texts": ["the cat sat", "cat sat today"]},
        {"split": "val", "trial": 2, "day": 39, "bins": 68, "signature": sig_val, "texts": ["world today", "hello world"]},
    ]
    (matched_dir / "shard-0.jsonl").write_text("\n".join(json.dumps(r) for r in train_shard) + "\n")
    (p0_dir / "shard-0.jsonl").write_text("\n".join(json.dumps(r) for r in val_shard) + "\n")

    eval_spec = importlib.util.spec_from_file_location("eval_ctc_mod", repo_root / "scripts" / "eval_phoneme_span_ger.py")
    eval_mod = importlib.util.module_from_spec(eval_spec)
    eval_spec.loader.exec_module(eval_mod)

    eval_out = tmp_path / "phase0_eval_out"
    rc3 = eval_mod.main([
        "--cache", str(cache_p),
        "--models",
        f"char_c={final_char / 'BEST.pt'}",
        f"bpe_g={final_bpe / 'BEST.pt'}",
        "--out-dir", str(eval_out),
        "--phase0-work", str(p0_dir),
        "--phase0-only",
        "--adapt-days39-44", "causal",
        "--device", "cpu",
        "--val-only",
    ])
    assert rc3 == 0
    scores_path = eval_out / "phase0_ctc_scores.json"
    assert scores_path.exists()
    payload = json.loads(scores_path.read_text())
    assert payload["val_only"] is True
    assert payload["cohort"]["n_train_cal"] == 3
    assert payload["cohort"]["n_val"] == 3
    assert len(payload["trials"]) == 6

    # 3. Verify direct compatibility with eval_wer2_phase0.load_sidecar
    import sys as _sys
    p0_spec = importlib.util.spec_from_file_location("eval_wer2_phase0_mod", repo_root / "scripts" / "eval_wer2_phase0.py")
    p0_mod = importlib.util.module_from_spec(p0_spec)
    _sys.modules[p0_spec.name] = p0_mod
    p0_spec.loader.exec_module(p0_mod)

    cols = p0_mod.load_sidecar(scores_path, None, kind="phone")
    assert "norm_sub" in cols
    table = cols["norm_sub"]
    for row in (*train_shard, *val_shard):
        for txt in row["texts"]:
            if txt:
                assert (row["split"], row["trial"], txt) in table
                assert math.isfinite(table[(row["split"], row["trial"], txt)])


def test_cuda_native_bf16_disables_emulation_and_falls_back(monkeypatch):
    """T1-B2 regression: avoid emulated BF16 on Turing (e.g. RTX 2080 Ti) while keeping legacy fallback."""
    import inspect
    from bit_experiments.phoneme_ctc_decoder import _cuda_native_bf16_supported

    seen_kwargs: list[dict] = []

    def emulated_turing(*, including_emulation: bool = True) -> bool:
        seen_kwargs.append({"including_emulation": including_emulation})
        return including_emulation  # True only when emulation is allowed

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", emulated_turing)
    assert _cuda_native_bf16_supported() is False
    assert seen_kwargs == [{"including_emulation": False}]

    def legacy_signature() -> bool:
        return True

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", legacy_signature)
    assert _cuda_native_bf16_supported() is True

    fwd_src = inspect.getsource(StandalonePhonemeCTC.forward)
    assert "_cuda_native_bf16_supported()" in fwd_src
    assert "torch.cuda.is_bf16_supported()" not in fwd_src



