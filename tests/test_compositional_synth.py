"""Fast CPU unit tests for compositional neural synthesis (compositional_synth.py)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import det as scipy_det
from scipy.stats import multivariate_normal

from bit_experiments.compositional_synth import (
    BOS_TOKEN,
    EOS_TOKEN,
    CanonicalPhonemeSynth,
    DayCanonicalMap,
    DiphoneSpliceBank,
    NeuralTrial,
    PhonemeSpan,
    SyntheticCorpusBuilder,
    expand_homophones,
    extract_phoneme_spans_from_ctc,
    filter_hidden_trials,
    hidden_phone_string_leakage_report,
    load_synthetic_bank,
    normalize_words,
    partition_word_strata,
    resolve_array_channel_groups,
    save_synthetic_bank,
    select_hidden_words,
    variance_preserving_crossfade,
    word_diphones_triphones,
)
from bit_experiments.textmetrics import normalize

# Tiny deterministic word->phoneme lexicon for fast CPU unit tests (no g2p_en load needed).
_LEXICON: dict[str, list[str]] = {
    "cat": ["K", "AE", "T"],
    "bat": ["B", "AE", "T"],
    "cab": ["K", "AE", "B"],
    "tab": ["T", "AE", "B"],
    "dog": ["D", "AO", "G"],
    "bog": ["B", "AO", "G"],
    "dot": ["D", "AO", "T"],
    "got": ["G", "AO", "T"],
    "god": ["G", "AO", "D"],
    "cot": ["K", "AO", "T"],
    "cod": ["K", "AO", "D"],
    "bad": ["B", "AE", "D"],
    "dad": ["D", "AE", "D"],
    "tag": ["T", "AE", "G"],
    "bag": ["B", "AE", "G"],
    "gag": ["G", "AE", "G"],
    "zebra": ["Z", "IY", "B", "R", "AH"],
    "the": ["DH", "AH"],
    "and": ["AE", "N", "D"],
    "to": ["T", "UW"],
    "novel": ["K", "AO", "G"],       # unseen word built purely from seen diphones (K,AO), (AO,G)
    "rareword": ["K", "AE", "D"],    # unseen word built purely from seen diphones (K,AE), (AE,D)
    "xenon": ["Z", "EH", "N"],       # unseen word with unseen diphones
}


def _word_g2p(word: str) -> list[str]:
    w = normalize(word)
    if w in _LEXICON:
        return list(_LEXICON[w])
    return ["K", "AE", "T"]


def _sent_g2p(sentence: str) -> list[str]:
    out: list[str] = []
    for w in normalize_words(sentence):
        if out:
            out.append("SIL")
        out.extend(_word_g2p(w))
    return out


def _random_so(d: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    q *= np.sign(np.diag(r))[None, :]
    if np.linalg.det(q) < 0:
        q[:, -1] *= -1.0
    return q


def _make_synthetic_dataset(
    *,
    n_channels: int = 12,
    days: tuple[int, ...] = (0, 1),
    n_repeats_per_phrase: int = 4,
    seed: int = 7,
    word_specific_signal_scale: float = 0.0,
    noise_sd: float = 0.35,
    ar_rho: float = 0.5,
) -> tuple[list[NeuralTrial], dict[str, np.ndarray], dict[int, np.ndarray]]:
    """Generate aligned multi-day neural trials with known ground-truth phone templates and SO drift."""
    rng = np.random.default_rng(seed)
    phones = sorted({p for seq in _LEXICON.values() for p in seq} | {"SIL"})
    # Distinct early/mid/late templates per phoneme in canonical space.
    templates = {p: rng.standard_normal((3, n_channels)) * 1.4 for p in phones}

    # Per-day drift: shift, scale, and SO rotation.
    day_rot = {d: (np.eye(n_channels) if d == days[0] else _random_so(n_channels, rng)) for d in days}
    day_mean = {d: rng.uniform(-1.5, 1.5, size=n_channels) for d in days}
    day_std = {d: rng.uniform(0.6, 1.8, size=n_channels) for d in days}

    # Correlated spatial noise factor + diagonal.
    factor = rng.standard_normal((n_channels, min(3, n_channels - 1))) * (noise_sd * 0.6)
    diag_sd = np.full(n_channels, noise_sd * 0.8)

    phrases = [
        "cat dog",
        "bat bog",
        "cab dot",
        "tab got",
        "cot bad",
        "tag bag",
        "dad cod",
        "cat tag",
    ]
    word_offsets = {
        w: rng.standard_normal(n_channels) * word_specific_signal_scale
        for phrase in phrases
        for w in phrase.split()
    }

    trials: list[NeuralTrial] = []
    for d in days:
        for phrase in phrases:
            words = phrase.split()
            for _ in range(n_repeats_per_phrase):
                spans: list[PhonemeSpan] = []
                mu_parts: list[np.ndarray] = []
                cur = 0
                for wi, w in enumerate(words):
                    if wi > 0:
                        dur = 4
                        spans.append(PhonemeSpan("SIL", cur, cur + dur))
                        mu_parts.append(np.repeat(templates["SIL"][1:2], dur, axis=0))
                        cur += dur
                    w_off = word_offsets[w]
                    for ph in _LEXICON[w]:
                        dur = 6
                        spans.append(PhonemeSpan(ph, cur, cur + dur))
                        # 2 bins each for early, mid, late phase + optional unmodeled word-specific offset s.
                        seg = np.repeat(templates[ph], 2, axis=0) + w_off[None, :]
                        mu_parts.append(seg)
                        cur += dur
                mu_can = np.concatenate(mu_parts, axis=0)
                t_len = len(mu_can)

                # Spatially correlated AR(1) noise.
                eps = rng.standard_normal((t_len, n_channels)) * diag_sd[None, :] + (
                    rng.standard_normal((t_len, factor.shape[1])) @ factor.T
                )
                noise = np.empty_like(eps)
                noise[0] = eps[0]
                scale = np.sqrt(1.0 - ar_rho**2)
                for t in range(1, t_len):
                    noise[t] = ar_rho * noise[t - 1] + scale * eps[t]

                x_can = mu_can + noise
                x_day = (x_can @ day_rot[d].T) * day_std[d] + day_mean[d]
                trials.append(NeuralTrial(spikes=x_day.astype(np.float32), day=d, text=phrase, spans=tuple(spans)))
    return trials, templates, day_rot


# --------------------------------------------------------------------------- #
# Test 1: Variance-preserving crossfade exactness
# --------------------------------------------------------------------------- #

def test_variance_preserving_crossfade_exact() -> None:
    rng = np.random.default_rng(123)
    fade_bins = 5
    n_channels = 20000
    seg_a = rng.standard_normal((12, n_channels))
    seg_b = rng.standard_normal((12, n_channels))

    out = variance_preserving_crossfade(seg_a, seg_b, fade_bins=fade_bins, ramp="cosine")
    assert out.shape == (12 + 12 - fade_bins, n_channels)

    # Check every single fade bin preserves unit variance ≈ 1.0.
    fade_slice = out[12 - fade_bins : 12]
    fade_vars = np.var(fade_slice, axis=1)
    assert np.allclose(fade_vars, 1.0, atol=0.03), f"Expected unit variance across fade bins, got {fade_vars}"

    # Contrast against naive linear fade at the midpoint bin (alpha = 0.5 -> variance = 0.5).
    naive_mid = 0.5 * seg_a[-3] + 0.5 * seg_b[2]
    assert np.isclose(np.var(naive_mid), 0.5, atol=0.03)
    assert abs(fade_vars[fade_bins // 2] - 1.0) < 0.03

    # Also verify non-zero known means blend smoothly while residuals stay unit variance.
    mu_a = np.full(n_channels, 3.0)
    mu_b = np.full(n_channels, -1.0)
    out_mu = variance_preserving_crossfade(
        seg_a + mu_a[None, :],
        seg_b + mu_b[None, :],
        fade_bins=fade_bins,
        mean_a=mu_a,
        mean_b=mu_b,
        ramp="linear",
    )
    mid = out_mu[12 - fade_bins + fade_bins // 2]
    assert np.isclose(np.mean(mid), 1.0, atol=0.03)  # 0.5 * 3 + 0.5 * (-1) = 1.0
    assert np.isclose(np.var(mid), 1.0, atol=0.03)


# --------------------------------------------------------------------------- #
# Test 2: DayCanonicalMap invertibility, SO(g) det=+1, and T15/T12 block layout
# --------------------------------------------------------------------------- #

def test_day_canonical_map_invertible_and_so_det(tmp_path) -> None:
    trials, _, _ = _make_synthetic_dataset(n_channels=16, days=(0, 1, 2), n_repeats_per_phrase=2, seed=11)
    cmap = DayCanonicalMap.fit(trials, groups=[list(range(8)), list(range(8, 16))])

    rng = np.random.default_rng(99)
    for d in (0, 1, 2):
        x = rng.standard_normal((25, 16)).astype(np.float32) * 3.0 + 1.25
        x_can = cmap.to_canonical(x, d)
        x_rec = cmap.from_canonical(x_can, d)
        assert np.max(np.abs(x_rec - x)) < 1e-5

        for r_b in cmap.block_rotations(d):
            assert np.allclose(r_b.T @ r_b, np.eye(r_b.shape[0]), atol=1e-10)
            assert np.isclose(np.linalg.det(r_b), 1.0, atol=1e-10)

        full_r = cmap.full_rotation(d)
        assert np.allclose(full_r[:8, 8:], 0.0)
        assert np.allclose(full_r[8:, :8], 0.0)
        assert np.isclose(np.linalg.det(full_r), 1.0, atol=1e-10)

    # Save/load round-trip preserves exact maps.
    save_path = cmap.save(tmp_path / "canonical_map.npz")
    loaded = DayCanonicalMap.load(save_path)
    x_probe = rng.standard_normal((10, 16)).astype(np.float32)
    assert np.allclose(cmap.to_canonical(x_probe, 1), loaded.to_canonical(x_probe, 1), atol=1e-6)

    # Verify T15 4x128 and T12 2x128 physical Utah-array block structure.
    g_t15 = resolve_array_channel_groups(512, dataset="brandman_2024_text")
    assert len(g_t15) == 4 and all(len(g) == 128 for g in g_t15)
    assert np.array_equal(g_t15[0][:64], np.arange(0, 64))
    assert np.array_equal(g_t15[0][64:], np.arange(256, 320))

    g_t12 = resolve_array_channel_groups(256, dataset="willett_2023_text")
    assert len(g_t12) == 2 and all(len(g) == 128 for g in g_t12)
    # T12 superior 6v = electrodes 32..95 (+128 for SBP)
    assert np.array_equal(g_t12[0][:64], np.arange(32, 96))
    assert np.array_equal(g_t12[0][64:], np.arange(160, 224))
    # T12 inferior 6v = electrodes 0..31 + 96..127 (+128 for SBP)
    expected_inf_elec = np.concatenate([np.arange(0, 32), np.arange(96, 128)])
    assert np.array_equal(g_t12[1][:64], expected_inf_elec)
    assert np.array_equal(g_t12[1][64:], expected_inf_elec + 128)

    # Fit on a tiny T12-shaped (256 ch) covariance fallback (no spans) and verify SO(128) blocks.
    t12_trials = [
        NeuralTrial(spikes=rng.standard_normal((40, 256)).astype(np.float32), day=0),
        NeuralTrial(spikes=rng.standard_normal((40, 256)).astype(np.float32), day=1),
    ]
    cmap_t12 = DayCanonicalMap.fit(t12_trials, dataset="t12")
    assert len(cmap_t12.block_rotations(1)) == 2
    for r_b in cmap_t12.block_rotations(1):
        assert r_b.shape == (128, 128)
        assert np.allclose(r_b.T @ r_b, np.eye(128), atol=1e-9)
        assert np.isclose(scipy_det(r_b), 1.0, atol=1e-9)


# --------------------------------------------------------------------------- #
# Test 3: Strict hidden-word exclusion and split lock (zero leakage)
# --------------------------------------------------------------------------- #

def test_hidden_word_exclusion_strict_no_leakage() -> None:
    train_texts = (
        ["the cat and the dog"] * 10
        + ["the zebra and the bat"] * 8
        + ["the dog and the tab"] * 6
        + ["rareword appears twice"] * 2
    )
    val_texts = ["a cat saw the zebra", "the dog likes rareword"]

    hidden = select_hidden_words(
        train_texts,
        val_texts,
        min_train_count=5,
        max_train_count=20,
        min_val_count=1,
        max_words=10,
        seed=42,
    )
    # Function words ("the", "and") and below-min ("rareword") must be excluded.
    assert "the" not in hidden
    assert "and" not in hidden
    assert "rareword" not in hidden
    assert set(hidden) == {"cat", "dog", "zebra"}

    kept, excluded = filter_hidden_trials(train_texts, {"zebra"})
    assert len(excluded) == 8
    assert len(kept) == len(train_texts) - 8
    assert all("zebra" not in normalize_words(train_texts[i]) for i in kept)

    # Test split lock on every split-taking entry point.
    with pytest.raises(ValueError, match="Test split"):
        select_hidden_words(train_texts, val_texts, split="test")
    with pytest.raises(ValueError, match="Test split"):
        partition_word_strata(train_texts, val_texts, _word_g2p, split="test")

    trials, _, _ = _make_synthetic_dataset(n_channels=8, days=(0,), n_repeats_per_phrase=2, seed=3)
    cmap = DayCanonicalMap.fit(trials)

    with pytest.raises(ValueError, match="Test split"):
        DayCanonicalMap.fit(trials, split="test")
    with pytest.raises(ValueError, match="Test split"):
        DiphoneSpliceBank.fit(trials, cmap, split="test")
    with pytest.raises(ValueError, match="not permitted"):
        DiphoneSpliceBank.fit(trials, cmap, split="val")
    with pytest.raises(ValueError, match="Test split"):
        CanonicalPhonemeSynth.fit(trials, cmap, split="test")
    with pytest.raises(ValueError, match="not permitted"):
        CanonicalPhonemeSynth.fit(trials, cmap, split="val")

    # Trial tagged with split="test" inside train call must also be rejected.
    tainted_trial = NeuralTrial(spikes=trials[0].spikes, day=0, text="cat dog", spans=trials[0].spans, split="test")
    with pytest.raises(ValueError, match="Test split"):
        DiphoneSpliceBank.fit([tainted_trial], cmap, split="train")

    # Strict refusal when ANY trial contains an excluded hidden word.
    with pytest.raises(ValueError, match="excluded word"):
        DiphoneSpliceBank.fit(trials, cmap, excluded_words={"cat"})
    with pytest.raises(ValueError, match="excluded word"):
        CanonicalPhonemeSynth.fit(trials, cmap, excluded_words={"DOG"})  # case-insensitive normalization

    # Filtering out hidden-word trials allows clean fitting.
    kept_idx, _ = filter_hidden_trials([t.text for t in trials], {"cat", "dog"})
    clean_trials = [trials[i] for i in kept_idx]
    bank = DiphoneSpliceBank.fit(clean_trials, cmap, excluded_words={"cat", "dog"})
    synth = CanonicalPhonemeSynth.fit(clean_trials, cmap, excluded_words={"cat", "dog"})
    assert len(bank.diphones) > 0 and synth.weights.shape[1] == 8


# --------------------------------------------------------------------------- #
# Test 4: Word strata disjoint partition and diphone/triphone coverage
# --------------------------------------------------------------------------- #

def test_word_strata_partition_disjoint_and_coverage() -> None:
    # Verify word_diphones_triphones with and without boundaries.
    dp, tp = word_diphones_triphones("cat", _word_g2p, include_word_boundaries=False)
    assert dp == [("K", "AE"), ("AE", "T")]
    assert tp == [("K", "AE", "T")]

    dp_b, tp_b = word_diphones_triphones("cat", _word_g2p, include_word_boundaries=True)
    assert dp_b == [("SIL", "K"), ("K", "AE"), ("AE", "T"), ("T", "SIL")]
    assert tp_b == [("SIL", "K", "AE"), ("K", "AE", "T"), ("AE", "T", "SIL")]

    # Train corpus:
    #   "cat" (6x -> seen), "dog" (6x -> seen), "cot" (6x -> seen -> gives (K,AO)),
    #   "bad" (2x -> rare -> gives (AE,D)), "bog" (6x -> seen -> gives (AO,G))
    # Val tokens (5 tokens total):
    #   - "cat"      -> seen (train=6)
    #   - "bad"      -> rare (train=2)
    #   - "novel"    -> OOV [K, AO, G]: diphones (K,AO)=6, (AO,G)=6 -> oov_seen_diphones; triphone (K,AO,G)=0 -> triphone_unseen
    #   - "rareword" -> OOV [K, AE, D]: diphones (K,AE)=6, (AE,D)=2 (<5) -> oov_seen_diphones AND oov_rare_transitions
    #   - "xenon"    -> OOV [Z, EH, N]: diphones (Z,EH)=0, (EH,N)=0 -> oov_unseen_diphones
    train_texts = (
        ["cat"] * 6
        + ["dog"] * 6
        + ["cot"] * 6
        + ["bog"] * 6
        + ["bad"] * 2
    )
    val_texts = ["Cat, bad!", "novel rareword xenon"]

    report = partition_word_strata(
        train_texts,
        val_texts,
        _word_g2p,
        hidden_words={"novel", "cat"},
        rare_diphone_thresh=5,
    )

    counts = report["strata_counts"]
    assert sum(counts.values()) == report["total_val_tokens"] == 5
    assert counts == {
        "seen": 1,
        "rare": 1,
        "oov_seen_diphones": 2,
        "oov_unseen_diphones": 1,
    }
    assert report["total_oov_tokens"] == 3
    assert report["oov_common_diphones_tokens"] == 1      # novel
    assert report["oov_rare_transitions_tokens"] == 2      # rareword (count 2 < 5) + xenon (count 0)
    assert report["oov_triphone_covered_tokens"] == 0
    assert report["oov_triphone_unseen_tokens"] == 3
    assert report["hidden_tokens"] == 2                    # cat + novel
    # OOV diphones: novel (2/2 covered), rareword (2/2 covered), xenon (0/2 covered) -> 4/6 = 2/3
    assert np.isclose(report["pooled_oov_diphone_coverage"], 4.0 / 6.0)
    assert np.isclose(report["pooled_oov_triphone_coverage"], 0.0)


# --------------------------------------------------------------------------- #
# Test 5: Diphone splice synthesis, join-cost selection, and CTC span extraction
# --------------------------------------------------------------------------- #

def test_diphone_splice_synthesis_and_join_selection() -> None:
    # Verify CTC span extraction from both 1D frame IDs and 2D forced-alignment log-probs.
    id_to_phone = ["BLANK", "K", "AE", "T", "SIL"]
    frame_ids = np.array([0, 1, 1, 1, 2, 2, 0, 3, 3, 3, 0])
    spans_1d = extract_phoneme_spans_from_ctc(frame_ids, None, id_to_phone)
    assert spans_1d == [PhonemeSpan("K", 1, 4), PhonemeSpan("AE", 4, 6), PhonemeSpan("T", 7, 10)]

    logp = np.full((12, 5), -5.0)
    logp[0:4, 1] = 0.0
    logp[4:8, 2] = 0.0
    logp[8:12, 3] = 0.0
    spans_2d = extract_phoneme_spans_from_ctc(logp, [1, 2, 3], id_to_phone)
    assert [s.phone for s in spans_2d] == ["K", "AE", "T"]
    assert spans_2d[0].start == 0 and spans_2d[-1].end == 12

    # Build a synthetic multi-day bank and synthesize an unseen word "novel" ([K, AO, G])
    # from seen diphones (K, AO) from "cot" and (AO, G) from "bog".
    trials, _, _ = _make_synthetic_dataset(n_channels=10, days=(0, 1), n_repeats_per_phrase=2, seed=21)
    cmap = DayCanonicalMap.fit(trials)
    bank = DiphoneSpliceBank.fit(trials, cmap, pca_dim=6, min_span_bins=2)

    rng = np.random.default_rng(5)
    spikes_pooled, spans_pooled = bank.synthesize(["K", "AO", "G"], target_day=1, rng=rng, same_day_only=False)
    assert spikes_pooled.shape[1] == 10 and len(spikes_pooled) > 0
    assert [s.phone for s in spans_pooled] == ["K", "AO", "G"]
    assert spans_pooled[0].start == 0 and spans_pooled[-1].end == len(spikes_pooled)

    spikes_same, spans_same = bank.synthesize(["K", "AO", "G"], target_day=0, rng=rng, same_day_only=True)
    assert spikes_same.shape[1] == 10 and [s.phone for s in spans_same] == ["K", "AO", "G"]

    # Explicit join-cost test: craft two donors for (A, B) and two for (B, C) where
    # donor 0 of (A, B) matches donor 0 of (B, C) closely (+4), while donor 1 sits far away (-4 vs -0.5).
    c_dim = 4
    join_trials = [
        NeuralTrial(
            spikes=np.concatenate([np.full((6, c_dim), 4.0), np.full((6, c_dim), 4.0)], axis=0).astype(np.float32),
            day=0,
            text="ab",
            spans=(PhonemeSpan("A", 0, 6), PhonemeSpan("B", 6, 12)),
        ),
        NeuralTrial(
            spikes=np.concatenate([np.full((6, c_dim), -4.0), np.full((6, c_dim), -4.0)], axis=0).astype(np.float32),
            day=0,
            text="ab",
            spans=(PhonemeSpan("A", 0, 6), PhonemeSpan("B", 6, 12)),
        ),
        NeuralTrial(
            spikes=np.concatenate([np.full((6, c_dim), 4.0), np.full((6, c_dim), 4.0)], axis=0).astype(np.float32),
            day=0,
            text="bc",
            spans=(PhonemeSpan("B", 0, 6), PhonemeSpan("C", 6, 12)),
        ),
        NeuralTrial(
            spikes=np.concatenate([np.full((6, c_dim), -0.5), np.full((6, c_dim), -0.5)], axis=0).astype(np.float32),
            day=0,
            text="bc",
            spans=(PhonemeSpan("B", 0, 6), PhonemeSpan("C", 6, 12)),
        ),
    ]
    join_cmap = DayCanonicalMap.fit(join_trials)
    join_bank = DiphoneSpliceBank.fit(join_trials, join_cmap, pca_dim=4, min_span_bins=2)
    # For ("A", "B") -> ("B", "C"), the (+4, +4) pair has exact 0 join distance, whereas (-4) -> (-0.5) has >0.
    sp_join, _ = join_bank.synthesize(["A", "B", "C"], target_day=0, rng=np.random.default_rng(0), fade_bins=2)
    # The synthesized trajectory should stay near +4 (the zero-join-cost chain).
    assert float(np.mean(sp_join)) > 2.5


# --------------------------------------------------------------------------- #
# Test 6: CanonicalPhonemeSynth repeat-noise separation, hybrid mode & scoring
# --------------------------------------------------------------------------- #

def test_canonical_phoneme_synth_repeat_noise_and_scoring() -> None:
    # Inject strong unmodeled word-specific signal s (scale=3.0) on top of moderate noise (sd=0.35).
    trials, _, _ = _make_synthetic_dataset(
        n_channels=10,
        days=(0, 1),
        n_repeats_per_phrase=4,
        seed=31,
        word_specific_signal_scale=3.0,
        noise_sd=0.35,
        ar_rho=0.6,
    )
    cmap = DayCanonicalMap.fit(trials)
    synth = CanonicalPhonemeSynth.fit(trials, cmap, ridge_alpha=5.0, n_phase_bins=3, noise_rank=4, ar_order=1)

    assert synth.noise_source == "same_word_same_day_repeats"
    assert synth.n_repeat_pairs > 0

    # Verify repeat-noise variance stays close to true Cov(n) (<< inflated residual variance that includes s^2 ~ 9).
    cov_est = synth.noise_factor @ synth.noise_factor.T + np.diag(synth.noise_diag)
    est_noise_var = float(np.mean(np.diag(cov_est)))
    # In canonical space (z-scored by total std ~ sqrt(1.4^2 + 3^2 + 0.35^2) ~ 3.3), noise var is ~ (0.35/3.3)^2 ~ 0.011,
    # whereas unmodeled s^2/total_var is ~ 0.8. Repeat estimator must stay well below 0.15!
    assert est_noise_var < 0.15, f"Repeat noise variance unexpectedly inflated by unmodeled s: {est_noise_var}"
    assert float(np.mean(synth.ar_coef)) > 0.25

    # Exactness check: Woodbury score_trial_loglik (whiten_ar=False) matches i.i.d. scipy logpdf!
    probe_trial = trials[0]
    probe_phones = [s.phone for s in probe_trial.spans]
    ll_woodbury_iid = synth.score_trial_loglik(
        probe_trial.spikes, probe_trial.day, probe_phones, spans=probe_trial.spans, whiten_ar=False
    )
    x_can = cmap.to_canonical(probe_trial.spikes, probe_trial.day).astype(np.float64)
    mu_can = synth.predict_mean(probe_trial.spans, n_bins=len(x_can))
    ll_scipy = float(np.sum(multivariate_normal.logpdf(x_can - mu_can, mean=np.zeros(10), cov=cov_est)))
    assert np.isclose(ll_woodbury_iid, ll_scipy, rtol=1e-9, atol=1e-7)

    # Held-out encoding log-likelihood: true phoneme sequence beats wrong phoneme sequence.
    clean_trials, _, _ = _make_synthetic_dataset(
        n_channels=10,
        days=(0, 1),
        n_repeats_per_phrase=4,
        seed=41,
        word_specific_signal_scale=0.0,
        noise_sd=0.30,
        ar_rho=0.4,
    )
    train_subset = [t for i, t in enumerate(clean_trials) if i % 4 != 0]
    heldout_subset = [t for i, t in enumerate(clean_trials) if i % 4 == 0]
    cmap2 = DayCanonicalMap.fit(train_subset, rotation_mode="span_procrustes")
    synth2 = CanonicalPhonemeSynth.fit(
        train_subset, cmap2, ridge_alpha=2.0, noise_rank=4, store_donor_residuals=True
    )

    true_wins = 0
    for tr in heldout_subset:
        true_phones = [s.phone for s in tr.spans]
        wrong_phones = list(reversed(true_phones))
        if wrong_phones == true_phones:
            wrong_phones = ["SIL" if p != "SIL" else "K" for p in true_phones]
        ll_true = synth2.score_trial_loglik(tr.spikes, tr.day, true_phones)
        ll_wrong = synth2.score_trial_loglik(tr.spikes, tr.day, wrong_phones)
        if ll_true > ll_wrong:
            true_wins += 1
    assert true_wins == len(heldout_subset)

    # Exercise all 3 synthesis modes including matched_donor hybrid mode.
    rng = np.random.default_rng(77)
    for mode in ("mean_only", "repeat_ar", "matched_donor"):
        sp_out, spans_out = synth2.synthesize(["K", "AO", "G"], target_day=1, rng=rng, noise_mode=mode)
        assert sp_out.dtype == np.float32 and sp_out.shape[1] == 10 and len(sp_out) > 0
        assert [s.phone for s in spans_out] == ["K", "AO", "G"]


# --------------------------------------------------------------------------- #
# Test 7: Corpus builder orthogonality, deranged control & bit-exact bank I/O
# --------------------------------------------------------------------------- #

def test_corpus_builder_orthogonality_deranged_and_roundtrip_io(tmp_path) -> None:
    trials, _, _ = _make_synthetic_dataset(n_channels=8, days=(0, 1), n_repeats_per_phrase=2, seed=55)
    cmap = DayCanonicalMap.fit(trials)
    bank = DiphoneSpliceBank.fit(trials, cmap, pca_dim=4)
    synth = CanonicalPhonemeSynth.fit(trials, cmap, noise_rank=3)

    seen_texts = ["cat dog", "bat bog", "cab dot", "tab got", "cot bad", "tag bag"]
    forbidden_eval = ["the novel dog jumped over the bad cot"]
    target_texts = [
        "the novel dog jumped over the bad cot",  # exact forbidden prompt -> must be filtered out!
        "novel cat",
        "rareword dog",
        "novel bag",
        "rareword tag",
        "novel cot",
        "rareword cab",
    ]
    hidden_words = ["novel", "rareword"]

    # 1. Balanced 50/50 seen/target across splice, generator, generator_hybrid.
    for arm in ("splice", "generator", "generator_hybrid"):
        builder = SyntheticCorpusBuilder(
            arm=arm,
            g2p_fn=_sent_g2p,
            splice_bank=bank,
            generator=synth,
            seen_fraction=0.5,
            seed=101,
        )
        recs, meta = builder.build(
            seen_texts,
            target_texts,
            forbidden_eval_texts=forbidden_eval,
            days=[0, 1],
            n_total=12,
            hidden_words=hidden_words,
        )
        assert len(recs) == 12
        assert meta["n_seen"] == 6 and meta["n_target"] == 6
        assert np.isclose(meta["actual_seen_fraction"], 0.5)
        assert meta["n_target_after_decontam"] == len(target_texts) - 1
        assert sum(1 for r in recs if r.domain == "seen") == 6
        assert sum(1 for r in recs if r.domain == "target") == 6
        assert all(r.text == r.spike_source_text for r in recs)
        assert all(normalize(r.text) != normalize(forbidden_eval[0]) for r in recs)

    # 2. Deranged control: every record's spike_source_text strictly differs from its label text,
    #    and bit-for-bit .npz round-trip preserves spikes, spans, and provenance.
    deranged_builder = SyntheticCorpusBuilder(
        arm="deranged",
        g2p_fn=_sent_g2p,
        splice_bank=bank,
        generator=synth,
        seen_fraction=0.5,
        seed=202,
    )
    d_recs, d_meta = deranged_builder.build(
        seen_texts,
        target_texts,
        forbidden_eval_texts=forbidden_eval,
        days=[0, 1],
        n_total=12,
        hidden_words=hidden_words,
    )
    assert len(d_recs) == 12
    assert d_meta["arm"] == "deranged"
    assert len(d_meta["hidden_words_sha256"]) == 64
    for rec in d_recs:
        assert normalize(rec.text) != normalize(rec.spike_source_text)

    out_path = save_synthetic_bank(tmp_path / "deranged_bank.npz", d_recs, d_meta)
    loaded_recs, loaded_meta = load_synthetic_bank(out_path)
    assert loaded_meta == d_meta
    assert len(loaded_recs) == len(d_recs)
    for orig, back in zip(d_recs, loaded_recs, strict=True):
        assert np.array_equal(orig.spikes, back.spikes)  # bit-for-bit float32 equality
        assert orig.day == back.day
        assert orig.text == back.text
        assert orig.spike_source_text == back.spike_source_text
        assert orig.domain == back.domain
        assert orig.phones == back.phones
        assert np.array_equal(orig.phone_ids, back.phone_ids)
        assert orig.spans == back.spans

    # Verify test split is strictly refused by builder.
    with pytest.raises(ValueError, match="Test split"):
        deranged_builder.build(
            seen_texts,
            target_texts,
            forbidden_eval_texts=forbidden_eval,
            days=[0],
            n_total=4,
            split="test",
        )


# --------------------------------------------------------------------------- #
# Test 8 (C1): DayCanonicalMap identity & rank-deficient Procrustes
# --------------------------------------------------------------------------- #

def test_day_canonical_map_identity_and_rank_deficient_procrustes(tmp_path) -> None:
    rng = np.random.default_rng(2026)
    n_phones = 40
    n_ch = 128
    k_active = 20

    # Construct 40 centered phoneme centroids with orthonormal columns inside a 20D active subspace
    # of a 128-channel Utah array (89+ nullspace dimensions -> strictly rank-deficient).
    raw_c = rng.standard_normal((n_phones, k_active))
    raw_c -= raw_c.mean(axis=0, keepdims=True)
    q_c, _ = np.linalg.qr(raw_c)  # [40, 20], q_c^T q_c = I_20
    # Scale so each active column has exact variance 1.0 across the 40 phones.
    centroids_20 = q_c * np.sqrt(float(n_phones))

    # Build day-0 trials: each phone has 2 frames with +/-1 on the 108 nullspace channels so
    # every channel has exact mean 0 and exact std 1, while phoneme centroids are 0 on 20..127.
    def _build_day_trials(day_id: int, mat_20: np.ndarray) -> list[NeuralTrial]:
        out: list[NeuralTrial] = []
        for p_idx in range(n_phones):
            x = np.zeros((2, n_ch), dtype=np.float32)
            x[:, :k_active] = mat_20[p_idx][None, :]
            x[0, k_active:] = 1.0
            x[1, k_active:] = -1.0
            out.append(
                NeuralTrial(
                    spikes=x,
                    day=day_id,
                    text=f"p{p_idx}",
                    spans=(PhonemeSpan(f"P{p_idx}", 0, 2),),
                )
            )
        return out

    # 1. Identical source & target (40x128 centered): R must equal I under all modes!
    identical_trials = _build_day_trials(0, centroids_20) + _build_day_trials(1, centroids_20)
    for mode, expected_stored in (
        ("identity", "identity"),
        ("shrunk_procrustes", "shrunk_procrustes"),
        ("procrustes", "shrunk_procrustes"),
        ("span_procrustes", "span_procrustes"),
    ):
        cmap = DayCanonicalMap.fit(
            identical_trials,
            groups=[list(range(n_ch))],
            ref_day=0,
            rotation_mode=mode,
        )
        assert cmap.rotation_mode == expected_stored
        r1 = cmap.block_rotations(1)[0]
        assert np.linalg.norm(r1 - np.eye(n_ch), ord="fro") < 1e-6, (
            f"Mode {mode} rotated identical 40x128 centroids: ||R - I||_F = {np.linalg.norm(r1 - np.eye(n_ch))}"
        )
        assert np.isclose(scipy_det(r1), 1.0, atol=1e-9)

        # Verify .npz save/load records and validates rotation_mode.
        p = cmap.save(tmp_path / f"cmap_{mode}.npz")
        loaded = DayCanonicalMap.load(p)
        assert loaded.rotation_mode == expected_stored
        assert np.allclose(loaded.block_rotations(1)[0], r1, atol=1e-12)

    # Verify corrupted/missing rotation_mode in .npz is rejected on load.
    bad_path = tmp_path / "bad_cmap.npz"
    good_path = tmp_path / "cmap_identity.npz"
    with np.load(good_path, allow_pickle=False) as z:
        payload = {k: z[k] for k in z.files}
    meta = {**__import__("json").loads(str(payload["meta_json"])), "rotation_mode": "invalid_mode"}
    payload["meta_json"] = np.asarray(__import__("json").dumps(meta))
    np.savez_compressed(bad_path, **payload)
    with pytest.raises(ValueError, match="rotation_mode"):
        DayCanonicalMap.load(bad_path)

    # 2. Planted SO(20) rotation inside the rank-deficient 40x128 array:
    #    span_procrustes must recover R_true accurately on the 20D active span
    #    while leaving the 108D orthogonal complement strictly identity!
    r_sub_true = _random_so(k_active, rng)
    centroids_20_rot = centroids_20 @ r_sub_true.T  # so src @ r_sub_true == tgt
    planted_trials = _build_day_trials(0, centroids_20) + _build_day_trials(1, centroids_20_rot)

    cmap_span = DayCanonicalMap.fit(
        planted_trials,
        groups=[list(range(n_ch))],
        ref_day=0,
        rotation_mode="span_procrustes",
    )
    r_est = cmap_span.block_rotations(1)[0]
    assert np.allclose(r_est.T @ r_est, np.eye(n_ch), atol=1e-10)
    assert np.isclose(scipy_det(r_est), 1.0, atol=1e-10)
    # Active 20D span recovers planted rotation accurately.
    assert np.linalg.norm(r_est[:k_active, :k_active] - r_sub_true, ord="fro") < 1e-6
    # Orthogonal 108D complement is strictly identity (zero nullspace scrambling).
    assert np.linalg.norm(r_est[k_active:, k_active:] - np.eye(n_ch - k_active), ord="fro") < 1e-10
    assert np.linalg.norm(r_est[:k_active, k_active:], ord="fro") < 1e-10
    assert np.linalg.norm(r_est[k_active:, :k_active], ord="fro") < 1e-10


# --------------------------------------------------------------------------- #
# Test 9 (I2 + C3 + M1): DiphoneSpliceBank <BOS>/<EOS> isolation & reservoir cap
# --------------------------------------------------------------------------- #

def test_diphone_bank_bos_eos_isolated_from_internal_sil() -> None:
    c_dim = 6
    # Single-word trials with NO internal SIL: boundary half-phones must go to <BOS>/<EOS>, never SIL.
    single_word_trials = [
        NeuralTrial(
            spikes=np.concatenate(
                [np.full((6, c_dim), 10.0), np.full((6, c_dim), 0.0), np.full((6, c_dim), -10.0)],
                axis=0,
            ).astype(np.float32),
            day=0,
            text="cat",
            spans=(PhonemeSpan("K", 0, 6), PhonemeSpan("AE", 6, 12), PhonemeSpan("T", 12, 18)),
        )
        for _ in range(10)
    ]
    cmap_single = DayCanonicalMap.fit(single_word_trials)
    bank_single = DiphoneSpliceBank.fit(
        single_word_trials, cmap_single, pca_dim=4, min_span_bins=2, max_units_per_key=4, seed=7
    )
    assert (BOS_TOKEN, "K") in bank_single.diphones
    assert ("T", EOS_TOKEN) in bank_single.diphones
    assert ("SIL", "K") not in bank_single.diphones
    assert ("T", "SIL") not in bank_single.diphones
    # Reservoir cap strictly enforced & stored as float32.
    for units in list(bank_single.diphones.values()) + list(bank_single.monophones.values()):
        assert len(units) <= 4
        assert all(u.spikes.dtype == np.float32 for u in units)

    # Multi-word trials with BOTH trial edges (±10) and internal word-boundary SIL (~+1):
    # verify <BOS>/<EOS> units never bleed into internal ("SIL", "K") or ("T", "SIL") buckets.
    multi_word_trials = [
        NeuralTrial(
            spikes=np.concatenate(
                [
                    np.full((6, c_dim), 10.0),   # trial-initial K
                    np.full((6, c_dim), 0.0),    # AE
                    np.full((6, c_dim), 1.0),    # word-final T before internal SIL
                    np.full((6, c_dim), 1.0),    # internal SIL
                    np.full((6, c_dim), 1.0),    # word-initial K after internal SIL
                    np.full((6, c_dim), 0.0),    # AE
                    np.full((6, c_dim), -10.0),  # trial-final T
                ],
                axis=0,
            ).astype(np.float32),
            day=0,
            text="cat cat",
            spans=(
                PhonemeSpan("K", 0, 6),
                PhonemeSpan("AE", 6, 12),
                PhonemeSpan("T", 12, 18),
                PhonemeSpan("SIL", 18, 24),
                PhonemeSpan("K", 24, 30),
                PhonemeSpan("AE", 30, 36),
                PhonemeSpan("T", 36, 42),
            ),
        )
        for _ in range(4)
    ]
    cmap_multi = DayCanonicalMap.fit(multi_word_trials)
    bank_multi = DiphoneSpliceBank.fit(multi_word_trials, cmap_multi, pca_dim=4, min_span_bins=2)

    bos_k = bank_multi.diphones[(BOS_TOKEN, "K")]
    sil_k = bank_multi.diphones[("SIL", "K")]
    t_eos = bank_multi.diphones[("T", EOS_TOKEN)]
    t_sil = bank_multi.diphones[("T", "SIL")]

    # In day space, <BOS>->K is at +10 whereas internal SIL->K is at +1; T-><EOS> is at -10 vs T->SIL at +1.
    bos_k_day = np.mean([cmap_multi.from_canonical(u.spikes, 0).mean() for u in bos_k])
    sil_k_day = np.mean([cmap_multi.from_canonical(u.spikes, 0).mean() for u in sil_k])
    t_eos_day = np.mean([cmap_multi.from_canonical(u.spikes, 0).mean() for u in t_eos])
    t_sil_day = np.mean([cmap_multi.from_canonical(u.spikes, 0).mean() for u in t_sil])

    assert np.isclose(bos_k_day, 10.0, atol=1e-4)
    assert np.isclose(sil_k_day, 1.0, atol=1e-4)
    assert np.isclose(t_eos_day, -10.0, atol=1e-4)
    assert np.isclose(t_sil_day, 1.0, atol=1e-4)

    # Synthesizing ["K", "AE", "T", "SIL", "K", "AE", "T"] must keep +10 at start, +1 at internal SIL, -10 at end.
    sp_syn, spans_syn = bank_multi.synthesize(
        ["K", "AE", "T", "SIL", "K", "AE", "T"], target_day=0, rng=np.random.default_rng(0), fade_bins=1
    )
    assert [s.phone for s in spans_syn] == ["K", "AE", "T", "SIL", "K", "AE", "T"]
    assert float(sp_syn[0].mean()) > 8.0
    assert float(sp_syn[-1].mean()) < -8.0
    sil_span = spans_syn[3]
    assert abs(float(sp_syn[sil_span.start:sil_span.end].mean()) - 1.0) < 0.5


# --------------------------------------------------------------------------- #
# Test 10 (I4 + I5): AR(1) noise preserves full cross-channel covariance & min_repeat_frames
# --------------------------------------------------------------------------- #

def test_ar1_noise_preserves_full_cross_channel_covariance() -> None:
    rng = np.random.default_rng(303)
    c_dim = 8
    trials, _, _ = _make_synthetic_dataset(
        n_channels=c_dim,
        days=(0,),
        n_repeats_per_phrase=6,
        seed=303,
        word_specific_signal_scale=0.0,
        noise_sd=0.8,
        ar_rho=0.85,
    )
    cmap = DayCanonicalMap.fit(trials, rotation_mode="identity")
    synth = CanonicalPhonemeSynth.fit(trials, cmap, ridge_alpha=2.0, noise_rank=3, ar_order=1)

    assert synth.noise_source == "same_word_same_day_repeats"
    assert isinstance(synth.ar_rho, float)
    assert synth.ar_rho > 0.65
    assert np.all(synth.ar_coef == synth.ar_rho)

    cov_target = synth.noise_factor @ synth.noise_factor.T + np.diag(synth.noise_diag)
    # Sample many independent AR(1) trajectories and check FULL covariance (diagonal + off-diagonal!).
    chunks = [synth._sample_repeat_ar_noise(200, rng) for _ in range(300)]
    samples = np.concatenate(chunks, axis=0)  # [60000, C]
    cov_emp = (samples.T @ samples) / len(samples)

    diag_err = float(np.max(np.abs(np.diag(cov_emp) - np.diag(cov_target))))
    off_mask = ~np.eye(c_dim, dtype=bool)
    off_err = float(np.max(np.abs(cov_emp[off_mask] - cov_target[off_mask])))
    assert diag_err < 0.03, f"Diagonal covariance mismatch: {diag_err}"
    assert off_err < 0.03, f"Off-diagonal cross-channel covariance shrunk or mismatched: {off_err}"

    # Verify I5 min_repeat_frames fallback when repeat frames < min_repeat_frames.
    few_trials, _, _ = _make_synthetic_dataset(
        n_channels=c_dim,
        days=(0,),
        n_repeats_per_phrase=2,
        seed=304,
        noise_sd=0.5,
        ar_rho=0.5,
    )
    # Only 2 trials from the same phrase -> 1 repeat pair (~36 frames < default max(64, 4*8)=64).
    tiny_subset = few_trials[:2]
    cmap_tiny = DayCanonicalMap.fit(tiny_subset)
    synth_fb = CanonicalPhonemeSynth.fit(tiny_subset, cmap_tiny, ridge_alpha=2.0, noise_rank=2)
    assert synth_fb.noise_source == "fallback_within_phone_insufficient_repeats"
    assert synth_fb.repeat_frames_used < synth_fb.min_repeat_frames


# --------------------------------------------------------------------------- #
# Test 11 (I6): AR(1)-whitened score_trial_loglik, full-frame coverage, no phone drop
# --------------------------------------------------------------------------- #

def test_score_trial_loglik_ar1_whitened_and_full_frame_coverage() -> None:
    trials, _, _ = _make_synthetic_dataset(
        n_channels=6,
        days=(0,),
        n_repeats_per_phrase=4,
        seed=404,
        word_specific_signal_scale=0.0,
        noise_sd=0.45,
        ar_rho=0.75,
    )
    cmap = DayCanonicalMap.fit(trials, rotation_mode="identity")
    synth = CanonicalPhonemeSynth.fit(trials, cmap, ridge_alpha=2.0, noise_rank=2, ar_order=1)
    assert synth.ar_rho > 0.5

    probe = trials[0]
    phones = [s.phone for s in probe.spans]
    x_can = cmap.to_canonical(probe.spikes, probe.day).astype(np.float64)
    mu_can = synth.predict_mean(probe.spans, n_bins=len(x_can))
    resid = x_can - mu_can
    t_len, c_dim = resid.shape
    cov_n = synth.noise_factor @ synth.noise_factor.T + np.diag(synth.noise_diag)

    # 1. whiten_ar=False matches exact i.i.d. scipy logpdf.
    ll_iid = synth.score_trial_loglik(probe.spikes, probe.day, phones, spans=probe.spans, whiten_ar=False)
    ll_scipy_iid = float(np.sum(multivariate_normal.logpdf(resid, mean=np.zeros(c_dim), cov=cov_n)))
    assert np.isclose(ll_iid, ll_scipy_iid, rtol=1e-9, atol=1e-7)

    # 2. whiten_ar=True matches exact joint AR(1) Gaussian log-density over all T*C variables!
    idx = np.arange(t_len)
    time_corr = synth.ar_rho ** np.abs(idx[:, None] - idx[None, :])
    cov_joint = np.kron(time_corr, cov_n)
    ll_ar_exact = float(
        multivariate_normal.logpdf(resid.reshape(-1), mean=np.zeros(t_len * c_dim), cov=cov_joint)
    )
    ll_ar = synth.score_trial_loglik(probe.spikes, probe.day, phones, spans=probe.spans, whiten_ar=True)
    assert np.isclose(ll_ar, ll_ar_exact, rtol=1e-9, atol=1e-7)
    assert not np.isclose(ll_ar, ll_iid, rtol=1e-2)

    # 3. Full-frame coverage: partial spans still score EVERY frame 0..T-1 (uncovered frames under SIL background).
    partial_spans = [PhonemeSpan("K", 6, 12), PhonemeSpan("AE", 12, 18)]
    ll_partial = synth.score_trial_loglik(probe.spikes, probe.day, ["K", "AE"], spans=partial_spans, whiten_ar=False)
    mu_partial = synth.predict_mean(partial_spans, n_bins=t_len)
    ll_partial_scipy = float(
        np.sum(multivariate_normal.logpdf(x_can - mu_partial, mean=np.zeros(c_dim), cov=cov_n))
    )
    assert np.isclose(ll_partial, ll_partial_scipy, rtol=1e-9, atol=1e-7)

    # Perturbing uncovered leading/trailing frames MUST change the log-likelihood.
    perturbed = probe.spikes.copy()
    perturbed[0] += 5.0
    perturbed[-1] -= 5.0
    ll_partial_pert = synth.score_trial_loglik(perturbed, probe.day, ["K", "AE"], spans=partial_spans, whiten_ar=False)
    assert ll_partial_pert != ll_partial

    # 4. Short trial (T < len(phones)): trailing phones are NEVER dropped!
    short_spikes = probe.spikes[:3]
    ll_short_a = synth.score_trial_loglik(short_spikes, probe.day, ["K", "AE", "T", "D", "AO", "G"])
    ll_short_b = synth.score_trial_loglik(short_spikes, probe.day, ["K", "AE", "T", "B", "AE", "D"])
    assert not np.isclose(ll_short_a, ll_short_b, rtol=1e-6, atol=1e-6)

    # 5. align_mode="rate_search" finds >= proportional log-likelihood and handles padded SIL cleanly.
    ll_prop = synth.score_trial_loglik(probe.spikes, probe.day, phones, align_mode="proportional")
    ll_rate = synth.score_trial_loglik(probe.spikes, probe.day, phones, align_mode="rate_search")
    assert ll_rate >= ll_prop - 1e-12


# --------------------------------------------------------------------------- #
# Test 12 (I7): Crossfade nonzero mean & short segment + crop/reflect donor residuals
# --------------------------------------------------------------------------- #

def test_crossfade_nonzero_mean_and_short_segment() -> None:
    rng = np.random.default_rng(505)
    n_channels = 20000

    # 1. Nonzero-mean segments with DEFAULT estimate_mean="non_overlap":
    #    no sqrt(2) midpoint bump and unit residual variance preserved!
    seg_a = rng.standard_normal((12, n_channels)) + 5.0
    seg_b = rng.standard_normal((12, n_channels)) + 5.0
    out = variance_preserving_crossfade(seg_a, seg_b, fade_bins=5, ramp="cosine")
    mid = out[12 - 5 + 2]
    assert np.isclose(float(np.mean(mid)), 5.0, atol=0.05), f"Mean bumped at midpoint: {np.mean(mid)}"
    assert np.isclose(float(np.var(mid)), 1.0, atol=0.05), f"Variance distorted at midpoint: {np.var(mid)}"

    # 2. Short segment where fade_bins >= seg_len: falls back to segment mean (NOT zero!).
    short_a = rng.standard_normal((4, n_channels)) + 4.0
    short_b = rng.standard_normal((4, n_channels)) + 2.0
    out_short = variance_preserving_crossfade(short_a, short_b, fade_bins=6, ramp="linear")
    assert out_short.shape == (4, n_channels)
    # With fade_bins clamped to 4, u = [0.2, 0.4, 0.6, 0.8], alpha = [0.8, 0.6, 0.4, 0.2]:
    # expected means are 0.8*4 + 0.2*2 = 3.6, 3.2, 2.8, 2.4 (NOT multiplied by sqrt(2)!).
    expected_means = np.array([3.6, 3.2, 2.8, 2.4])
    actual_means = out_short.mean(axis=1)
    assert np.allclose(actual_means, expected_means, atol=0.05), (
        f"Short-segment crossfade means {actual_means} != expected {expected_means}"
    )
    # Variance stays close to unit (theoretical 1 - 1/(2*4) = 0.875 for L=4).
    actual_vars = out_short.var(axis=1)
    assert np.all((actual_vars > 0.75) & (actual_vars < 1.15)), f"Unexpected short-segment vars: {actual_vars}"

    # 3. CanonicalPhonemeSynth matched_donor mode with store_donor_residuals=True uses crop/reflect (no linear interp).
    trials, _, _ = _make_synthetic_dataset(n_channels=8, days=(0,), n_repeats_per_phrase=3, seed=506)
    cmap = DayCanonicalMap.fit(trials)
    synth = CanonicalPhonemeSynth.fit(
        trials, cmap, noise_rank=2, store_donor_residuals=True, max_donor_residuals_per_key=4
    )
    for res_list in list(synth.donor_residuals.values()) + list(synth.mono_residuals.values()):
        assert len(res_list) <= 4
        assert all(r.dtype == np.float32 for r in res_list)
    # Test both cropping (short requested durations) and reflection-tiling (long requested durations).
    sp_short, _ = synth.synthesize(["K", "AO", "G"], target_day=0, rng=rng, noise_mode="matched_donor", durations=[2, 2, 2])
    sp_long, _ = synth.synthesize(["K", "AO", "G"], target_day=0, rng=rng, noise_mode="matched_donor", durations=[25, 25, 25])
    assert sp_short.shape == (6, 8) and sp_short.dtype == np.float32 and np.isfinite(sp_short).all()
    assert sp_long.shape == (75, 8) and sp_long.dtype == np.float32 and np.isfinite(sp_long).all()


# --------------------------------------------------------------------------- #
# Test 13 (I11 + I18 + M2 + M6): Homophone filtering, proportional day sampling, strata args
# --------------------------------------------------------------------------- #

def test_homophone_filtering_and_proportional_day_sampling() -> None:
    homo_lex = {
        **_LEXICON,
        "write": ["R", "AY", "T"],
        "right": ["R", "AY", "T"],
        "knight": ["N", "AY", "T"],
        "night": ["N", "AY", "T"],
    }

    def _homo_g2p(word: str) -> list[str]:
        return list(homo_lex.get(normalize(word), ["K", "AE", "T"]))

    train_texts = (
        ["the write and the cat"] * 8
        + ["the right and the dog"] * 8
        + ["the zebra and the bat"] * 8
    )
    val_texts = ["write a cat", "right the dog", "see the zebra"]

    # Without g2p_word_fn, homophones are eligible; with g2p_word_fn, BOTH write & right are excluded.
    hidden_no_g2p = select_hidden_words(train_texts, val_texts, min_train_count=5, max_train_count=20, seed=42)
    assert "write" in hidden_no_g2p and "right" in hidden_no_g2p

    hidden_g2p = select_hidden_words(
        train_texts, val_texts, min_train_count=5, max_train_count=20, seed=42, g2p_word_fn=_homo_g2p
    )
    assert "write" not in hidden_g2p and "right" not in hidden_g2p
    assert set(hidden_g2p) == {"cat", "dog", "zebra"}

    # expand_homophones and hidden_phone_string_leakage_report catch pronunciation collisions cleanly.
    expanded = expand_homophones(["write"], ["write", "right", "cat", "dog"], _homo_g2p)
    assert expanded == ["right", "write"]

    kept_idx, _ = filter_hidden_trials(train_texts, {"write"})
    kept_texts = [train_texts[i] for i in kept_idx]
    leak_rep = hidden_phone_string_leakage_report(["write"], kept_texts, _homo_g2p)
    assert leak_rep["has_phone_string_leakage"] is True
    assert leak_rep["leaked_homophones"] == {"write": ["right"]}

    kept_idx_clean, _ = filter_hidden_trials(train_texts, expanded)
    clean_rep = hidden_phone_string_leakage_report(expanded, [train_texts[i] for i in kept_idx_clean], _homo_g2p)
    assert clean_rep["has_phone_string_leakage"] is False

    # M6: explicit seen_min_count and rare_max_count in partition_word_strata.
    strata_rep = partition_word_strata(
        train_texts, val_texts, _homo_g2p, seen_min_count=10, rare_max_count=9
    )
    assert strata_rep["seen_min_count"] == 10
    assert strata_rep["rare_max_count"] == 9
    assert strata_rep["strata_counts"]["rare"] > 0  # count=8 words now classified as rare!

    # I18: SyntheticCorpusBuilder samples target_day proportionally to real per-day training trial counts.
    trials_d0, _, _ = _make_synthetic_dataset(n_channels=8, days=(0,), n_repeats_per_phrase=9, seed=601)
    trials_d1, _, _ = _make_synthetic_dataset(n_channels=8, days=(1,), n_repeats_per_phrase=1, seed=602)
    skewed_trials = trials_d0 + trials_d1  # 72 trials on day 0 (90%), 8 trials on day 1 (10%)

    cmap = DayCanonicalMap.fit(skewed_trials)
    synth = CanonicalPhonemeSynth.fit(skewed_trials, cmap, noise_rank=2)
    assert cmap.day_trial_counts == {0: 72, 1: 8}
    assert synth.day_trial_counts == {0: 72, 1: 8}

    seen_pool = ["cat dog", "bat bog", "cab dot", "tab got"]
    target_pool = ["novel cat", "rareword dog", "novel bag", "rareword tag"]
    builder = SyntheticCorpusBuilder(
        arm="generator",
        g2p_fn=_sent_g2p,
        generator=synth,
        seen_fraction=0.5,
        seed=707,
    )
    recs, meta = builder.build(
        seen_pool,
        target_pool,
        forbidden_eval_texts=["the forbidden validation sentence"],
        days=[0, 1],
        n_total=400,
    )
    frac_d0 = sum(1 for r in recs if r.day == 0) / len(recs)
    assert np.isclose(meta["day_sampling_probs"]["0"], 0.9, atol=1e-9)
    assert np.isclose(meta["day_sampling_probs"]["1"], 0.1, atol=1e-9)
    assert 0.84 < frac_d0 < 0.96, f"Expected ~0.90 day-0 sampling, got {frac_d0}"

    # Explicit day_weights override works too.
    recs_ov, meta_ov = builder.build(
        seen_pool,
        target_pool,
        forbidden_eval_texts=["the forbidden validation sentence"],
        days=[0, 1],
        n_total=400,
        day_weights={0: 0.2, 1: 0.8},
    )
    frac_d1_ov = sum(1 for r in recs_ov if r.day == 1) / len(recs_ov)
    assert np.isclose(meta_ov["day_sampling_probs"]["1"], 0.8, atol=1e-9)
    assert 0.72 < frac_d1_ov < 0.88, f"Expected ~0.80 day-1 sampling, got {frac_d1_ov}"

    # M2: deranged_is_permutation recorded in metadata.
    der_builder = SyntheticCorpusBuilder(
        arm="deranged",
        g2p_fn=_sent_g2p,
        generator=synth,
        seen_fraction=0.5,
        seed=708,
    )
    _, der_meta = der_builder.build(
        seen_pool,
        target_pool,
        forbidden_eval_texts=["the forbidden validation sentence"],
        days=[0, 1],
        n_total=12,
    )
    assert isinstance(der_meta["deranged_is_permutation"], bool)
    assert len(der_meta["deranged_actual_lengths"]) == 12


# --------------------------------------------------------------------------- #
# Test 14 (C5): Splice-deranged renders donor spikes strictly on recipient day
# --------------------------------------------------------------------------- #

def test_splice_deranged_renders_on_recipient_day() -> None:
    """C5 regression: donor spikes in arm='deranged', deranged_source='splice' must match rec.day."""
    trials_d0, _, _ = _make_synthetic_dataset(
        n_channels=8,
        days=(0,),
        n_repeats_per_phrase=4,
        seed=801,
        noise_sd=0.2,
    )
    trials_d1, _, _ = _make_synthetic_dataset(
        n_channels=8,
        days=(1,),
        n_repeats_per_phrase=4,
        seed=802,
        noise_sd=0.2,
    )
    # Give day 0 and day 1 wildly separated channel offsets (+50 vs -50) so any day mix-up is unmistakable.
    shifted: list[NeuralTrial] = []
    for tr in trials_d0:
        shifted.append(
            NeuralTrial(spikes=tr.spikes + 50.0, day=0, text=tr.text, spans=tr.spans, split="train")
        )
    for tr in trials_d1:
        shifted.append(
            NeuralTrial(spikes=tr.spikes - 50.0, day=1, text=tr.text, spans=tr.spans, split="train")
        )

    cmap = DayCanonicalMap.fit(shifted, rotation_mode="identity")
    bank = DiphoneSpliceBank.fit(shifted, cmap, pca_dim=4)
    builder = SyntheticCorpusBuilder(
        arm="deranged",
        g2p_fn=_sent_g2p,
        splice_bank=bank,
        deranged_source="splice",
        seen_fraction=0.5,
        seed=803,
    )
    seen_pool = ["cat dog", "bat bog", "cot bad", "dad tag"]
    target_pool = ["cog cad", "tab got", "cad cog", "got tab"]
    recs, _ = builder.build(
        seen_pool,
        target_pool,
        forbidden_eval_texts=["forbidden validation prompt"],
        days=[0, 1],
        n_total=30,
        day_weights={0: 0.5, 1: 0.5},
    )
    assert len(recs) == 30
    assert any(r.day == 0 for r in recs) and any(r.day == 1 for r in recs)
    for r in recs:
        mean_val = float(r.spikes.mean())
        if r.day == 0:
            assert mean_val > 25.0, f"Day-0 splice-deranged record has wrong day coordinates: mean={mean_val}"
        else:
            assert mean_val < -25.0, f"Day-1 splice-deranged record has wrong day coordinates: mean={mean_val}"

