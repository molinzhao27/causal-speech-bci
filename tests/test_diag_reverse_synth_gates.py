"""Fast CPU unit tests for scripts/diag_reverse_synth_gates.py."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pytest
import torch
from transformers import WhisperConfig, WhisperForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import diag_reverse_synth_gates as diag  # noqa: E402
from bit_experiments import causal_fettuccine_whisper as cw  # noqa: E402
from bit_experiments.compositional_synth import NeuralTrial, PhonemeSpan, normalize_words  # noqa: E402
from bit_experiments.textmetrics import normalize  # noqa: E402


@pytest.fixture(autouse=True, scope="module")
def _single_thread_cpu():
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(prev)


# Tiny deterministic word -> ARPAbet lexicon (avoids loading g2p_en in fast CPU tests).
_LEXICON: dict[str, list[str]] = {
    "cat": ["K", "AE", "T"],
    "bat": ["B", "AE", "T"],
    "cab": ["K", "AE", "B"],
    "tab": ["T", "AE", "B"],
    "dog": ["D", "AO", "G"],
    "bog": ["B", "AO", "G"],
    "dot": ["D", "AO", "T"],
    "got": ["G", "AO", "T"],
    "cot": ["K", "AO", "T"],
    "cod": ["K", "AO", "D"],
    "bad": ["B", "AE", "D"],
    "dad": ["D", "AE", "D"],
    "tag": ["T", "AE", "G"],
    "bag": ["B", "AE", "G"],
    "cog": ["K", "AO", "G"],       # OOV word with seen diphones (K,AO), (AO,G)
    "cad": ["K", "AE", "D"],       # OOV word with seen diphones (K,AE), (AE,D)
    "xenon": ["Z", "EH", "N"],     # OOV word with unseen diphones
    "zebra": ["Z", "IY", "B"],     # OOV word with unseen diphones
    "secret": ["S", "IY", "K"],    # Hidden-word test target
    "mango": ["M", "AE", "G"],     # Cross-subject overlap test word
    "quartz": ["K", "W", "T"],     # Cross-subject overlap test word
    "pixel": ["P", "IH", "K"],     # Reverse overlap test word
}


def _word_g2p(word: str) -> list[str]:
    w = normalize(word)
    if w in _LEXICON:
        return list(_LEXICON[w])
    return ["K", "AE", "T"]


def _make_tiny_causal_model(
    *,
    in_channels: int = 32,
    d_model: int = 16,
    encoder_layers: int = 2,
    audio_rehearsal: bool = True,
    aux_phoneme_ctc_weight: float = 0.0,
) -> cw.CausalFettuccineWhisper:
    torch.manual_seed(17)
    cfg = WhisperConfig(
        vocab_size=51865,
        num_mel_bins=80,
        encoder_layers=encoder_layers,
        encoder_attention_heads=2,
        decoder_layers=1,
        decoder_attention_heads=2,
        decoder_ffn_dim=32,
        encoder_ffn_dim=32,
        d_model=d_model,
        max_source_positions=64,
        max_target_positions=32,
        eos_token_id=50257,
        bos_token_id=50258,
        pad_token_id=50257,
        decoder_start_token_id=50258,
    )
    backbone = WhisperForConditionalGeneration(cfg)
    model = cw.CausalFettuccineWhisper(
        backbone,
        widths=(16, 8, 8, 8),
        in_channels=in_channels,
        max_source_positions=64,
        unet_causal_mode="frame_ln_stationary",
        prefix_sink_bins=4,
        audio_rehearsal=audio_rehearsal,
        lora_rank=4,
        lora_dropout=0.0,
        aux_phoneme_ctc_weight=aux_phoneme_ctc_weight,
    )
    model.configure("zero_shot", adapt_augment="off")
    return model.eval()


def _write_synthetic_cache(
    path: Path,
    *,
    dataset: str,
    in_channels: int,
    train_items: list[tuple[int, str, np.ndarray]],
    val_items: list[tuple[int, str, np.ndarray]],
    test_items: list[tuple[int, str, np.ndarray]] | None = None,
) -> Path:
    str_dt = h5py.string_dtype("utf-8")
    with h5py.File(path, "w") as f:
        f.attrs["dataset"] = dataset
        for split_name, items in (
            ("train", train_items),
            ("val", val_items),
            ("test", test_items or [(0, "forbidden test sentence", np.zeros((16, in_channels), dtype=np.float32))]),
        ):
            grp = f.create_group(split_name)
            spikes = np.concatenate([arr.astype(np.float32) for _, _, arr in items], axis=0)
            offsets = np.zeros(len(items) + 1, dtype=np.int64)
            days = np.zeros(len(items), dtype=np.int64)
            blocks = np.zeros(len(items), dtype=np.int64)
            day_strs = []
            sents = []
            for i, (day, text, arr) in enumerate(items):
                offsets[i + 1] = offsets[i] + len(arr)
                days[i] = int(day)
                blocks[i] = i
                day_strs.append(json.dumps([2024, 1, 1 + int(day)]))
                sents.append(text)
            grp.create_dataset("spikes", data=spikes)
            grp.create_dataset("offsets", data=offsets)
            grp.create_dataset("day_idx", data=days)
            grp.create_dataset("block", data=blocks)
            grp.create_dataset("day", data=day_strs, dtype=str_dt)
            grp.create_dataset("sentence", data=sents, dtype=str_dt)
    return path


def _random_so(d: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    q *= np.sign(np.diag(r))[None, :]
    if np.linalg.det(q) < 0:
        q[:, -1] *= -1.0
    return q


def _make_phoneme_coded_trial(
    text: str,
    day: int,
    phone_protos: dict[str, np.ndarray],
    day_rot: np.ndarray,
    rng: np.random.Generator,
    *,
    bins_per_phone: int = 5,
    noise_sd: float = 0.2,
    corrupt_words: set[str] | None = None,
    split: str = "train",
) -> NeuralTrial:
    words = normalize_words(text)
    corrupt = corrupt_words or set()
    c_dim = len(next(iter(phone_protos.values())))
    chunks: list[np.ndarray] = []
    spans: list[PhonemeSpan] = []
    pos = 0

    def _add(p: str, n_bins: int, is_corrupt: bool) -> None:
        nonlocal pos
        if is_corrupt:
            # Replace true phoneme code with wrong orthogonal noise so adapter/probe fails on real OOV.
            base = rng.standard_normal((n_bins, c_dim)) * 1.5
        else:
            proto = phone_protos[p]
            base = np.broadcast_to(proto[None, :], (n_bins, c_dim)) + rng.standard_normal((n_bins, c_dim)) * noise_sd
        chunks.append(base)
        spans.append(PhonemeSpan(p, pos, pos + n_bins))
        pos += n_bins

    _add("SIL", 3, False)
    for w_idx, w in enumerate(words):
        if w_idx > 0:
            _add("SIL", 3, False)
        for p in _word_g2p(w):
            _add(p, bins_per_phone, w in corrupt)
    _add("SIL", 3, False)

    x_can = np.concatenate(chunks, axis=0)
    x_day = (x_can @ day_rot.T).astype(np.float32)
    return NeuralTrial(spikes=x_day, day=day, text=text, spans=tuple(spans), split=split)


# --------------------------------------------------------------------------- #
# 1. stem_gap test
# --------------------------------------------------------------------------- #

def test_stem_gap_detects_double_gelu_floor_and_modality_separation(tmp_path: Path):
    assert diag.sample_encoder_layers(2) == [0, 1, 2]
    assert diag.sample_encoder_layers(12) == [0, 4, 8, 12]

    model = _make_tiny_causal_model(in_channels=32, d_model=16, encoder_layers=2, audio_rehearsal=True)
    # Drive audio_stem conv2 bias into the single-GELU trough around x = -0.75 so S(M)
    # produces values near -0.17, strictly below the double-GELU floor (-0.07354).
    with torch.no_grad():
        model.audio_stem["conv2"].weight.mul_(0.05)
        model.audio_stem["conv2"].bias.fill_(-0.75)

    # Also write an audio rehearsal HDF5 cache matching build_audio_rehearsal_cache.py and load it.
    rng = np.random.default_rng(11)
    mel_path = tmp_path / "audio_rehearsal.h5"
    with h5py.File(mel_path, "w") as f:
        mels_np = [rng.standard_normal((36, 80)).astype(np.float16) for _ in range(6)]
        offsets = np.cumsum([0] + [len(m) for m in mels_np]).astype(np.int64)
        f.create_dataset("log_mel", data=np.concatenate(mels_np, axis=0), dtype="<f2")
        f.create_dataset("offsets", data=offsets, dtype="<i8")
        f.create_dataset("sentence", data=["cat dog"] * len(mels_np), dtype=h5py.string_dtype("utf-8"))
    audio_mels, audio_texts = diag.load_audio_rehearsal_mels(mel_path)
    assert len(audio_mels) == 6 and audio_mels[0].shape == (80, 36) and audio_texts[0] == "cat dog"

    # Neural trials shifted strongly positive so adapter outputs occupy a clearly separated subspace.
    torch.manual_seed(9)
    neural_trials = [torch.randn(18, 32) + 2.5 for _ in range(6)]

    res = diag.run_stem_gap(
        model,
        neural_trials,
        audio_mels,
        batch_size=3,
        n_splits=4,
        seed=42,
    )
    audit = res["layer0_range_audit"]
    assert res["sampled_layers"] == [0, 1, 2]
    assert audit["min_z_neural"] >= diag.DOUBLE_GELU_FLOOR
    assert audit["frac_neural_below_neural_floor"] == 0.0
    assert audit["min_z_audio"] < -0.14
    assert audit["frac_audio_below_neural_floor"] > 0.50

    # Displaced subspaces must yield high cross-validated linear-probe AUROC across layers.
    for layer_key in ("0", "1", "2"):
        assert res["by_layer"][layer_key]["auroc"] > 0.90
        assert res["by_layer"][layer_key]["accuracy"] > 0.85

    # Control: independent samples from the identical distribution -> AUROC near chance (~0.5).
    z_ctrl_n = rng.standard_normal((240, 16))
    z_ctrl_a = rng.standard_normal((240, 16))
    ctrl = diag._fit_modality_linear_probe(z_ctrl_n, z_ctrl_a, n_splits=5, seed=42)
    assert 0.35 <= ctrl["auroc"] <= 0.65

    # Verify phoneme centroid alignment helper recovers exact orthogonal rotation + translation.
    phones = ["AA", "AE", "K", "T", "D", "G", "B", "P"]
    base_c = rng.standard_normal((len(phones), 8))
    rot = _random_so(8, rng)
    shift = np.full((1, 8), 5.0)
    n_frames = np.repeat(base_c, 6, axis=0)
    a_frames = np.repeat(base_c @ rot + shift, 6, axis=0)
    labs = [p for p in phones for _ in range(6)]
    align_stats = diag.compute_phoneme_centroid_alignment(n_frames, labs, a_frames, labs)
    assert align_stats["n_shared_phonemes"] == len(phones)
    assert align_stats["procrustes_mean_cosine"] == pytest.approx(1.0, abs=1e-6)
    assert align_stats["procrustes_so_mean_cosine"] == pytest.approx(1.0, abs=1e-6)
    assert align_stats["raw_mean_cosine"] < 0.85


# --------------------------------------------------------------------------- #
# 2. adapter_ood test
# --------------------------------------------------------------------------- #

def test_adapter_ood_strata_and_clean_render_gate():
    rng = np.random.default_rng(23)
    c_dim = 16
    all_phones = sorted({p for seq in _LEXICON.values() for p in seq} | {"SIL"})
    # Distinct orthogonal-ish prototypes per phoneme in canonical space.
    phone_protos = {p: rng.standard_normal(c_dim) * 2.0 for p in all_phones}
    day_rots = {0: np.eye(c_dim), 1: _random_so(c_dim, rng)}

    # Build /train:
    # - seen (>=5): cat, dog, bat, bog
    # - rare (1..4): tag (2x)
    # - hidden word: "secret" appears in 3 train trials that MUST be excluded before probe/synth fit!
    train_texts = (
        ["cat dog", "bat bog", "cat bog", "bat dog", "cat dog", "bat bog"] * 2
        + ["tag cat", "tag dog"]
        + ["secret cat", "secret dog", "secret bat"]
    )
    train_trials = [
        _make_phoneme_coded_trial(
            txt, day=i % 2, phone_protos=phone_protos, day_rot=day_rots[i % 2],
            rng=rng, noise_sd=0.15, split="train",
        )
        for i, txt in enumerate(train_texts)
    ]

    # Build /val covering all 4 primary strata + hidden:
    # - seen: cat, dog, bat, bog
    # - rare: tag (train_count=2)
    # - oov_seen_diphones: cog (K,AO,G - diphones from cot/bog? Wait: ensure (K,AO) and (AO,G) are in train!)
    # Let's include "cot" 6x in train so (K,AO) is seen, and "bog"/"dog" have (AO,G), and "bad" has (AE,D)!
    for i in range(6):
        train_trials.append(
            _make_phoneme_coded_trial(
                "cot bad", day=i % 2, phone_protos=phone_protos, day_rot=day_rots[i % 2],
                rng=rng, noise_sd=0.15, split="train",
            )
        )

    # Corrupt real val OOV words ("cog", "xenon", "secret") to simulate OOV distortion on real neural trials.
    oov_corrupt = {"cog", "xenon", "secret"}
    val_texts = [
        "cat dog",
        "tag bat",
        "cog cat",       # cog = oov_seen_diphones
        "xenon dog",     # xenon = oov_unseen_diphones
        "secret bog",    # secret = hidden (excluded from train -> also oov_unseen_diphones)
        "cog xenon",
    ]
    val_trials = [
        _make_phoneme_coded_trial(
            txt, day=i % 2, phone_protos=phone_protos, day_rot=day_rots[i % 2],
            rng=rng, noise_sd=0.15, corrupt_words=oov_corrupt, split="val",
        )
        for i, txt in enumerate(val_texts)
    ]

    # Day-canonical linear adapter feature extractor (maps each day's spikes to canonical features).
    def feature_fn(spikes: np.ndarray, day: int) -> np.ndarray:
        return (spikes @ day_rots[day]).astype(np.float32)

    res = diag.run_adapter_ood(
        train_trials,
        val_trials,
        feature_fn=feature_fn,
        g2p_word_fn=_word_g2p,
        excluded_words=["secret"],
        eval_clean_renders=True,
        rotation_mode="span_procrustes",
        seed=42,
    )

    assert res["n_train_trials_excluded_hidden"] == 3
    assert res["n_train_trials_kept"] == len(train_trials) - 3
    sc = res["strata_counts"]
    assert sc["seen"] == 6
    assert sc["rare"] == 1
    assert sc["oov_seen_diphones"] == 2
    assert sc["oov_unseen_diphones"] == 3  # 2x xenon + 1x secret (excluded from train!)

    real = res["real_val"]
    clean = res["clean_renders_val"]
    assert real["hidden"]["n_words"] == 1
    # On real val, seen words decode cleanly while corrupted OOV words fail badly.
    assert real["seen"]["frame_accuracy"] > 0.95
    assert real["seen"]["collapsed_per"] < 0.05
    assert real["oov_seen_diphones"]["collapsed_per"] > 0.50
    assert real["oov_unseen_diphones"]["collapsed_per"] > 0.50

    # On clean compositional renders (mean_only from train-only CanonicalPhonemeSynth),
    # oov_seen_diphones (built purely from seen phonemes/diphones) should decode with near-0 PER!
    assert clean["seen"]["collapsed_per"] < 0.05
    assert clean["oov_seen_diphones"]["collapsed_per"] < 0.05
    assert clean["oov_seen_diphones"]["frame_accuracy"] > 0.95
    assert res["clean_render_gate_summary"]["real_oov_minus_seen_per_pp"] > 40.0

    # Quick smoke check with a real tiny CausalFettuccineWhisper (+ aux phoneme CTC head).
    tiny_model = _make_tiny_causal_model(
        in_channels=16, d_model=16, encoder_layers=2, audio_rehearsal=False, aux_phoneme_ctc_weight=0.1
    )
    res_model = diag.run_adapter_ood(
        train_trials[:10],
        val_trials[:3],
        model=tiny_model,
        g2p_word_fn=_word_g2p,
        excluded_words=["secret"],
        batch_size=3,
        seed=42,
    )
    assert res_model["adapter_tap"] == "raw"
    assert "aux_phoneme_ctc_val" in res_model
    assert res_model["real_val"]["overall"]["n_frames"] > 0


# --------------------------------------------------------------------------- #
# 3. t12_overlap test + strict --split test lock
# --------------------------------------------------------------------------- #

def test_t12_overlap_exact_counts_and_test_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    rng = np.random.default_rng(31)

    def _arr(c: int) -> np.ndarray:
        return rng.standard_normal((16, c)).astype(np.float32)

    # Primary cache (T15: brandman_2024_text):
    # - train has: cat (6x), dog (6x), pixel (5x)
    # - val has: cat (seen), mango (unseen x2; in other train 6x -> >=5!),
    #            quartz (unseen x1; in other train 2x -> >=1 but <5!),
    #            xenon (unseen x1; in other train 0x!)
    p_train = [
        (0, "cat dog", _arr(32)),
        (0, "cat dog", _arr(32)),
        (0, "cat dog", _arr(32)),
        (0, "cat dog", _arr(32)),
        (0, "cat dog", _arr(32)),
        (0, "cat dog", _arr(32)),
        (1, "pixel pixel pixel pixel pixel", _arr(32)),
    ]
    p_val = [
        (0, "cat mango quartz", _arr(32)),
        (1, "mango xenon", _arr(32)),
    ]
    p_cache = _write_synthetic_cache(
        tmp_path / "t15.h5", dataset="brandman_2024_text", in_channels=32,
        train_items=p_train, val_items=p_val,
    )

    # Other cache (T12: willett_2023_text):
    # - train has: mango (6x), quartz (2x), bat (5x)
    # - val has: bat (seen), pixel (unseen x2; in primary train 5x -> >=5!),
    #            zebra (unseen x1; in primary train 0x!)
    o_train = [
        (0, "mango bat", _arr(16)),
        (0, "mango bat", _arr(16)),
        (0, "mango bat", _arr(16)),
        (0, "mango bat", _arr(16)),
        (0, "mango bat", _arr(16)),
        (1, "mango quartz quartz", _arr(16)),
    ]
    o_val = [
        (0, "bat pixel", _arr(16)),
        (1, "pixel zebra", _arr(16)),
    ]
    o_cache = _write_synthetic_cache(
        tmp_path / "t12.h5", dataset="willett_2023_text", in_channels=16,
        train_items=o_train, val_items=o_val,
    )

    # Hard guard: ANY attempt to touch /test in either HDF5 cache fails immediately.
    orig_getitem = h5py.Group.__getitem__

    def guarded_getitem(group, key):
        if isinstance(key, str):
            parts = (group.name + "/" + key).split("/")
            assert "test" not in parts, f"Locked /test split accessed via {group.name}/{key}"
        return orig_getitem(group, key)

    monkeypatch.setattr(h5py.Group, "__getitem__", guarded_getitem)

    res = diag.run_t12_overlap(p_cache, o_cache, g2p_word_fn=_word_g2p)
    assert res["primary"]["dataset"] == "brandman_2024_text"
    assert res["other"]["dataset"] == "willett_2023_text"

    fwd = res["primary_unseen_val_in_other_train"]
    # Primary unseen val words: mango (2 tokens), quartz (1 token), xenon (1 token) -> 4 tokens, 3 types
    assert fwd["unseen_val_tokens"] == 4
    assert fwd["unseen_val_types"] == 3
    assert fwd["overlap_tokens_ge1"] == 3   # mango(2) + quartz(1)
    assert fwd["overlap_tokens_ge5"] == 2   # mango(2)
    assert fwd["overlap_types_ge1"] == 2    # mango, quartz
    assert fwd["overlap_types_ge5"] == 1    # mango
    assert fwd["ngram_coverage"]["val_oov_diphones"]["pooled_train_frac"] >= (
        fwd["ngram_coverage"]["val_oov_diphones"]["src_train_frac"]
    )
    assert fwd["ngram_coverage"]["val_oov_diphones"]["pooled_train_frac"] > (
        fwd["ngram_coverage"]["val_oov_diphones"]["src_train_frac"]
    )

    rev = res["other_unseen_val_in_primary_train"]
    # Other unseen val words: pixel (2 tokens; count=5 in primary), zebra (1 token; count=0)
    assert rev["unseen_val_tokens"] == 3
    assert rev["unseen_val_types"] == 2
    assert rev["overlap_tokens_ge1"] == 2
    assert rev["overlap_tokens_ge5"] == 2
    assert rev["overlap_types_ge1"] == 1
    assert rev["overlap_types_ge5"] == 1

    # Strict --split test lock: refused programmatically AND via CLI!
    with pytest.raises(ValueError, match="val-only|test"):
        diag.run_t12_overlap(p_cache, o_cache, g2p_word_fn=_word_g2p, split="test")
    with pytest.raises(ValueError, match="val-only|test"):
        diag.run_t12_overlap(p_cache, o_cache, g2p_word_fn=_word_g2p, allow_test=True)

    out_json = tmp_path / "overlap_out.json"
    bad_args = diag.build_parser().parse_args([
        "--checks", "t12_overlap",
        "--split", "test",
        "--cache", str(p_cache),
        "--other-cache", str(o_cache),
        "--out", str(out_json),
    ])
    with pytest.raises(ValueError, match="val-only|test"):
        diag.run_cli(bad_args, g2p_word_fn=_word_g2p)
    assert not out_json.exists()


# --------------------------------------------------------------------------- #
# 4. enc_rescore test
# --------------------------------------------------------------------------- #

def test_enc_rescore_recovers_true_unseen_candidate_with_parity_cv(tmp_path: Path):
    rng = np.random.default_rng(47)
    c_dim = 12
    all_phones = sorted({p for seq in _LEXICON.values() for p in seq} | {"SIL"})
    phone_protos = {p: rng.standard_normal(c_dim) * 2.5 for p in all_phones}
    day_rots = {0: np.eye(c_dim), 1: _random_so(c_dim, rng)}

    # Train strictly on seen (>=5x) and rare (2x) words (never "cog" or "cad"!) covering all
    # phonemes of "cog" & "cad".
    train_phrases = (
        ["cat dog", "bat bog", "cot bad", "dad tag", "bag dot", "got cab"] * 6
        + ["tab cat", "tab dog"]
    )
    train_trials = [
        _make_phoneme_coded_trial(
            txt, day=i % 2, phone_protos=phone_protos, day_rot=day_rots[i % 2],
            rng=rng, noise_sd=0.25, split="train",
        )
        for i, txt in enumerate(train_phrases)
    ]

    # Val trials feature unseen words "cog" and "cad", where the base decoder wrongly ranks
    # a seen distractor word higher than the true unseen word!
    val_specs = [
        ("cat cog", "cat dog"),
        ("bat cad", "bat cab"),
        ("dog cog", "dog bog"),
        ("cot cad", "cot bad"),
        ("bag cog", "bag dog"),
        ("tag cad", "tag cab"),
        ("tab cog", "tab bog"),
        ("got cad", "got bad"),
    ]
    val_trials_by_id: dict[int, NeuralTrial] = {}
    generic_rows = []
    rerank_jsonl_lines = []
    for tid, (true_txt, wrong_seen_txt) in enumerate(val_specs):
        day = tid % 2
        tr = _make_phoneme_coded_trial(
            true_txt, day=day, phone_protos=phone_protos, day_rot=day_rots[day],
            rng=rng, noise_sd=0.25, split="val",
        )
        val_trials_by_id[tid] = tr
        generic_rows.append(
            {
                "trial_id": tid,
                "reference": true_txt,
                "hypotheses": [
                    {"text": wrong_seen_txt, "score": -1.0},   # Base decoder top-1 is wrong seen word
                    {"text": true_txt, "score": -2.5},         # True unseen word ranked #2
                    {"text": "dad tab", "score": -4.0},
                ],
            }
        )
        rerank_jsonl_lines.append(
            json.dumps(
                {
                    "trial": tid,
                    "day": day,
                    "fold": "A" if tid % 2 == 0 else "B",
                    "ref": true_txt,
                    "nbest": [
                        {"tokens": [1, 2], "text": wrong_seen_txt, "neural": -1.0, "bg": -0.5},
                        {"tokens": [1, 3], "text": true_txt, "neural": -2.5, "bg": -0.5},
                        {"tokens": [4, 5], "text": "dad tab", "neural": -4.0, "bg": -0.5},
                    ],
                }
            )
        )

    # Verify both JSON generic format and eval_ood_rerank_ilme_mbr.py JSONL format parse identically.
    generic_path = tmp_path / "nbest_generic.json"
    generic_path.write_text(json.dumps({"trials": generic_rows}), encoding="utf-8")
    jsonl_path = tmp_path / "trials.jsonl"
    jsonl_path.write_text("\n".join(rerank_jsonl_lines) + "\n", encoding="utf-8")

    parsed_generic = diag.load_nbest_hypotheses(generic_path)
    parsed_jsonl = diag.load_nbest_hypotheses(jsonl_path)
    core_keys = ("trial_id", "reference", "hypotheses")
    assert [{k: r[k] for k in core_keys} for r in parsed_generic] == [
        {k: r[k] for k in core_keys} for r in parsed_jsonl
    ]
    assert [r["fold"] for r in parsed_generic] == [None] * len(val_specs)
    assert [r["fold"] for r in parsed_jsonl] == ["even" if i % 2 == 0 else "odd" for i in range(len(val_specs))]
    assert len(parsed_generic) == len(val_specs)

    res = diag.run_enc_rescore(
        train_trials,
        val_trials_by_id,
        parsed_generic,
        g2p_word_fn=_word_g2p,
        rotation_mode="span_procrustes",
        length_norm=True,
        n_bootstrap=500,
        seed=42,
    )

    # Baseline top-1 misses every unseen word (100% unseen WER, 50% overall WER).
    assert res["baseline_top1"]["unseen"]["wer"] == pytest.approx(1.0)
    assert res["baseline_top1"]["seen"]["wer"] == pytest.approx(0.0)
    assert res["baseline_top1"]["rare"]["wer"] == pytest.approx(0.0)
    assert res["candidate_oracle"]["overall"]["wer"] == pytest.approx(0.0)
    assert res["candidate_oracle"]["unseen"]["wer"] == pytest.approx(0.0)

    # Out-of-fold parity-CV encoding rescoring recovers the true unseen candidates!
    assert res["fold_source"] == "within_day_parity"
    assert res["rescored_oof"]["unseen"]["wer"] < 0.25
    assert res["rescored_oof"]["overall"]["wer"] < res["baseline_top1"]["overall"]["wer"]
    assert res["deltas"]["unseen"]["edit_delta"] <= -6
    assert res["parity_cv"]["tune_even_eval_odd"]["selected_alpha"] > 0.0
    assert res["parity_cv"]["tune_odd_eval_even"]["selected_alpha"] > 0.0
    boot_unseen = res["paired_bootstrap_95ci"]["unseen"]
    assert boot_unseen["ci95_high_wer"] < 0.0
    assert "p_not_improved" in boot_unseen and "p_improved_le0" not in boot_unseen
    assert boot_unseen["p_not_improved"] < 0.05
    assert "negative is better" in boot_unseen["delta_convention"]

    # End-to-end CLI smoke test on an HDF5 cache with --checks enc_rescore.
    cache_path = _write_synthetic_cache(
        tmp_path / "enc_cache.h5",
        dataset="brandman_2024_text",
        in_channels=c_dim,
        train_items=[(tr.day, tr.text, tr.spikes) for tr in train_trials],
        val_items=[(val_trials_by_id[i].day, val_trials_by_id[i].text, val_trials_by_id[i].spikes)
                   for i in range(len(val_specs))],
    )
    out_path = tmp_path / "enc_out.json"
    cli_args = diag.build_parser().parse_args([
        "--val-only",
        "--checks", "enc_rescore",
        "--cache", str(cache_path),
        "--nbest-json", str(jsonl_path),
        "--rotation-mode", "span_procrustes",
        "--out", str(out_path),
        "--n-bootstrap", "200",
        "--seed", "42",
    ])
    cli_res = diag.run_cli(cli_args, g2p_word_fn=_word_g2p)
    assert out_path.exists()
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["results"]["enc_rescore"]["fold_source"] == "explicit_nbest_fold"
    assert loaded["results"]["enc_rescore"]["rescored_oof"]["unseen"]["wer"] < 0.25
    assert cli_res["results"]["enc_rescore"]["deltas"]["unseen"]["edit_delta"] < 0


# --------------------------------------------------------------------------- #
# 5. Regression tests for Opus 5.5 audit findings (I16, C2, C4+I17+M3, C3+M8)
# --------------------------------------------------------------------------- #

def test_missing_best_pt_raises_file_not_found(tmp_path: Path):
    """I16: Missing BEST.pt must fail closed with FileNotFoundError (never run unrestored weights)."""
    empty_ckpt = tmp_path / "no_weights_ckpt"
    empty_ckpt.mkdir()
    (empty_ckpt / "run.json").write_text(
        json.dumps({"dataset": "brandman_2024_text", "in_channels": 32}),
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="BEST\\.pt|weights"):
        diag.load_causal_checkpoint(empty_ckpt, device="cpu")

    # Also verify CLI fails closed with FileNotFoundError before running adapter_ood.
    rng = np.random.default_rng(7)
    cache_path = _write_synthetic_cache(
        tmp_path / "cache.h5",
        dataset="brandman_2024_text",
        in_channels=32,
        train_items=[(0, "cat dog", rng.standard_normal((16, 32)).astype(np.float32))],
        val_items=[(0, "cat dog", rng.standard_normal((16, 32)).astype(np.float32))],
    )
    out_path = tmp_path / "out.json"
    cli_args = diag.build_parser().parse_args([
        "--val-only",
        "--checks", "adapter_ood",
        "--cache", str(cache_path),
        "--checkpoint-dir", str(empty_ckpt),
        "--out", str(out_path),
    ])
    with pytest.raises(FileNotFoundError, match="BEST\\.pt|weights"):
        diag.run_cli(cli_args, g2p_word_fn=_word_g2p)
    assert not out_path.exists()


def test_checkpoint_seen_hidden_refusal_and_override(tmp_path: Path):
    """C2: Refuse when checkpoint run.json lacks matching excluded_words_sha256; override stratifies properly."""
    rng = np.random.default_rng(59)
    c_dim = 12
    all_phones = sorted({p for seq in _LEXICON.values() for p in seq} | {"SIL"})
    phone_protos = {p: rng.standard_normal(c_dim) * 2.0 for p in all_phones}
    eye = np.eye(c_dim)

    # Train has "secret" 6x (>=5 -> 'seen' in full train!) and "cat"/"dog"/"bat"/"bog" 6x each.
    # Val has "cat" (seen), "secret" (hidden word that the full-train checkpoint SAW!), and "xenon" (truly OOV).
    train_texts = (
        ["cat dog", "bat bog"] * 6
        + ["secret cat", "secret dog", "secret bat", "secret bog", "secret cat", "secret dog"]
    )
    train_trials = [
        _make_phoneme_coded_trial(txt, day=0, phone_protos=phone_protos, day_rot=eye, rng=rng, noise_sd=0.15, split="train")
        for txt in train_texts
    ]
    val_trials = [
        _make_phoneme_coded_trial("cat secret", day=0, phone_protos=phone_protos, day_rot=eye, rng=rng, noise_sd=0.15, split="val"),
        _make_phoneme_coded_trial("dog xenon", day=0, phone_protos=phone_protos, day_rot=eye, rng=rng, noise_sd=0.15, split="val"),
    ]

    def identity_feat(spikes: np.ndarray, _day: int) -> np.ndarray:
        return spikes.astype(np.float32, copy=False)

    # Checkpoint A: trained on all trials -> run.json has NO excluded_words_sha256.
    ckpt_unfiltered = tmp_path / "ckpt_all_trials"
    ckpt_unfiltered.mkdir()
    (ckpt_unfiltered / "run.json").write_text(
        json.dumps({"dataset": "brandman_2024_text", "in_channels": c_dim}),
        encoding="utf-8",
    )

    # Checkpoint B: run.json has a mismatched excluded_words_sha256.
    ckpt_wrong_sha = tmp_path / "ckpt_wrong_sha"
    ckpt_wrong_sha.mkdir()
    (ckpt_wrong_sha / "run.json").write_text(
        json.dumps({
            "dataset": "brandman_2024_text",
            "in_channels": c_dim,
            "excluded_words_sha256": diag.excluded_words_sha256(["mango"]),
        }),
        encoding="utf-8",
    )

    # Checkpoint C: run.json has the exact matching excluded_words_sha256 for ["secret"].
    ckpt_matching = tmp_path / "ckpt_matching"
    ckpt_matching.mkdir()
    (ckpt_matching / "run.json").write_text(
        json.dumps({
            "dataset": "brandman_2024_text",
            "in_channels": c_dim,
            "excluded_words_sha256": diag.excluded_words_sha256(["Secret"]),  # case-normalized match
        }),
        encoding="utf-8",
    )

    # 1. Refusal without override on missing or mismatched excluded_words_sha256.
    with pytest.raises(ValueError, match="excluded_words_sha256|allow-checkpoint-seen-hidden"):
        diag.run_adapter_ood(
            train_trials, val_trials, feature_fn=identity_feat, g2p_word_fn=_word_g2p,
            excluded_words=["secret"], checkpoint_dir=ckpt_unfiltered,
        )
    with pytest.raises(ValueError, match="excluded_words_sha256|allow-checkpoint-seen-hidden"):
        diag.run_adapter_ood(
            train_trials, val_trials, feature_fn=identity_feat, g2p_word_fn=_word_g2p,
            excluded_words=["secret"], checkpoint_dir=ckpt_wrong_sha,
        )

    # 2. Matching SHA succeeds cleanly with checkpoint_saw_hidden_words=False and normal 'hidden' stratum.
    res_clean = diag.run_adapter_ood(
        train_trials, val_trials, feature_fn=identity_feat, g2p_word_fn=_word_g2p,
        excluded_words=["secret"], checkpoint_dir=ckpt_matching,
    )
    assert res_clean["checkpoint_saw_hidden_words"] is False
    assert "hidden" in res_clean["real_val"]
    assert "hidden_but_seen_by_checkpoint" not in res_clean["real_val"]
    # When checkpoint genuinely excluded "secret", both "secret" and "xenon" are OOV (2 OOV words).
    assert res_clean["real_val"]["oov_all"]["n_words"] == 2

    # 3. Override with allow_checkpoint_seen_hidden=True on unfiltered checkpoint:
    #    - sets checkpoint_saw_hidden_words=True
    #    - builds strata from full train_trials so "secret" (6x in full train) is NOT falsely placed in OOV!
    #    - reports "hidden_but_seen_by_checkpoint" explicitly (and NOT "hidden").
    res_override = diag.run_adapter_ood(
        train_trials, val_trials, feature_fn=identity_feat, g2p_word_fn=_word_g2p,
        excluded_words=["secret"], checkpoint_dir=ckpt_unfiltered,
        allow_checkpoint_seen_hidden=True,
    )
    assert res_override["checkpoint_saw_hidden_words"] is True
    assert "hidden_but_seen_by_checkpoint" in res_override["real_val"]
    assert "hidden" not in res_override["real_val"]
    assert res_override["real_val"]["hidden_but_seen_by_checkpoint"]["n_words"] == 1
    # Only "xenon" is truly OOV; "secret" is counted in "seen" (cat, dog, secret -> 3 seen, 1 OOV)!
    assert res_override["strata_counts"]["seen"] == 3
    assert res_override["real_val"]["oov_all"]["n_words"] == 1

    # 4. Same C2 enforcement and override in enc_rescore!
    val_by_id = {0: val_trials[0], 1: val_trials[1]}
    nbest_rows = [
        {
            "trial_id": 0,
            "reference": "cat secret",
            "fold": 0,
            "hypotheses": [{"text": "cat secret", "score": -1.0}, {"text": "cat dog", "score": -2.0}],
        },
        {
            "trial_id": 1,
            "reference": "dog xenon",
            "fold": 1,
            "hypotheses": [{"text": "dog xenon", "score": -1.0}, {"text": "dog cat", "score": -2.0}],
        },
    ]
    with pytest.raises(ValueError, match="excluded_words_sha256|allow-checkpoint-seen-hidden"):
        diag.run_enc_rescore(
            train_trials, val_by_id, nbest_rows, g2p_word_fn=_word_g2p,
            excluded_words=["secret"], checkpoint_dir=ckpt_unfiltered, n_bootstrap=50,
        )
    res_enc = diag.run_enc_rescore(
        train_trials, val_by_id, nbest_rows, g2p_word_fn=_word_g2p,
        excluded_words=["secret"], checkpoint_dir=ckpt_unfiltered,
        allow_checkpoint_seen_hidden=True, n_bootstrap=50,
    )
    assert res_enc["checkpoint_saw_hidden_words"] is True
    assert "hidden_but_seen_by_checkpoint" in res_enc["rescored_oof"]
    assert "hidden" not in res_enc["rescored_oof"]
    assert res_enc["rescored_oof"]["hidden_but_seen_by_checkpoint"]["words"] == 1
    assert res_enc["rescored_oof"]["unseen"]["words"] == 1  # only "xenon", NOT "secret"!
    assert res_enc["rescored_oof"]["seen"]["words"] == 3    # cat, dog, secret

    # 5. Also verify sibling summary.json next to trials.jsonl (without --checkpoint-dir) enforces C2.
    nb_dir = tmp_path / "ood_rerank_out"
    nb_dir.mkdir()
    nb_file = nb_dir / "trials.jsonl"
    nb_file.write_text("\n".join(json.dumps(r) for r in nbest_rows) + "\n", encoding="utf-8")
    (nb_dir / "summary.json").write_text(
        json.dumps({"split": "val", "trials": 2, "checkpoint_sha256": "deadbeef"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="excluded_words_sha256|allow-checkpoint-seen-hidden"):
        diag.run_enc_rescore(
            train_trials, val_by_id, nbest_rows, g2p_word_fn=_word_g2p,
            excluded_words=["secret"], nbest_path=nb_file, n_bootstrap=50,
        )
    res_enc_nb = diag.run_enc_rescore(
        train_trials, val_by_id, nbest_rows, g2p_word_fn=_word_g2p,
        excluded_words=["secret"], nbest_path=nb_file,
        allow_checkpoint_seen_hidden=True, n_bootstrap=50,
    )
    assert res_enc_nb["checkpoint_saw_hidden_words"] is True
    assert "hidden_but_seen_by_checkpoint" in res_enc_nb["rescored_oof"]

    # 6. C2 fail-closed: missing run.json on checkpoint_dir, missing sibling metadata on nbest_path,
    #    or passing BOTH matching checkpoint_dir AND unverified nbest_path MUST raise without override!
    ckpt_no_meta = tmp_path / "ckpt_no_run_json"
    ckpt_no_meta.mkdir()
    with pytest.raises(ValueError, match="failed closed|allow-checkpoint-seen-hidden"):
        diag.check_checkpoint_excluded_words(["secret"], checkpoint_dir=ckpt_no_meta)

    nb_orphan_dir = tmp_path / "nb_orphan"
    nb_orphan_dir.mkdir()
    nb_orphan = nb_orphan_dir / "trials.jsonl"
    nb_orphan.write_text("\n".join(json.dumps(r) for r in nbest_rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="failed closed|allow-checkpoint-seen-hidden"):
        diag.check_checkpoint_excluded_words(["secret"], nbest_path=nb_orphan)

    # Even if checkpoint_dir matches, an unverified/mismatched nbest_path MUST still be checked & fail closed.
    with pytest.raises(ValueError, match="failed closed|allow-checkpoint-seen-hidden"):
        diag.check_checkpoint_excluded_words(
            ["secret"], checkpoint_dir=ckpt_matching, nbest_path=nb_file,
        )
    res_both_override = diag.check_checkpoint_excluded_words(
        ["secret"], checkpoint_dir=ckpt_matching, nbest_path=nb_file,
        allow_checkpoint_seen_hidden=True,
    )
    assert res_both_override["checkpoint_saw_hidden_words"] is True


def test_enc_rescore_real_trials_jsonl_format_ref_check_and_within_day_folds(tmp_path: Path):
    """C4 + I17 + M3: Parse real eval_ood_rerank / eval_causal_streaming JSONL, reject summary.json, verify refs & within-day folds."""
    rng = np.random.default_rng(71)
    c_dim = 10
    all_phones = sorted({p for seq in _LEXICON.values() for p in seq} | {"SIL"})
    phone_protos = {p: rng.standard_normal(c_dim) * 2.0 for p in all_phones}
    eye = np.eye(c_dim)

    train_trials = [
        _make_phoneme_coded_trial(txt, day=d, phone_protos=phone_protos, day_rot=eye, rng=rng, noise_sd=0.2, split="train")
        for d in (0, 1)
        for txt in ["cat dog", "bat bog", "cot bad", "dad tag"] * 3
    ]

    # 6 val trials: Day 0 has 3 trials (tids 0, 1, 2), Day 1 has 3 trials (tids 3, 4, 5).
    # Global parity would give Day 1 tid=3 -> 'odd', tid=4 -> 'even', tid=5 -> 'odd' (2 odd, 1 even on Day 1).
    # Within-day parity MUST restart at 'even' on Day 1:
    #   Day 0: tid 0->even, 1->odd, 2->even
    #   Day 1: tid 3->even, 4->odd, 5->even  (total: 4 even, 2 odd)!
    val_specs = [
        (0, "cat cog", "cat dog"),
        (0, "bat cad", "bat cab"),
        (0, "dog cog", "dog bog"),
        (1, "cot cad", "cot bad"),
        (1, "cat cog", "cat dog"),
        (1, "bat cad", "bat cab"),
    ]
    val_by_id: dict[int, NeuralTrial] = {}
    ood_rerank_lines: list[str] = []
    streaming_lines: list[str] = []
    for tid, (day, true_txt, wrong_txt) in enumerate(val_specs):
        val_by_id[tid] = _make_phoneme_coded_trial(
            true_txt, day=day, phone_protos=phone_protos, day_rot=eye, rng=rng, noise_sd=0.2, split="val"
        )
        # Exact schema written by scripts/eval_ood_rerank_ilme_mbr.py (trials.jsonl).
        ood_rerank_lines.append(
            json.dumps({
                "trial": tid,
                "day": day,
                "fold": "A" if tid < 3 else "B",  # intentional explicit split: 3 even, 3 odd
                "ref": true_txt,
                "nbest": [
                    {"tokens": [10, 20], "text": wrong_txt, "neural": -1.0, "bg": -0.4},
                    {"tokens": [10, 21], "text": true_txt, "neural": -2.0, "bg": -0.4},
                ],
                "predictions": {"b3_lp0.2": wrong_txt},
                "phase_pool": [{"tokens": [10, 20], "text": wrong_txt, "logp": [-1.0], "from_phases": [0]}],
            })
        )
        # Exact schema written by scripts/eval_causal_streaming.py --save-nbest (chunk_*.jsonl), NO fold field.
        streaming_lines.append(
            json.dumps({
                "trial_id": tid,
                "day": day,
                "ref": true_txt,
                "hyp": wrong_txt,
                "nbest": [
                    {"tokens": [10, 20], "text": wrong_txt, "score": -1.0, "stop_token": 50257},
                    {"tokens": [10, 21], "text": true_txt, "score": -2.0, "stop_token": 50257},
                ],
            })
        )

    ood_path = tmp_path / "trials.jsonl"
    ood_path.write_text("\n".join(ood_rerank_lines) + "\n", encoding="utf-8")
    stream_path = tmp_path / "chunk_640_unconstrained.jsonl"
    stream_path.write_text("\n".join(streaming_lines) + "\n", encoding="utf-8")

    # 1. Reject aggregated summary.json files with clear actionable ValueError.
    rerank_summary = tmp_path / "summary.json"
    rerank_summary.write_text(
        json.dumps({"split": "val", "trials": 6, "controls": {"b3_lp0.2": {}}, "pooled_held_out": {}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="per-trial N-best|summary\\.json|trials\\.jsonl"):
        diag.load_nbest_hypotheses(rerank_summary)

    stream_summary = tmp_path / "stream_summary.json"
    stream_summary.write_text(
        json.dumps({"split": "val", "by_beam": {"3": {"chunks": {"640": {"policies": {}}}}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="per-trial N-best|summary\\.json|trials\\.jsonl"):
        diag.load_nbest_hypotheses(stream_summary)

    # 2. Explicit fold from eval_ood_rerank_ilme_mbr.py trials.jsonl is honored (3 even, 3 odd).
    parsed_ood = diag.load_nbest_hypotheses(ood_path)
    res_explicit = diag.run_enc_rescore(
        train_trials, val_by_id, parsed_ood, g2p_word_fn=_word_g2p, n_bootstrap=100, seed=42
    )
    assert res_explicit["fold_source"] == "explicit_nbest_fold"
    assert res_explicit["fold_counts"] == {"even": 3, "odd": 3}
    assert "p_not_improved" in res_explicit["paired_bootstrap_95ci"]["overall"]
    assert "p_improved_le0" not in res_explicit["paired_bootstrap_95ci"]["overall"]

    # 3. Missing fold (eval_causal_streaming.py chunk_*.jsonl) uses within-day parity folds (4 even, 2 odd)!
    within_folds = diag.assign_within_day_parity_folds(val_by_id)
    assert within_folds == {0: "even", 1: "odd", 2: "even", 3: "even", 4: "odd", 5: "even"}
    parsed_stream = diag.load_nbest_hypotheses(stream_path)
    res_within = diag.run_enc_rescore(
        train_trials, val_by_id, parsed_stream, g2p_word_fn=_word_g2p, n_bootstrap=100, seed=42
    )
    assert res_within["fold_source"] == "within_day_parity"
    assert res_within["fold_counts"] == {"even": 4, "odd": 2}

    # 4. Strict reference verification: mismatched ref at any trial_id MUST raise ValueError!
    bad_rows = [dict(r) for r in parsed_ood]
    bad_rows[2] = {**bad_rows[2], "reference": "totally wrong sentence"}
    with pytest.raises(ValueError, match="Reference mismatch.*trial_id=2"):
        diag.run_enc_rescore(
            train_trials, val_by_id, bad_rows, g2p_word_fn=_word_g2p, n_bootstrap=50, seed=42
        )


def test_adapter_ood_streaming_and_max_train_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """C3 + M8: Streaming ridge matches full-matrix ridge to <1e-4, --max-train-trials caps train, and raw tap installs zero encoder hooks."""
    rng = np.random.default_rng(83)
    c_dim = 16
    all_phones = sorted({p for seq in _LEXICON.values() for p in seq} | {"SIL"})
    phone_protos = {p: rng.standard_normal(c_dim) * 1.5 + 12.0 for p in all_phones}  # non-zero offset tests Chan stability
    eye = np.eye(c_dim)

    train_trials = [
        _make_phoneme_coded_trial(
            txt, day=0, phone_protos=phone_protos, day_rot=eye, rng=rng, noise_sd=0.3, split="train"
        )
        for txt in ["cat dog", "bat bog", "cot bad", "dad tag", "bag dot", "got cab"] * 3
    ]
    val_trials = [
        _make_phoneme_coded_trial("cat cog", day=0, phone_protos=phone_protos, day_rot=eye, rng=rng, noise_sd=0.3, split="val"),
        _make_phoneme_coded_trial("bat xenon", day=0, phone_protos=phone_protos, day_rot=eye, rng=rng, noise_sd=0.3, split="val"),
    ]

    # 1. Exact streaming ridge vs full-matrix ridge equivalence (< 1e-4; actually ~1e-12).
    acc = diag._StreamingRidgeAccumulator()
    x_chunks: list[np.ndarray] = []
    y_labs: list[str] = []
    for tr in train_trials:
        acc.update_trial_spans(tr.spikes, tr.spans)
        for sp in tr.spans:
            x_chunks.append(tr.spikes[sp.start : sp.end])
            y_labs.extend([sp.phone] * (sp.end - sp.start))
    probe_stream = acc.finalize(ridge_alpha=10.0)
    probe_full = diag._LinearPhonemeProbe.fit(
        np.concatenate(x_chunks, axis=0), y_labs, probe_type="ridge", ridge_alpha=10.0
    )
    assert probe_stream.classes == probe_full.classes
    assert np.max(np.abs(probe_stream.mean - probe_full.mean)) < 1e-4
    assert np.max(np.abs(probe_stream.scale - probe_full.scale)) < 1e-4
    assert np.max(np.abs(probe_stream.weight - probe_full.weight)) < 1e-4
    assert np.max(np.abs(probe_stream.bias - probe_full.bias)) < 1e-4
    for tr in val_trials:
        assert probe_stream.predict(tr.spikes) == probe_full.predict(tr.spikes)

    # 2. --max-train-trials cap and logistic reservoir cap (--probe-max-frames).
    res_capped = diag.run_adapter_ood(
        train_trials,
        val_trials,
        feature_fn=lambda x, _d: x.astype(np.float32, copy=False),
        g2p_word_fn=_word_g2p,
        max_train_trials=6,
        probe_type="ridge",
        batch_size=2,
        seed=42,
    )
    assert res_capped["n_train_trials_total"] == 6
    assert res_capped["n_train_trials_kept"] == 6
    assert res_capped["probe_streaming_normal_eqs"] is True

    res_logistic = diag.run_adapter_ood(
        train_trials,
        val_trials,
        feature_fn=lambda x, _d: x.astype(np.float32, copy=False),
        g2p_word_fn=_word_g2p,
        probe_type="logistic",
        probe_max_frames=120,
        batch_size=3,
        seed=42,
    )
    assert res_logistic["n_train_frames"] == 120
    assert res_logistic["n_train_frames_seen"] > 120

    # Verify CLI --max-train-trials and --max-audio-trials parsing & resolution.
    args_default = diag.build_parser().parse_args([
        "--checks", "stem_gap", "--cache", str(tmp_path / "c.h5"), "--out", str(tmp_path / "o.json"),
    ])
    assert args_default.max_train_trials == 0
    assert args_default.probe_max_frames == 200000
    assert args_default.max_audio_trials is None

    # Verify CLI --max-train-trials actually caps loaded train trials in enc_rescore.
    cap_cache = _write_synthetic_cache(
        tmp_path / "cap_cache.h5",
        dataset="brandman_2024_text",
        in_channels=c_dim,
        train_items=[(tr.day, tr.text, tr.spikes) for tr in train_trials],
        val_items=[(tr.day, tr.text, tr.spikes) for tr in val_trials],
    )
    cap_nb = tmp_path / "cap_nbest.jsonl"
    cap_nb.write_text(
        "\n".join([
            json.dumps({
                "idx": 0, "ref": "cat cog", "fold": "even",
                "hyps": [{"text": "cat cog", "logp": -1.0}, {"text": "cat dog", "logp": -2.0}],
            }),
            json.dumps({
                "idx": 1, "ref": "bat xenon", "fold": "odd",
                "hyps": [{"text": "bat xenon", "logp": -1.0}, {"text": "bat bog", "logp": -2.0}],
            }),
        ]) + "\n",
        encoding="utf-8",
    )
    cap_out = tmp_path / "cap_out.json"
    cap_args = diag.build_parser().parse_args([
        "--val-only",
        "--checks", "enc_rescore",
        "--cache", str(cap_cache),
        "--nbest-json", str(cap_nb),
        "--max-train-trials", "5",
        "--n-bootstrap", "50",
        "--out", str(cap_out),
    ])
    cap_res = diag.run_cli(cap_args, g2p_word_fn=_word_g2p)
    assert cap_res["max_train_trials"] == 5
    assert cap_res["max_audio_trials"] == 500
    assert cap_res["results"]["enc_rescore"]["n_train_trials_total"] == 5
    assert cap_res["results"]["enc_rescore"]["n_train_trials_kept"] == 5

    # 3. M8: Raw adapter tap installs ZERO hooks on Whisper encoder layers AND matches model.encode neural output!
    tiny_model = _make_tiny_causal_model(in_channels=c_dim, d_model=16, encoder_layers=2, audio_rehearsal=False)
    ref_tensors = [torch.from_numpy(tr.spikes) for tr in val_trials]
    _, ref_raw = diag._capture_encoder_layers(
        tiny_model, mode="neural", inputs=ref_tensors, day_ids=[0, 0], layer_indices=[0], batch_size=2
    )

    hook_calls = 0
    encoder_layer_calls = 0

    def _forbid_hook(*_a, **_kw):
        nonlocal hook_calls
        hook_calls += 1
        raise AssertionError("Forward hook should NOT be registered on Whisper encoder layers for raw adapter tap")

    def _forbid_encoder_layer(*_a, **_kw):
        nonlocal encoder_layer_calls
        encoder_layer_calls += 1
        raise AssertionError("Whisper encoder layers should NOT execute for raw adapter tap")

    for layer in tiny_model.whisper.model.encoder.layers:
        monkeypatch.setattr(layer, "register_forward_hook", _forbid_hook)
        monkeypatch.setattr(layer, "forward", _forbid_encoder_layer)

    raw_no_hooks, _ = diag._extract_model_adapter_features(tiny_model, val_trials, tap="raw", batch_size=2)
    assert hook_calls == 0
    assert encoder_layer_calls == 0
    for a, b in zip(raw_no_hooks, ref_raw, strict=True):
        assert a.dtype == np.float32
        assert np.max(np.abs(a - b)) < 1e-5

    res_raw = diag.run_adapter_ood(
        train_trials[:6],
        val_trials,
        model=tiny_model,
        g2p_word_fn=_word_g2p,
        adapter_tap="raw",
        batch_size=2,
        seed=42,
    )
    assert hook_calls == 0
    assert encoder_layer_calls == 0
    assert res_raw["probe_streaming_normal_eqs"] is True
    assert res_raw["real_val"]["overall"]["n_frames"] > 0
