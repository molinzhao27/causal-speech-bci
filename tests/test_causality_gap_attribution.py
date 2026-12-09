import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_causality_gap_attribution as gap
from test_causal_fettuccine_whisper import TINY_IN_CHANNELS, TINY_WIDTHS, _make_tiny_backbone


def test_causal_l0_zero_future_encoder_and_prefix_jacobian_fp64():
    for mode in ("frame", "block"):
        model = (
            gap.cw.CausalFettuccineWhisper(
                _make_tiny_backbone(),
                widths=TINY_WIDTHS,
                in_channels=TINY_IN_CHANNELS,
                lookahead_bins=0,
                prefix_sink_bins=4,
                unet_causal_mode=mode,
                max_source_positions=64,
            )
            .double()
            .eval()
        )
        x = torch.randn(32, TINY_IN_CHANNELS, dtype=torch.double, requires_grad=True)
        assert gap.future_jacobian(model, x) == 0.0
        # Keep the entire future connected to the graph while the decoder can
        # attend only to the sinks and first arrived block.
        encoded = model.encode([x])
        prefix = encoded.last_hidden_state[:, : model.prefix_sink_bins + 16]
        z = model.whisper(
            encoder_outputs=gap.cw.BaseModelOutput(last_hidden_state=prefix),
            decoder_input_ids=torch.tensor([[1, 2]]),
            use_cache=False,
        ).logits
        (g,) = torch.autograd.grad(z[0, -1, 5], x)
        assert g[:16].abs().max() > 0 and g[16:].abs().max() == 0


def test_bidirectional_offline_has_nonzero_future_jacobian():
    model = gap.fd.FettuccineWhisper(
        _make_tiny_backbone(), widths=TINY_WIDTHS, in_channels=TINY_IN_CHANNELS
    ).eval()
    assert gap.future_jacobian(model, torch.randn(32, TINY_IN_CHANNELS)) > 0.0


def test_midpoint_ig_completeness_axiom():
    x = torch.linspace(-1.0, 2.0, 24).reshape(6, 4)
    base = torch.ones(4) * 0.1
    ig, err = gap.midpoint_ig(lambda z: z.exp().sum((1, 2)), x, base, 16, 5)
    assert err < 0.02
    torch.testing.assert_close(ig, x.exp() - base.exp(), rtol=0.002, atol=1e-6)


def test_log_odds_shift_invariance_and_nonsaturation():
    z = torch.tensor([[2.0, 100.0, -3.0]], dtype=torch.double, requires_grad=True)
    y = torch.tensor([1])
    odds, _ = gap.word_scores(z, y)
    torch.testing.assert_close(odds, gap.word_scores(z + 123.0, y)[0])
    (grad,) = torch.autograd.grad(odds.sum(), z)
    assert grad[0, 1] == 1
    assert abs(grad.sum()) < 1e-14


def test_day_matched_silence_uses_train_only_and_preserves_length():
    x = torch.arange(16.0).reshape(8, 2)
    train = SimpleNamespace(
        group=SimpleNamespace(name="/train"),
        in_channels=256,
        indices=lambda days: [1] if days == [3] else [],
        spikes=lambda i: x,
    )
    pool = gap.silence_pool(train, {1: [(40, 100)]}, 3)
    torch.testing.assert_close(pool.mean, x[:2].mean(0))
    torch.testing.assert_close(pool.background(42, 4), x[:2].repeat(2, 1))
    torch.testing.assert_close(gap.silence_pool(train, {1: [(0, 100)]}, 3).segments[0], x[5:])
    donor = torch.ones_like(x)
    result = gap.replace_future(x, donor, 40)
    assert result.shape == x.shape
    torch.testing.assert_close(result[:3], x[:3])
    torch.testing.assert_close(result[5:], donor[5:])
    train.group.name = "/val"
    with pytest.raises(ValueError, match="train"):
        gap.silence_pool(train, {1: [(20, 100)]}, 3)


def test_bit_test_lock_and_alignment_provenance_enforced(tmp_path):
    for split, allow in (("test", False), ("val", True), ("test", True)):
        with pytest.raises(ValueError, match="validation"):
            gap.run(SimpleNamespace(split=split, allow_test=allow))
    path = tmp_path / "align.npz"
    np.savez(path, empty=[])
    manifest = {"past": [0], "future": [1], "dates": {}, "train_index_sha256": "a", "val_index_sha256": "b"}
    meta = {
        "scope": "past_only_from_scratch",
        "init": "none",
        "pretrain_max_day": 0,
        "manifest": manifest,
        "npz_sha256": gap.alignment.file_sha256(path),
    }
    for change, reason in (
        ({"scope": "other"}, "scope"),
        ({"init": "BEST_core"}, "init"),
        ({"npz_sha256": "abc"}, "sha256"),
        ({"manifest": {}}, "manifest"),
    ):
        path.with_suffix(".json").write_text(json.dumps(meta | change))
        with pytest.raises(ValueError, match=reason):
            gap.verified(path, manifest, None, None)
    for name in ("BEST_core", "f4c4b15b8510ab"):
        with pytest.raises(ValueError, match="transfer"):
            gap.verified(tmp_path / name, manifest, None, None)


def prepare_analysis_cli(monkeypatch, tmp_path, flush_ms=0):
    from test_causal_fettuccine_train import make_synthetic_cache, make_tiny_whisper

    cache = tmp_path / "cache.h5"
    make_synthetic_cache(cache)
    offline, tok = make_tiny_whisper(tmp_path / "backbone")
    offline = gap.fd.FettuccineWhisper(offline, widths=TINY_WIDTHS, in_channels=512).eval()
    causal = gap.cw.CausalFettuccineWhisper(
        _make_tiny_backbone(),
        widths=TINY_WIDTHS,
        in_channels=512,
        prefix_sink_bins=4,
        wait_token_id=3,
        max_source_positions=128,
    ).eval()

    def models(directory, best, train, manifest, is_causal):
        return (
            (causal if is_causal else offline),
            tok,
            "test",
            {"settings": {"max_tokens": 5, "final_flush_pad_ms": flush_ms}},
        )

    monkeypatch.setattr(gap, "load_model", models)
    monkeypatch.setitem(gap.alignment.HISTORICAL_MAX_DAY, ("brandman_2024_text", 512), 1)
    monkeypatch.setattr(gap, "DEFAULT_WHISPER_BASE_EN_ALIGN_HEADS", ((0, 0),))
    arrays = {}
    with gap.h5py.File(cache) as handle:
        train, val = (gap.fd.CacheSplit(handle, name) for name in ("train", "val"))
        manifest = gap.fd.manifest(train, val, pretrain_max_day=1)
        for name, split in (("train", train), ("val", val)):
            ids = split.indices(manifest["past"])
            intervals = [[(160, 320), (340, 480), (500, 640)]] * len(ids)
            flat, offsets = gap.alignment.pack_intervals([np.array(iv) for iv in intervals])
            for key, value in {
                "trial_ids": ids,
                "days": split.days[ids],
                "n_bins": np.diff(split.offsets)[ids],
                "sentences": [split.reference(i) for i in ids],
                "word_intervals_ms": flat,
                "word_intervals_offsets": offsets,
                "word_intervals_valid": [True] * len(ids),
            }.items():
                arrays[f"{name}/{key}"] = value
    align = tmp_path / "historical.npz"
    np.savez(align, **arrays)
    align.with_suffix(".json").write_text(
        json.dumps(
            {
                "manifest": manifest,
                "dataset": train.dataset,
                "in_channels": 512,
                "init": "none",
                "scope": "past_only_from_scratch",
                "pretrain_max_day": 1,
                "npz_sha256": gap.alignment.file_sha256(align),
            }
        )
    )
    live = tmp_path / "chunk_320_unconstrained.jsonl"
    with live.open("w") as f:
        for i, ref in enumerate(("Hello world today", "Good morning now")):
            row = {"trial_id": i, "day": i, "ref": ref, "hyp": ref, "emission_ms": [320, 640, 960]}
            f.write(json.dumps(row) + "\n")
    args = gap.parser().parse_args(
        [
            "--val-only",
            "--cache",
            str(cache),
            "--alignments",
            str(align),
            "--offline-ckpt-dir",
            str(tmp_path),
            "--causal-ckpt-dir",
            str(tmp_path),
            "--out",
            str(tmp_path),
            "--device",
            "cpu",
            "--horizons-ms=0,320,inf",
            "--bootstrap-resamples",
            "20",
            "--batch-size",
            "2",
            "--ig-steps",
            "3",
            "--showcase-trial-ids",
            "0",
            "--causal-streaming-jsonl",
            str(live),
        ]
    )
    return args, causal, tok


def exercise_analysis_cli(monkeypatch, tmp_path):
    args, _, _ = prepare_analysis_cli(monkeypatch, tmp_path)
    summary = gap.run(args)
    assert summary["attributed_words"] == 6 and sum(summary["turnover"].values()) == 6
    assert summary["causal_streaming"]["edits"] == 0
    assert summary["causal_max_future_jacobian"] == 0.0
    assert json.loads((tmp_path / "summary.json").read_text())["causality_scope"] == "prepared_cache_inputs"
    assert summary["script_sha256"] == hashlib.sha256(Path(gap.__file__).read_bytes()).hexdigest()
    assert summary["ig_baseline"] == "donor_mean" and summary["ig_draws"] == 4
    assert summary["beam_settings_matched"] is None
    assert (tmp_path / "per_word_attribution.csv").is_file()
    with np.load(tmp_path / "showcase_trials.npz", allow_pickle=False) as z:
        assert z["trial_0/offline_ig"].shape == z["trial_0/causal_ig"].shape == (3, 5)
        assert z["trial_0/margin_horizons"].shape == (3, 3)
        curves = z["trial_0/margin_horizons_draws"]
        assert curves.shape == (3, 5, 3)
        assert np.any(np.ptp(curves[:, :, 0], axis=1) > 0)
        for suffix, expected in [("", curves.mean(axis=1)), ("_min", curves.min(axis=1)), ("_max", curves.max(axis=1))]:
            np.testing.assert_allclose(z["trial_0/margin_horizons" + suffix], expected)
        np.testing.assert_array_equal(z["trial_0/ig_valid"], z["trial_0/offline_ig_valid"] & z["trial_0/causal_ig_valid"])
        assert np.all(z["trial_0/causal_ig"][0, 1:] == 0)


def test_exact_wer_reproduction_guard(monkeypatch, tmp_path):
    exercise_analysis_cli(monkeypatch, tmp_path)
    rows = [
        {"trial_id": 4, "ref": "The BIG cat.", "hyp": "a big black cat"},
        {"trial_id": 1, "ref": "words here", "hyp": ""},
    ]
    metrics, paths = gap.score_rows(rows)
    assert metrics["wer"] == 4 / 5 and paths[1] == {0: None, 1: None}
    with pytest.raises(ValueError, match="scoring"):
        gap.score_rows([rows[0] | {"word_edits": 0}])
    monkeypatch.setattr(gap.fd, "metrics", lambda rows: {"wer": 0.0})
    with pytest.raises(ValueError, match="WER"):
        gap.score_rows(rows)


def test_zero_banned_terminology():
    for path in (Path(gap.__file__), Path(__file__)):
        assert ("ora" + "cle") not in path.read_text().lower()


def write_archive(path, rows, flush_ms):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    policy = path.stem.removeprefix("chunk_320_")
    meta = {
        "checkpoint_best_sha256": "test",
        "split": "val",
        "final_flush_pad_ms": flush_ms,
        "chunks": {"320": {"policies": {policy: {"wer": gap.score_rows(rows)[0]["wer"]}}}},
    }
    path.with_name("summary.json").write_text(json.dumps(meta))


def test_archive_checks_flush_before_accepting_windows_or_replaying(tmp_path, monkeypatch):
    path = tmp_path / "chunk_320_unconstrained.jsonl"
    args = SimpleNamespace(causal_streaming_jsonl=path, batch_size=2)
    val = SimpleNamespace(days=[0], reference=lambda _: "hello")
    row = {
        "day": 0,
        "trial_id": 0,
        "ref": "hello",
        "hyp": "hello",
        "emission_ms": [320],
        "emission_windows": [[0, 16, 0]],
    }

    def call(flush):
        return gap.stream_rows(None, None, val, [0], {}, args, "cpu", flush, "test")

    write_archive(path, [row], 320)
    saved, policy, digest = call(320)
    assert saved == [row] and policy == "unconstrained"
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="final_flush_pad_ms"):
        call(0)

    def replay(*args, final_flush_pad_ms, record_emission_windows, **kwargs):
        assert final_flush_pad_ms == 320 and record_emission_windows
        return None, None, {"unconstrained": [row]}, None

    monkeypatch.setattr(gap.streaming, "evaluate_chunk_size", replay)
    write_archive(path, [{k: v for k, v in row.items() if k != "emission_windows"}], 320)
    with pytest.raises(ValueError, match="final_flush_pad_ms"):
        call(319.999)
    assert call(320)[0] == [row]


def test_trimmed_final_emission_and_capacity_statistics(monkeypatch, tmp_path):
    args, causal, tok = prepare_analysis_cli(monkeypatch, tmp_path, flush_ms=80)
    args.causal_streaming_jsonl = tmp_path / "archive" / "chunk_320_unconstrained.jsonl"
    args.horizons_ms = "0,640,inf"
    causal.neural_capacity = 80
    refs = ["Hello world today", "Good morning now"]
    off = [
        {"day": i, "trial_id": i, "ref": ref, "hyp": hyp}
        for i, (ref, hyp) in enumerate(zip(refs, ["Hello now morning", refs[1]]))
    ]
    monkeypatch.setattr(gap.fd, "predictions", lambda *args: off)
    trim = gap.streaming.CausalOverflowTrim(max_bins=80, lead_quanta=0)
    trim.observe(0, 16, 1.0)
    trim.observe(16, 32, 0.0)
    start, pad = trim.window(85, 4, final=True)
    assert (start, pad) == (16, 4)
    rows = [
        r
        | {
            "hyp": hyp,
            "emission_ms": [320, 640, end * 20],
            "emission_windows": [[0, 16, 0], [0, 32, 0], [s, end, p]],
        }
        for r, hyp, end, s, p in zip(
            off, ["Hello world morning", "Good morning today"], [80, 85], [0, start], [0, pad]
        )
    ]
    write_archive(args.causal_streaming_jsonl, rows, 80)

    target = tok("Good morning now", add_special_tokens=False).input_ids[-1]

    def causal_scores(xs, ids):
        score = torch.stack(
            [x[: causal.neural_capacity, 0].sum() + len(x[: causal.neural_capacity]) / 10 for x in xs]
        )
        logits = score.new_zeros(len(xs), ids.shape[1], 16)
        logits[:, :, target] = score[:, None]
        return logits

    monkeypatch.setattr(causal, "forward", causal_scores)
    gap.run(args)
    summary = json.loads((args.out / "summary.json").read_text())
    assert summary["archive_sha256"] == hashlib.sha256(args.causal_streaming_jsonl.read_bytes()).hexdigest()
    assert summary["policy_name"] == "unconstrained" and summary["silence_pool_bins"] == {"0": 24, "1": 24}
    strata = summary["strata"]
    assert [strata[k]["words"] for k in ("all_words", "within_capacity", "capacity_overflow")] == [6, 0, 6]
    assert strata["capacity_overflow"]["trials"] == 2
    assert strata["capacity_overflow"]["turnover"]["offline_only_correct"] == 1
    assert strata["within_capacity"]["turnover"]["offline_only_correct"] == 0
    assert sum(strata["capacity_overflow"]["recovery_buckets"].values()) == 1
    assert strata["within_capacity"]["paired_session_contrasts"]["horizon_inf_minus_640ms_log_odds"] is None
    assert strata["capacity_overflow"]["paired_session_contrasts"]["horizon_inf_minus_640ms_log_odds"]["sessions"] == 2
    assert set(strata["all_words"]["by_category"]) == set(gap.CATEGORIES)
    with (args.out / "per_word_attribution.csv").open() as f:
        words = list(csv.DictReader(f))
    assert [w["capacity_overflow"] for w in words] == ["True"] * 6
    word = words[-1]
    assert word["live_window_start_bin"] == "16" and word["contrast_kind"] == "substitution"
    with gap.h5py.File(args.cache) as cache:
        x = gap.fd.CacheSplit(cache, "val").spikes(1)
        train = gap.fd.CacheSplit(cache, "train")
        pool = gap.silence_pool(train, {i: [(160, 320)] for i in train.indices([1])}, 1)
        silence = torch.stack([pool.background(1, 85, draw) for draw in range(4)]).mean(0)
    expected = x[start:85, 0].sum().item() + (85 - start + pad) / 10 - math.log(15)
    wrong = x[:80, 0].sum().item() + 8 - math.log(15)
    assert float(word["causal_end_log_odds"]) == pytest.approx(expected, abs=1e-5)
    assert abs(expected - wrong) > 0.01
    with np.load(args.out / "showcase_trials.npz") as z:
        ig = torch.zeros(85)
        ig[start:] = x[start:, 0] - silence[start:, 0]
        np.testing.assert_allclose(z["trial_1/causal_ig"][-1], gap.patch_sum(ig), atol=2e-5)
    assert summary["ig_completeness_summary"]["n_evaluated"] == 8


def test_substitution_margin_and_five_recovery_buckets(monkeypatch, tmp_path):
    _, _, tok = prepare_analysis_cli(monkeypatch, tmp_path)
    target, competitor = [tok(w, add_special_tokens=False).input_ids[0] for w in ("Hello", "good")]

    def scores(xs, ids):
        signal = torch.stack([x[:, 0].sum() for x in xs])
        logits = signal.new_zeros(len(xs), ids.shape[1], 16)
        logits[:, :, target] = 2 * signal[:, None]
        logits[:, :, competitor] = signal[:, None] + 0.5
        return logits

    def attention(model, x, ids):
        return torch.zeros(ids.shape[1], len(x)), torch.zeros(1, ids.shape[1])

    def causal(xs, ids):
        return scores([t * 0 for t in xs], ids)

    monkeypatch.setattr(gap, "attention_maps", attention)
    hs = [0, 320, 640, 1280, 2560, math.inf]
    found = []
    expected = [(40, -1, None), (8, 1, 0), (35, 1, 640), (70, 1, 1280), (160, 1, math.inf)]
    for i, (impulse, amplitude, delta) in enumerate(expected):
        x = torch.zeros(176, 512)
        x[impulse, 0] = amplitude
        pool = gap.SessionSilence([torch.zeros_like(x)], x[0])
        off = {"trial_id": i, "ref": "Hello", "hyp": "Hello"}
        live = off | {"hyp": "good", "emission_ms": [320], "emission_windows": [[0, 16, 0]]}
        paths = tuple(gap.score_rows([r])[1] for r in (off, live))
        tokens, rows = gap.plans_for_trial(i, 0, "Hello", off, live, paths, tok, [(0, 320)], len(x), 256)
        gap.analyze_trial(rows, tokens, x, pool, (scores, causal), tok, hs, 3, True)
        r = rows[0]
        assert r["category"] == "offline_only_correct" and r["delta_star_ms"] == delta
        found.append(r["recovery_bucket"])
        payload = {}
        gap.showcase_trial(
            payload,
            i,
            rows,
            tokens,
            x,
            pool,
            (scores, causal),
            tok,
            "Hello",
            hs,
            SimpleNamespace(ig_steps=16, ig_max_steps=64, ig_baseline="donor_mean", batch_size=3),
        )
        assert (r["contrast_kind"], r["contrast_target"], r["contrast_competitor"]) == (
            "substitution",
            target,
            competitor,
        )
        assert payload[f"trial_{i}/margin_horizons"][0, -1] == pytest.approx(amplitude - 0.5)
        assert payload[f"trial_{i}/offline_ig"].sum() == pytest.approx(amplitude)
    assert found == list(gap.RECOVERY_BUCKETS)

    deleted = off | {"hyp": "", "emission_ms": [], "emission_windows": []}
    paths = tuple(gap.score_rows([row])[1] for row in (off, deleted))
    tokens, rows = gap.plans_for_trial(i, 0, "Hello", off, deleted, paths, tok, [(0, 320)], len(x), 128)
    gap.analyze_trial(rows, tokens, x, pool, (scores, causal), tok, hs, 3, False)
    assert rows[0]["capacity_overflow"] and rows[0]["live_window_start_bin"] is None
    assert rows[0]["causal_end_log_odds"] is None and "recovery_bucket" not in rows[0]
    stats = gap.stratum_statistics(rows, ["fam_gt_320ms"], 20)
    assert stats["turnover"]["offline_only_correct"] == stats["offline_only_without_bucket"] == 1
    assert sum(stats["recovery_buckets"].values()) == 0


def test_session_paired_contrasts_and_monte_carlo_sign_flips():
    rows = []
    for day in range(31):
        for j, kind in enumerate(("both_correct", "offline_only_correct")):
            if day == 30 and j:
                continue
            # Unequal word counts across days must not change the session weights.
            rows.extend(
                [
                    {
                        "day": day,
                        "trial_id": day,
                        "category": kind,
                        "fam_gt_320ms": (day + j) / 32,
                        "fam_gt_1280ms": j / 2,
                        "horizon_inf_minus_640ms_log_odds": 1.0,
                    }
                ]
                * (day + 1)
            )
    keys = ["fam_gt_320ms", "fam_gt_1280ms", "horizon_inf_minus_640ms_log_odds"]
    stats = gap.stratum_statistics(rows, keys, 50000)
    both = stats["by_category"]["both_correct"]["fam_gt_320ms"]
    assert both["sign_flip_p"] is None and both["mean"] == pytest.approx(15 / 32)
    only = stats["by_category"]["offline_only_correct"]["fam_gt_320ms"]
    assert only["sessions"] == 30 and only["mean"] == pytest.approx(15.5 / 32)
    assert only["ci95"][0] < only["mean"] < only["ci95"][1]
    contrast = stats["paired_session_contrasts"]["offline_only_correct_minus_both_correct_fam_gt_320ms"]
    assert contrast["sessions"] == 30 and contrast["sign_flip_method"] == "monte_carlo"
    assert contrast["ci95"] == [1 / 32, 1 / 32] and contrast["sign_flip_p"] == 1 / 50001
    horizon = stats["paired_session_contrasts"]["horizon_inf_minus_640ms_log_odds"]
    assert horizon["sessions"] == 31 and horizon["sign_flip_p"] == 1 / 50001
    exact = gap.summarize_sessions({0: 0.5, 1: 0.5, 2: 0.5}, 50, paired=True)
    assert exact["sign_flip_method"] == "exact" and exact["sign_flip_p"] == 0.25


def test_ig_doubles_until_valid_or_capped_and_reports_final_errors():
    x, base = torch.ones(1, 1, dtype=torch.double), torch.zeros(1, dtype=torch.double)
    args = SimpleNamespace(ig_steps=16, ig_max_steps=75, batch_size=7)
    rows = []
    for power, scale, steps in [(24, 1, 32), (64, 1, 64), (500, 1, 75), (120, 0.24, 16), (1, 0.25, 16)]:
        r = {}

        def score(z):
            return scale * z.pow(power).sum((1, 2))

        gap.checked_ig(score, x, [base], args, r, "offline")
        assert r["offline_ig_margin_change"] == scale and r["offline_ig_steps"] == steps
        rows.append(r)
    stats = gap.ig_completeness_summary(rows)
    errors = [r["offline_ig_completeness_error"] for r in (rows[0], rows[1], rows[2], rows[4])]
    assert errors[0] < 0.05 and errors[1] <= 0.05 < errors[2]
    assert stats["n_evaluated"] == 5 and stats["n_nontrivial_margin"] == 4
    assert stats["n_valid"] == 4 and stats["frac_valid"] == 4 / 5
    assert [r["ig_valid"] for r in rows] == [True, True, False, True, True]
    assert [
        stats[k] for k in ("median_rel_err", "p95_rel_err", "max_rel_err", "frac_le_005")
    ] == pytest.approx([np.median(errors), np.percentile(errors, 95), max(errors), 3 / 4])

def test_select_showcase_uses_margin_gate_then_largest_fallback():
    def word(tid, margin, horizon):
        return dict(trial_id=tid, offline_margin_change=margin, delta_star_ms=horizon)
    weak, best, local = word(0, 0.05, math.inf), word(1, -1.5, 640), word(2, 2, 0)
    assert gap.select_showcase([weak, best, local]) is best
    runner = word(3, -1.4, None)
    assert gap.select_showcase([weak, runner]) is runner
    assert gap.select_showcase([]) is None


def test_expected_ig_averages_paths_and_endpoint_scores():
    x = torch.tensor([[2., 1.]], dtype=torch.double)
    bases = [torch.tensor([[v, -v]], dtype=x.dtype) for v in (-1., 0., 1., 2.)]
    row = {}
    score = lambda z: z.square().sum((1, 2))
    ig = gap.checked_ig(score, x, bases, SimpleNamespace(ig_steps=16, ig_max_steps=64, batch_size=2), row, "offline")
    expected = x.square() - torch.stack(bases).square().mean(0)
    torch.testing.assert_close(ig, expected)
    assert row["offline_ig_margin_change"] == expected.sum().item() and row["ig_valid"]


def test_mirror_buckets_measure_offline_gain_from_cutting_future(monkeypatch, tmp_path):
    _, _, tok = prepare_analysis_cli(monkeypatch, tmp_path)
    monkeypatch.setattr(gap, "attention_maps", lambda _, x, ids: (torch.zeros(ids.shape[1], len(x)), torch.zeros(1, ids.shape[1])))
    target = tok("Hello", add_special_tokens=False).input_ids[0]

    def logits(xs, ids):
        values = torch.stack([z[:, 0].sum() for z in xs])
        scores = values.new_zeros(len(xs), ids.shape[1], 16)
        scores[:, :, target] = values[:, None]
        return scores

    bucket_rows = []
    for tid, (early, late, bucket) in enumerate([
        (1, -2, "delta_star_0ms"), (-2, 1, "never_recovers_half"), (2, 1, "no_positive_causal_edge")
    ]):
        x = torch.zeros(64, 512)
        x[1, 0], x[52, 0] = early, late
        pool = gap.SessionSilence([torch.zeros_like(x)], x[0])
        live = dict(trial_id=tid, ref="Hello", hyp="Hello", emission_ms=[320], emission_windows=[[0,16,0]])
        off = live | {"hyp": "good"}
        paths = tuple(gap.score_rows([r])[1] for r in (off, live))
        tokens, rows = gap.plans_for_trial(tid, 0, "Hello", off, live, paths, tok, [(0,320)], 64, 128)
        gap.analyze_trial(rows, tokens, x, pool, (logits, lambda xs, ids: logits([z*0 for z in xs], ids)), tok, [0,320,math.inf], 3, False)
        assert rows[0]["causal_only_recovery_bucket"] == bucket
        bucket_rows.extend(rows)
    stats = gap.stratum_statistics(bucket_rows, [], 20)
    assert sum(stats["recovery_buckets"].values()) == 0
    assert sum(stats["causal_only_recovery_buckets"].values()) == 3
    assert stats["causal_only_zero_ms"] == {"offline_improved_at_0ms": 1, "offline_below_causal_at_0ms": 1}


def test_offline_beam_search_recovers_second_path_and_preserves_cohort(monkeypatch):
    backbone = _make_tiny_backbone()
    model = gap.fd.FettuccineWhisper(backbone, widths=TINY_WIDTHS, in_channels=TINY_IN_CHANNELS).eval()
    eos = backbone.config.eos_token_id
    # Force the initially second-best token to win after one more expansion.
    def logits(_module, inputs, output):
        z = output.logits
        with torch.no_grad():
            z.fill_(-30.)
            last = inputs["decoder_input_ids"][:, -1]
            z[:, -1, 1] = 0.0
            z[:, -1, 2] = -0.1
            z[last == 1, -1, :eos+1] = 0.0
            z[last == 2, -1, eos] = 30.0
        return output
    h = backbone.register_forward_hook(lambda m, a, kw, o: logits(m, kw, o), with_kwargs=True)
    try:
        tok = SimpleNamespace(prefix_tokens=[backbone.config.decoder_start_token_id], decode=lambda ids: " ".join(map(str, ids)))
        val = SimpleNamespace(spikes=lambda i: torch.zeros(32+i, TINY_IN_CHANNELS), days=[5,6], reference=lambda i: str(i))
        def decode(size):
            return gap.offline_predictions(model, tok, val, [1,0], 2, torch.device("cpu"), 2, size, 0.6)
        greedy, beam = decode(1), decode(2)
        assert [r["hyp"] for r in beam] == ["2", "2"]
        assert all(r["hyp"].startswith("1") for r in greedy)
        assert [(r["trial_id"], r["day"], r["ref"]) for r in beam] == [(1,6,"1"),(0,5,"0")]
    finally:
        h.remove()

def test_matching_beam_archive_and_pool_mean_option(tmp_path, monkeypatch):
    args, _, _ = prepare_analysis_cli(monkeypatch, tmp_path)
    args.ig_baseline = "pool_mean"
    args.offline_beam_size = 2
    args.offline_beam_len_pen = 0.75
    args.causal_streaming_jsonl = tmp_path / "archive" / "chunk_320_unconstrained.jsonl"
    live = [json.loads(line) for line in (tmp_path / args.causal_streaming_jsonl.name).read_text().splitlines()]
    for row in live:
        row["emission_windows"] = [[0, ms // 20, 0] for ms in row["emission_ms"]]
    write_archive(args.causal_streaming_jsonl, live, 0)
    summary_path = args.causal_streaming_jsonl.with_name("summary.json")
    meta = json.loads(summary_path.read_text())
    meta["config"] = dict(beam_size=2, beam_len_pen=0.75, beam_on_final_only=False)
    meta["max_tokens"] = 48
    summary_path.write_text(json.dumps(meta))
    # The checkpoint summary is the historical greedy reference, independent of this beam run.
    (args.offline_ckpt_dir / "summary.json").write_text(json.dumps({"val": {"wer": 0.125}}))
    result = gap.run(args)
    assert result["beam_settings_matched"] is True
    assert result["causal_decode"] == meta["config"] | {"max_tokens": 48}
    assert result["offline_max_tokens"] == 5
    assert result["offline"]["trials"] == 2 and result["offline"]["words"] == 6
    assert result["ig_draws"] == 1 and result["showcase_horizon_draws"] == 5
