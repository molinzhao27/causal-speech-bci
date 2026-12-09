from pathlib import Path
import json
import sys

import h5py
import numpy as np
import pytest
from scipy.io import savemat
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import eval_conversational_streaming as ev
from bit_experiments import kunz_listening as kunz
from bit_experiments.causal_online_scaler import AllFrameEMAScaler, TurnGatedFixedMixScaler, detector_states
from bit_experiments.conversational_streaming import Observation
from bit_experiments.continuous_sequence_stats import multi_seed_summary, sign_flip


def sample_turn(rng, pre=180, post=110):
    labels = np.repeat([0, 1, 2, 1, 3], [pre, 72, 35, 128, post])
    x = rng.normal(0, 1, size=(len(labels), 6)) + np.array([0.0, 2.0, 0.4, -0.3])[labels, None]
    return x, labels


def trained():
    rng = np.random.default_rng(118)
    scaler = TurnGatedFixedMixScaler(6)
    for _ in range(10):
        scaler.finalize_turn(*sample_turn(rng))
    return scaler


def test_future_frame_perturbation_bit_parity():
    a = trained()
    x, _ = sample_turn(np.random.default_rng(93))
    y = x.copy()
    y[151:] = 100
    before = a.transform(x)
    np.testing.assert_array_equal(before[:151], a.transform(y)[:151])
    np.testing.assert_array_equal(before, np.vstack([a.transform(chunk) for chunk in np.array_split(x, 11)]))


def checked_transform(scaler, frames):
    # Read the past fit before invoking transform; a chunk-dependent fit must disagree.
    expected = np.clip((frames - scaler.mu_star) / scaler.sigma_star,
                       -scaler.clip_val, scaler.clip_val).astype(np.float32)
    actual = scaler.transform(frames)
    np.testing.assert_array_equal(actual, expected)
    return actual


def test_applied_statistics_current_text_grouped_r2():
    rng = np.random.default_rng(34)
    predictors, applied, blocks = [], [], []
    for b in range(12):
        scaler = trained()
        for _ in range(90):
            words, phonemes_per_word = rng.integers(1, 15), rng.uniform(2, 5)
            predictors.append([words, words * phonemes_per_word, phonemes_per_word])
            blocks.append(b)
            x, labels = sample_turn(rng)
            # The current raw signal really does depend on the current text.
            x += 0.2 * words
            # Two unclipped probes identify the affine transform actually applied to the turn.
            x[:2] = [[2.0] * 6, [3.0] * 6]
            z = checked_transform(scaler, x)
            sd = 1.0 / (z[1] - z[0])
            applied.append(np.r_[x[0] - z[0] * sd, np.log(sd)])
            scaler.finalize_turn(x, labels)
    blocks = np.asarray(blocks)
    x, y = np.array(predictors), np.array(applied)
    predictions = np.empty_like(y)
    for b in np.unique(blocks):
        x[blocks == b] -= x[blocks == b].mean(0)
        y[blocks == b] -= y[blocks == b].mean(0)
    for b in np.unique(blocks):
        hold = blocks == b
        coef = np.linalg.lstsq(x[~hold], y[~hold], rcond=None)[0]
        predictions[hold] = x[hold] @ coef
    r2 = 1 - ((y - predictions) ** 2).sum(0) / (y**2).sum(0)
    assert max(r2) <= 0.01


@pytest.mark.parametrize("seconds", [60, 300])
def test_long_idle_and_listening_freeze(seconds):
    scaler = trained()
    rng = np.random.default_rng(21)
    x, _ = sample_turn(rng)
    baseline = checked_transform(scaler, x)
    stress = AllFrameEMAScaler(6, prior=(scaler.mu_star, scaler.sigma_star**2))
    idle = rng.normal(-4, 0.4, size=(seconds * 50, 6))
    checked_transform(scaler, idle)
    stress.transform(idle)
    np.testing.assert_array_equal(scaler.transform(x), baseline)
    assert (stress.transform(x[:16]) - baseline[:16]).mean() > 3


def test_five_back_to_back_vs_spaced():
    a, b = trained(), trained()
    rng = np.random.default_rng(42)
    for _ in range(5):
        x, labels = sample_turn(rng)
        checked_transform(b, rng.normal(-5, 3, size=(2500, 6)))
        for mask in (labels == 1, labels != 1):
            assert abs(checked_transform(a, x[mask]).mean() - checked_transform(b, x[mask]).mean()) <= 0.05
        for scaler in (a, b):
            scaler.finalize_turn(x, labels)


def test_one_second_wake_shift():
    rng = np.random.default_rng(42)
    groups = [TurnGatedFixedMixScaler(6) for _ in range(3)]
    for _ in range(10):
        x, labels = sample_turn(rng, pre=210)
        for scaler, shift in zip(groups, (0, 50, 100)):
            scaler.finalize_turn(x[shift:], labels[shift:])
    probe, _ = sample_turn(rng)
    means = [s.transform(probe).mean() for s in groups]
    assert max(abs(np.array(means) - means[1])) <= 0.02


def test_endpoint_padding_two_vs_six_seconds():
    rng = np.random.default_rng(3)
    a, b = (TurnGatedFixedMixScaler(6) for _ in range(2))
    for _ in range(10):
        x, labels = sample_turn(rng, post=300)
        x[-190:] -= 12
        a.finalize_turn(x[:-200], labels[:-200])
        b.finalize_turn(x, labels)
    probe, _ = sample_turn(rng)
    assert abs(a.transform(probe).mean() - b.transform(probe).mean()) <= 0.02


def test_willett_blends_mean_and_sd_and_pools_total_variance():
    s = TurnGatedFixedMixScaler(1, state_weights=(0.53, 0.47), min_class_bins=2, prior=([3.0], [16.0]))
    x, labels = np.array([[0.0], [2.0], [7.0], [11.0]]), np.array([0, 0, 1, 1])
    mu = 0.53 + 0.47 * 9
    sd = np.sqrt(0.53 * (1 + (1 - mu) ** 2) + 0.47 * (4 + (9 - mu) ** 2))
    for i in range(1, 11):
        s.finalize_turn(x, labels)
        np.testing.assert_allclose(s.mu_star, (10 - i) * 0.3 + i * mu / 10)
        np.testing.assert_allclose(s.sigma_star, (10 - i) * 0.4 + i * sd / 10)
    for _ in range(10):
        s.finalize_turn(np.array([[19.0], [21.0]]), np.array([0, 0]))
    assert len(s.history) == 10 and s.n_completed == 20
    np.testing.assert_allclose(s.class_mean[:, 0], [20, 9])
    np.testing.assert_array_equal(detector_states([0, 1, 0, 1, 0], 4), [0, 1, 2, 1, 3])
    np.testing.assert_array_equal(detector_states([0, 1, 0, 1, 0], 2), [1, 0, 1, 0, 1])


def mat_file(tmp, name, channels=256, permute=False, second_offset=0):
    ids = kunz.BLOCKS[name]
    size = 641
    edges = np.array([0, size])
    x = np.tile((np.arange(2 * size) % 9)[:, None], (1, channels)).astype(float)
    x[size:] += second_offset
    starts = np.concatenate([b + np.array([1, 161, 321, 481]) for b in edges])
    sets, names, cues = np.empty((1, 4), object), np.empty((1, 4), object), np.empty((1, 2), object)
    for i, label in enumerate(("i6v", "M1", "55b", "s6v")):
        sets[0, i] = np.arange(64 * i + 1, 64 * i + 65)
        names[0, i] = label
    if permute:
        sets[0, 0] = sets[0, 0][::-1]
    cues[0, 0], cues[0, 1] = "day", "DO_NOTHING"
    path = tmp / f"t15.2024.04.07_{name}_raw.mat"
    savemat(
        path,
        dict(
            binSize=10,
            binnedTX=x,
            spikePow=x + 3,
            blockNum=np.repeat(ids, size),
            chanSetNames=names,
            chanSets=sets,
            trialCues=[1, 2, 1, 2] * 2,
            cueList=cues,
            delayTrialEpochs=np.c_[starts, starts + 63],
            goTrialEpochs=np.c_[starts + 64, starts + 127],
        ),
    )
    return path


def test_kunz_block_continuous_rebin_and_past_only_norm(tmp_path):
    a = kunz.load_blocks(mat_file(tmp_path, "attempted"), "attempted")
    b = kunz.load_blocks(mat_file(tmp_path, "listening", second_offset=100), "listening")
    assert len(b[6].raw) == len(b[15].raw) == 320
    np.testing.assert_allclose(b[6].raw[0, [0, 256]], [1, 3.5])
    np.testing.assert_allclose(b[15].raw[0, [0, 256]], [205, 105.5])
    assert b[6].trials[1] == kunz.Trial(6, 80, 112, 144, "") and b[6].trials[1].is_do_nothing
    moments = kunz.attempted_stats(a, "past_block12")
    rows = kunz.normalized_blocks(b, a, "past_block12")
    assert rows[6][1]["uses_later_block_stats"] and not rows[15][1]["uses_later_block_stats"]
    b[15].raw[:] += 133
    a[19].raw[:] += 41
    np.testing.assert_array_equal(moments, kunz.attempted_stats(a, "past_block12"))
    np.testing.assert_array_equal(rows[6][0], kunz.normalized_blocks(b, a, "past_block12")[6][0])
    for mode in kunz.SCALERS:
        assert np.isfinite(kunz.normalized_blocks(b, a, mode)[15][0]).all()
    with pytest.raises(ValueError, match="256 TX"):
        kunz.load_blocks(mat_file(tmp_path, "listening", channels=128), "listening")
    with pytest.raises(ValueError, match="channel order"):
        kunz.load_blocks(mat_file(tmp_path, "listening", permute=True), "listening")
    with pytest.raises(ValueError, match="T15"):
        kunz.load_blocks(tmp_path / "t12.2024.04.07_listening_raw.mat", "listening")


class Backend:
    eos = 3

    def reset(self):
        pass

    def activity(self, raw):
        return [float(raw[-16:, 0].mean() > 0.4)] * 2

    def decode(self, raw, time_bin, *, final=False):
        return Observation(("day",), (0.9,), 1, 3, 0.0)


class Reviser:
    def revise(self, clip, *, live_words):
        return [("day", 0.8)]


class Split:
    days = np.repeat(range(3), [3, 4, 3])
    in_channels = 512
    dataset = "brandman_2024_text"
    offsets = np.arange(11) * 96

    def indices(self, days):
        return np.flatnonzero(np.isin(self.days, days)).tolist()

    def spikes(self, i):
        x = torch.zeros(96, self.in_channels)
        x[32:64] = 1
        return x

    def signature(self):
        return "val-hash"

    def reference(self, i):
        return "day" if self.days[i] != 1 else "day feel"


def options(tmp, suites):
    return ev.parser().parse_args(
        [
            "--val-only",
            "--checkpoint-dir",
            str(tmp),
            "--cache",
            str(tmp / "c.h5"),
            "--alignments",
            str(tmp / "a"),
            "--out",
            str(tmp / "out"),
            "--suites",
            suites,
            "--wake-mode",
            "ctc_gated_decoder",
            "--eos-hold-quanta",
            "1",
            "--w-preroll",
            "32",
            "--tail-sec",
            ".64",
            "--device",
            "cpu",
        ]
    )


def setup_run(args, split, monkeypatch):
    with h5py.File(args.cache, "w"):
        pass
    manifest = dict(past=[0, 1, 2], val_index_sha256="val")
    info = dict(dataset=split.dataset, in_channels=split.in_channels, lookahead_bins=0, manifest=manifest)
    monkeypatch.setattr(ev.fd, "CacheSplit", lambda *args, **kw: split)
    monkeypatch.setattr(ev.fd, "verify_manifest", lambda *a: None)
    monkeypatch.setattr(ev.fd, "read_run_info", lambda *a: info)
    monkeypatch.setattr(ev.fd, "load_checkpoint", lambda *a: ({"manifest": manifest, "model": {}}, "hash"))
    iv = {i: [(640, 1280)] for i in range(10)}
    monkeypatch.setattr(
        ev.align,
        "load_and_verify_alignments",
        lambda *a, **kw: ({"train": iv, "val": iv}, {"npz_sha256": "a"}),
    )

    class Model(torch.nn.Module):
        prefix_sink_bins = 0

        def configure(self, *a, **kw):
            pass

    monkeypatch.setattr(ev.cw, "load_causal_model", lambda *a: (Model(), None))
    monkeypatch.setattr(ev.cw, "restore", lambda *a: None)
    calls = []
    monkeypatch.setattr(ev, "Decoder", lambda *a: Backend())

    def calibrate(*a, **kw):
        calls.append(1)
        return {"threshold": 0.35}

    monkeypatch.setattr(ev, "calibrate_ctc", calibrate)
    return calls


def test_full_seq_multi_seed_session_bootstrap_not_perm_sem(tmp_path, monkeypatch):
    args = options(tmp_path, "full_seq")
    split = Split()
    calls = setup_run(args, split, monkeypatch)
    result = ev.run(args)
    assert len(calls) == 1
    rows = [json.loads(line) for line in (args.out / "trials.jsonl").read_text().splitlines()]
    for seed in (42, 43, 44):
        group = [r for r in rows if r["ordering_seed"] == seed]
        assert sorted(i for r in group for i in r["trial_ids"]) == list(range(10))
        assert all(all(split.days[i] == r["day"] for i in r["trial_ids"]) for r in group)
    est = result["multi_seed_summary"]["estimates"][0]
    assert len({tuple(r["trial_ids"]) for r in rows if r["day"] == 1}) > 1
    assert est["sessions"] == 3 and est["resamples"] == 10000
    summary = est["live_delivered_turn_wer"]
    ratios = [
        sum(r["live_delivered_turn_edits"] for r in rows if r["ordering_seed"] == s) / 14
        for s in (42, 43, 44)
    ]
    assert [r["ordering_seed"] for r in rows[:3]] == ["recorded"] * 3
    assert est["order_key"] == "cache_index"
    assert summary["mean"] == sum(r["live_delivered_turn_edits"] for r in rows if r["primary"]) / 14
    assert summary["ordering_mean"] == pytest.approx(np.mean(ratios))
    assert summary["ordering_sd"] == pytest.approx(np.std(ratios, ddof=1))
    assert summary["ordering_min"] == min(ratios) and summary["ordering_max"] == max(ratios)
    assert summary["session_bootstrap_ci95"][1] > summary["session_bootstrap_ci95"][0]
    assert "ci95_t" not in (args.out / "summary.json").read_text()
    assert sign_flip([1, 2, 3]) == 0.25


@pytest.mark.parametrize("revise", [False, True])
def test_listening_splice_4arm_paired_structure_and_gap_accounting(tmp_path, revise):
    args = options(tmp_path, "listening_splice_4arm")
    args.seeds, args.listening_turn_sec = "42", 1.28
    args.w_reviser_preroll, args.reviser_min_lead_bins = 32, 0
    data = {k: kunz.load_blocks(mat_file(tmp_path, k), k) for k in ("attempted", "listening")}
    for block in data["attempted"].values():
        for t in block.trials:
            if not t.is_do_nothing:
                block.raw[t.go_bin : t.end_bin] += 100
    backend = Backend()
    if revise:
        backend.reviser = Reviser()
    rows = list(
        ev.sequence_rows(
            Split(),
            [0, 1, 2],
            {i: [(640, 1280)] for i in range(10)},
            backend,
            args,
            {"listening_splice_4arm"},
            data,
            None,
        )
    )
    for day, ordering in ((d, s) for d in range(3) for s in ("recorded", 42)):
        paired = [r for r in rows if r["day"] == day and r["ordering_seed"] == ordering]
        assert [r["arm"] for r in paired] == list(ev.SPLICE_ARMS)
        assert all(
            (r["trial_ids"], r["gap_spans"], r["boundaries"])
            == (paired[0]["trial_ids"], paired[0]["gap_spans"], paired[0]["boundaries"])
            for r in paired
        )
        assert paired[0]["gap_wakes"] == 0
        positive = paired[-1]
        assert positive["gap_wakes"] > 0 and positive["gap_gate_above"] > 0
        assert positive["revised_listening_fwpm"] == 3000 * positive["gap_final_words"] / positive["gap_bins"]
        assert positive["gap_turns"] > 0 and positive["extra_turns"] >= positive["gap_turns"]
        for r in paired:
            assert all(sum(b-a for _, a, b in pieces) == 64 for pieces in r["gap_segment_uses"])
            if r["arm"] in ev.SPLICE_ARMS[1:3]:
                assert not r["uses_later_block_stats"]
                assert all(key.startswith("15/") for pieces in r["gap_segment_uses"] for key, _, _ in pieces)
            if r["arm"] == "C_kunz_listening":
                assert all([b-a for _, a, b in pieces] == [64] for pieces in r["gap_segment_uses"])
            assert sum(v["bins"] for v in r["source_exposure"].values()) == r["gap_bins"]
            assert sum(v["revised_words"] for v in r["source_exposure"].values()) == r["gap_final_words"]
    summary = multi_seed_summary(rows)
    assert [c["contrast"] for c in summary["paired_contrasts"] if c["contrast"] != "revised_minus_live"] == [
        "seam_effect",
        "listening_effect",
    ]
    assert all(0 < c["delivered_turn_wer"]["session_sign_flip_p"] <= 1 for c in summary["paired_contrasts"])
    assert len(ev.summarize_source_segments(rows)) == 4


def test_multi_gap_wake_attribution_includes_pending_and_revised():
    turns = [
        dict(wake_bin=16, end_bin=64, live_words=[("late", 1.0, 64)], words=[("late", 1.0, 64)]),
        dict(wake_bin=80, end_bin=96, live_words=[("a", 1.0, 96)], words=[("a", 1.0, 96), ("b", 1.0, 96)]),
    ]
    r = ev.gap_metrics(
        turns,
        [("x", 1.0, 48)],
        [("wake", 16), ("wake", 80), ("wake", 96)],
        [],
        dict(speaking=[False] * 8, gate=[0] * 8),
        [(32, 48), (64, 96)],
        128,
        0.5,
    )
    assert r["gap_live_words"] == 2 and r["gap_final_words"] == 3 and r["gap_wakes"] == 2
    assert r["listening_revised_fwpm"] == 187.5


def test_zero_prohibited_terminology():
    for relative in (
        "AGENTS.md",
        "scripts/eval_conversational_streaming.py",
        "src/bit_experiments/continuous_sequence_stats.py",
        "src/bit_experiments/causal_online_scaler.py",
        "src/bit_experiments/kunz_listening.py",
        "tests/test_listening_and_causal_scaler.py",
    ):
        assert ("ora" + "cle") not in (ROOT / relative).read_text().lower()


@pytest.mark.parametrize("kind", ["none", "turn_gated_fixed_mix", "all_frame_ema"])
def test_standalone_control_precedes_passive_and_rolling_stress(tmp_path, kind):
    args = options(tmp_path, "passive_listening")
    args.causal_scaler = kind
    args.ctc_thresh = 0.2
    data = {k: kunz.load_blocks(mat_file(tmp_path, k), k) for k in kunz.BLOCKS}
    rows = ev.run_isolated(data, Backend(), args)
    assert rows[0]["behavior"] == "attempted"
    primary = [r for r in rows if r.get("primary")]
    assert len(primary) == 1 and primary[0]["block_ids"] == [15]
    primary = primary[0]
    assert not primary["uses_later_block_stats"] and len(primary["listening_within_trial_gate_profile"]) == 4
    assert 0 <= primary["attempted_vs_listening_gate_auroc"] <= 1
    attempt = [r for r in rows if r["behavior"] == "attempted" and r["scope"] == "pooled"][0]
    assert attempt["criteria"]["status"] == "post_hoc" and 0 <= attempt["attempted_cued_exact_acc"] <= 1
    listening = [r for r in rows if r["behavior"] == "listening" and r["scope"] == "pooled"]
    assert all(r["listening_sec"] == 12.8 for r in listening)
    assert {r["threshold_row"] for r in listening} == {"train_calibrated", "fixed_035"}
    assert {r["scaler"] for r in listening} == set(kunz.SCALERS) | ({kind} if kind != "none" else set())
    json.dumps(rows, allow_nan=False)


def test_recorded_pieces_exhaust_before_reuse():
    rng = np.random.default_rng(0)
    pool = kunz.SegmentPool([(str(i), np.full((6, 1), i)) for i in range(3)], rng)
    a, first = pool.take(5)
    b, second = pool.take(13)
    assert np.array_equal(np.bincount(np.concatenate([a, b]).ravel()), [6] * 3)
    assert all(n == 1 for n in pool.counts.values()) and first[-1][0] == second[0][0]
    pool.take(5)
    assert sorted(pool.counts.values()) == [1, 1, 2]


def test_raw_scaler_uses_endpoints_and_holds_known_playback(tmp_path):
    args = options(tmp_path, "full_seq")
    x = torch.ones(160, 6)
    for spans, expected in (([], 5), ([(0, 160)], 0)):
        s = TurnGatedFixedMixScaler(6, min_class_bins=1)
        trace = dict(gate=[], speaking=[])
        ev.replay(
            x,
            Backend(),
            args,
            "ctc_gated_decoder",
            "rolling_controller",
            trace=trace,
            scaler=s,
            partner_spans=spans, allow_scaler_update=True,
        )
        if expected:
            assert s.n_completed >= 1
        else:
            assert s.n_completed == 0
            np.testing.assert_array_equal(s.mu_star, np.zeros(6))


def write_raw_fixture(raw, split, kind):
    raw.attrs.update(dataset=split.dataset, val_index_sha256=split.signature(),
                     feature_space="raw", raw_input_kind=kind)
    for day in sorted(set(split.days)):
        raw[f"prior/{day}/mean"] = np.zeros(split.in_channels)
        raw[f"prior/{day}/variance"] = np.ones(split.in_channels)
        raw[f"prior/{day}"].attrs.update(prior_source_split="earlier_train_or_past_block",
                                         max_source_day=day, val_index_sha256=split.signature())
    for i in range(len(split.days)):
        raw[f"val/{i}"] = Split.spikes(split, i).numpy()


@pytest.mark.parametrize("scaler", ["turn_gated_fixed_mix", "all_frame_ema"])
def test_run_rejects_tx_only_512_channel_checkpoint(tmp_path, monkeypatch, scaler):
    args = options(tmp_path, "full_seq")
    args.causal_scaler, args.raw_val_h5 = scaler, tmp_path / "raw.h5"
    calls = setup_run(args, Split(), monkeypatch)
    with h5py.File(args.raw_val_h5, "w") as raw:
        raw.attrs["raw_input_kind"] = "reconstructed_tx_only"
    with pytest.raises(ValueError, match="512-channel.*TX and SBP.*reconstructed_tx_only"):
        ev.run(args)
    assert not calls and not args.out.exists()


def test_run_native_t12_summary_exposes_completed_turns(tmp_path, monkeypatch):
    split = Split()
    split.dataset, split.in_channels = "willett_2023_text", 256
    args = options(tmp_path, "full_seq")
    args.causal_scaler, args.raw_val_h5 = "turn_gated_fixed_mix", tmp_path / "raw.h5"
    args.w_preroll, args.eos_hold_quanta, args.tail_sec = 144, 5, 2.56
    setup_run(args, split, monkeypatch)
    with h5py.File(args.raw_val_h5, "w") as raw:
        write_raw_fixture(raw, split, "native_20ms")
    ev.run(args)
    result = json.loads((args.out / "summary.json").read_text())
    estimates = {e["suite"]: e for e in result["multi_seed_summary"]["estimates"]}
    rows = [json.loads(s) for s in (args.out / "trials.jsonl").read_text().splitlines()]
    for suite, estimate in estimates.items():
        assert estimate["tx_only"] is False
        assert estimate["scaler_updates"] == (10 if suite == "full_seq" else 0)
        recorded = estimate["per_ordering"]["recorded"]
        for key in ("scaler_updates", "scaler_class_bins", "per_session"):
            assert estimate[key] == recorded[key]
        for seed, ordering in estimate["per_ordering"].items():
            matched = [r for r in rows if r["suite"] == suite and str(r["ordering_seed"]) == seed]
            assert ordering["scaler_updates"] == sum(r.get("scaler_updates", 0) for r in matched)
            for cls, bins in ordering["scaler_class_bins"].items():
                assert bins == sum(r["scaler_class_bins"][cls] for r in matched)
            for r in matched:
                session = ordering["per_session"][str(r["day"])]
                assert session == dict(scaler_updates=r.get("scaler_updates", 0),
                                       scaler_class_bins=r.get("scaler_class_bins", {}), tx_only=False)
    assert set(estimates) == {"full_seq", "full_seq_released"}
    assert set(estimates["full_seq"]["scaler_class_bins"]) == {"word", "other"}


def test_splice_updates_with_production_preroll_and_hold(tmp_path):
    args = options(tmp_path, "listening_splice_4arm")
    args.w_preroll, args.eos_hold_quanta, args.tail_sec = 144, 5, 2.56
    args.seeds, args.listening_turn_sec, args.causal_scaler = "42", 1.28, "turn_gated_fixed_mix"
    data = {k: kunz.load_blocks(mat_file(tmp_path, k), k) for k in ("attempted", "listening")}
    # Silence the gate channel during playback so only user turns wake this decoder.
    for blocks in data.values():
        for block in blocks.values():
            block.raw[:, 0] = 0
    split = Split()
    with h5py.File(tmp_path / "raw.h5", "w") as raw:
        write_raw_fixture(raw, split, "native_20ms")
        rows = list(ev.sequence_rows(split, [0], {i: [(640, 1280)] for i in range(3)}, Backend(),
                                     args, {"listening_splice_4arm"}, data, raw))
    assert {r["arm"] for r in rows} == set(ev.SPLICE_ARMS)
    for r in rows:
        assert r["expected_turns"] == r["scaler_updates"] == 3


@pytest.mark.parametrize("playback", [False, True])
def test_turn_update_clips_only_partner_frames(tmp_path, playback):
    args = options(tmp_path, "listening_splice_4arm" if playback else "full_seq")
    args.w_preroll, args.eos_hold_quanta = 144, 5
    signals = {i: torch.zeros(97, 2) for i in range(2)}
    for x in signals.values():
        x[32:64, 0] = 1
    empty = torch.empty(0, 2)
    gap = torch.zeros(159, 2)
    gap[:, 1] = 100
    scaler = TurnGatedFixedMixScaler(2)
    row = ev.sequence_row([0, 1], {0: ["day"], 1: ["day"]}, signals, {0: 32, 1: 32},
                          [empty], [gap], torch.zeros(64, 2), Backend(), args, "ctc_gated_decoder",
                          scaler, playback=playback)
    assert row["scaler_updates"] == 2
    # Hold trimming drops the first 31 gap frames. The second preroll overlaps 96.
    gap_sums = [sum(sums[1] for _, sums, _ in turn) for turn in scaler.history]
    assert gap_sums == ([0, 0] if playback else [0, 9600])
    assert sum(row["scaler_class_bins"].values()) == 224 - (96 if playback else 0)


@pytest.mark.parametrize(("stop_token", "reason", "end"), [(4, "quiet_tail", 176), (3, "eos_hold", 128)])
def test_scaler_receives_exact_trimmed_nonplayback_frames(tmp_path, monkeypatch, stop_token, reason, end):
    class Stalled(Backend):
        def decode(self, raw, time_bin, **kw):
            return Observation(("day",), (.9,), 1, stop_token, 0.)

    args = options(tmp_path, "full_seq")
    args.w_preroll, args.eos_hold_quanta, args.quiet_tail_quanta = 144, 5, 8
    raw = torch.zeros(end, 2)
    raw[32:48, 0] = 1
    raw[:, 1] = torch.arange(end)
    scaler = TurnGatedFixedMixScaler(2)
    received = []
    finalize = scaler.finalize_turn
    def record(frames, labels):
        received.append(frames.copy())
        finalize(frames, labels)
    monkeypatch.setattr(scaler, "finalize_turn", record)
    turns, *_ = ev.replay(raw, Stalled(), args, "ctc_gated_decoder", "rolling_controller", scaler=scaler,
                          allow_scaler_update=True, partner_spans=[(5, 12), (47, 53), (62, 75)])
    assert [(t["end_bin"], t["endpoint_reason"]) for t in turns] == [(end, reason)]
    assert scaler.n_completed == len(received) == 1
    np.testing.assert_array_equal(received[0], torch.cat([raw[:5], raw[12:47], raw[53:62]]).numpy())


@pytest.mark.parametrize("kind", ["turn_gated_fixed_mix", "all_frame_ema"])
def test_full_sequence_native_validation_sidecar(tmp_path, kind):
    class NativeSplit(Split):
        in_channels = 256
        dataset = "willett_2023_text"

        def spikes(self, i):
            raise AssertionError("The raw arm must read the native matrices")

    val = NativeSplit()
    args = options(tmp_path, "full_seq")
    args.causal_scaler = kind
    args.seeds = "42"
    with h5py.File(tmp_path / "raw.h5", "w") as raw:
        write_raw_fixture(raw, val, "native_20ms")
        iv = {i: [(640, 1280)] for i in range(10)}
        rows = list(ev.sequence_rows(val, range(3), iv, Backend(), args, {"full_seq"}, {}, raw))
        assert sum(r["expected_turns"] for r in rows if r["primary"]) == 10
        assert sum(r["expected_turns"] for r in rows if not r["primary"]) == 10
        for key, bad in (("prior_source_split", "unknown"), ("max_source_day", 1), ("val_index_sha256", "bad")):
            attrs = raw["prior/0"].attrs
            original = attrs[key]
            attrs[key] = bad
            with pytest.raises(ValueError, match="prior provenance"):
                list(ev.sequence_rows(val, range(3), iv, Backend(), args, {"full_seq"}, {}, raw))
            attrs[key] = original
        raw.attrs["val_index_sha256"] = "different"
        with pytest.raises(ValueError, match="validation index"):
            list(ev.sequence_rows(val, range(3), iv, Backend(), args, {"full_seq"}, {}, raw))


def test_early_wakes_release_next_user_sentences(tmp_path):
    args = options(tmp_path, "listening_splice_4arm")
    references = {i: [f"{i}-{j}" for j in range(8)] for i in range(3)}
    signals = {i: torch.zeros(96, 1) for i in references}
    empty, gap = torch.empty(0, 1), torch.zeros(64, 1)

    class EarlyWake(Backend):
        def activity(self, raw):
            return [1., 1.] if float(raw[-1, 0]) else [0., 0.]

        def decode(self, raw, time_bin, **kw):
            for i, start in enumerate((16, 176, 336)):
                if start <= time_bin <= start + 16:
                    words = tuple(references[i])
                    if i == 1:
                        words += ("extra",)
                    if i == 2:
                        words = (*words[:-1], "replacement")
                    return Observation(words, (1.,) * len(words), len(words), self.eos, 0.)
            return Observation((), (), 0, None, 1.)

    signals[0][:16] = 1
    gap[-16:] = 1
    row = ev.sequence_row(list(references), references, signals, dict.fromkeys(references, 0),
                          [empty]*2, [gap]*2, empty, EarlyWake(), args, "ctc_gated_decoder")
    missed_refs = sum(len(references[i]) for i in (1, 2))
    extra_words = sum(len(t["words"]) for t in row["turns"][1:])
    assert (missed_refs + extra_words)/24 == 1.375
    assert row["gap_spanning_turns_count"] == 2
    assert row["extra_turns"] == row["missed_turns"] == 0
    assert row["delivered_turn_wer"] == row["stream_wer"] == 2/24
    assert row["listening_fwpm"] == row["listening_live_arrival_fwpm"] == row["revised_listening_fwpm"] == 0


@pytest.mark.parametrize("delay", [40, 110, 140])
def test_delay_window_for_live_and_revised_echoes(tmp_path, delay):
    args = options(tmp_path, "passive_listening")
    args.w_reviser_preroll = 32
    cues = "day feel good how it now".split()
    arrivals = [192 + 64*i for i in range(6)]
    trials = [kunz.Trial(15, a-delay, a-delay+16, a-delay+32, w) for w, a in zip(cues, arrivals)]
    trials.append(kunz.Trial(15, trials[-1].delay_bin+64, trials[-1].delay_bin+80, trials[-1].delay_bin+96, ""))
    raw = np.zeros((608, 1), np.float32)
    for a in arrivals:
        raw[a-16:a] = 1
    class Echo(Backend):
        class PassTwo:
            def revise(self, clip, *, live_words):
                return [(w, 1.) for w in live_words]
        reviser = PassTwo()
        def decode(self, raw, time_bin, **kw):
            word = cues[next(i for i, a in enumerate(arrivals) if a <= time_bin <= a+16)]
            return Observation((word,), (1.,), 1, self.eos, 0.)
    r = ev.replay_isolated(kunz.Block(15, "listening", raw, trials), raw, Echo(), args, "ctc_gated_decoder")
    metrics = ev.isolated_summary([r])
    assert metrics["listening_window_4s_leak_count"] == metrics["listening_revised_window_4s_leak_count"] == 6
    assert metrics["listening_vocab_word_count"] == 6
    if delay > 64:
        assert metrics["listening_exact_span_leak_count"] == 0
    # The release stamp alone lies well outside the lookback.
    turn = dict(wake_bin=arrivals[0], end_bin=600, reviser_called=True, words=[(cues[0], 1., 600)], live_words=[])
    assert ev.heard_word_counts(kunz.Block(15, "listening", raw, trials), [turn], [])["listening_revised_window_4s_leak_count"] == 1


def test_gate_profile_excludes_do_nothing(tmp_path):
    args = options(tmp_path, "passive_listening")
    trials = [kunz.Trial(15, 0, 64, 128, "day"), kunz.Trial(15, 128, 192, 256, "")]
    raw = np.repeat([0., 1.], 128).astype(np.float32)[:, None]
    r = ev.replay_isolated(kunz.Block(15, "listening", raw, trials), raw, Backend(), args, "ctc_gated_decoder")
    metrics = ev.isolated_summary([r])
    assert metrics["listening_within_trial_gate_profile"] == [0]*4
    assert metrics["profile_samples"] == [2]*4 and metrics["do_nothing_gate_fire_rate"] == 1


def test_recorded_order_sorts_physical_keys(tmp_path):
    val = Split()
    val.group = {"block_num": np.array([2, 1, 1]), "trial_num": np.array([0, 7, 3])}
    args = options(tmp_path, "full_seq")
    rows = list(ev.sequence_rows(val, [0], {i: [(640, 1280)] for i in range(3)},
                                 Backend(), args, {"full_seq"}, {}, None))
    assert [r["ordering_seed"] for r in rows] == ["recorded", 42, 43, 44]
    assert rows[0]["trial_ids"] == [2, 1, 0] and rows[0]["order_key"] == "block_trial"


def test_trimmed_class_counts_and_partial_prior():
    prior = ([5.], [4.])
    s = TurnGatedFixedMixScaler(1, cap_pre_bins=3, cap_post_bins=2, min_class_bins=4, prior=prior)
    labels = np.repeat([0, 1, 2, 1, 3], [20, 3, 1, 2, 20])
    x = np.arange(len(labels))[:, None]
    s.finalize_turn(x, labels)
    np.testing.assert_equal(s.class_bins, [3, 5, 1, 2])
    np.testing.assert_equal(s.class_mean[[0, 2, 3], 0], [5.]*3)
    np.testing.assert_equal(s.class_var[[0, 2, 3], 0], [4.]*3)
    assert s.history[0][0][1] == sum(range(17, 20))
    t = TurnGatedFixedMixScaler(1, state_weights=(.53, .47), cap_pre_bins=3, cap_post_bins=2, min_class_bins=1)
    t.finalize_turn(x, (labels != 1).astype(int))
    np.testing.assert_equal(t.class_bins, [5, 6])
    assert t.class_mean[1, 0] == np.mean([17, 18, 19, 23, 26, 27])


def test_controller_scaler_idle_insertion_and_update_guard(tmp_path):
    args = options(tmp_path, "full_seq")
    signals = {i: torch.zeros(128, 1) for i in range(2)}
    for x in signals.values():
        x[32:48] = 2.
    empty = torch.empty(0, 1)
    outputs = []
    for gap_bins in (32, 3040):  # 60.16 s additional idle on the 16-bin grid
        scaler = TurnGatedFixedMixScaler(1, min_class_bins=1, prior=([0.], [1.]))
        row = ev.sequence_row([0, 1], {0: ["day"], 1: ["day"]}, signals, {0: 32, 1: 32},
                              [empty], [torch.zeros(gap_bins, 1)], empty, Backend(), args, "ctc_gated_decoder", scaler)
        assert row["scaler_updates"] == 2
        assert row["scaler_class_bins"] == {"pre": 32, "word": 32, "mid_pause": 0, "post": 32}
        outputs.append(scaler.transform(np.array([[1.]])))
    np.testing.assert_array_equal(*outputs)
    s = TurnGatedFixedMixScaler(1)
    ev.replay(torch.ones(64, 1), Backend(), args, "ctc_gated_decoder", "rolling_controller", scaler=s)
    assert s.n_completed == 0


@pytest.mark.parametrize("mode", ["ctc_gated_decoder", "decoder_only", "ctc_or_nsp"])
def test_activity_uses_controller_window_and_wake_mode(tmp_path, mode):
    args = options(tmp_path, "full_seq")
    args.eos_hold_quanta = 8

    class Inspect(Backend):
        def __init__(self):
            self.ctc_windows, self.decode_windows = [], []
        def activity(self, raw):
            self.ctc_windows.append(len(raw))
            return [1., 1.] if mode == "ctc_gated_decoder" else [0., 0.]
        def decode(self, raw, time_bin, **kw):
            self.decode_windows.append(len(raw))
            return super().decode(raw, time_bin, **kw)

    backend = Inspect()
    trace = dict(gate=[], speaking=[])
    ev.replay(torch.ones(96, 1), backend, args, mode, "rolling_controller", trace=trace)
    assert backend.decode_windows == [16, 32, 48, 64, 80, 96]
    assert backend.ctc_windows == ([] if mode == "decoder_only" else backend.decode_windows)
    assert trace["gate_fired"] == [True] * 6


def test_exact_sixty_second_idle_freezes_next_user_input(tmp_path):
    args = options(tmp_path, "full_seq")
    user = torch.zeros(128, 1)
    user[32:48] = 2.
    observed = []
    for length in (32, 3032):
        start = len(user) + length
        raw = torch.cat([user, torch.zeros(length, 1), user, torch.zeros(16, 1)])
        normalized = np.full(raw.shape, np.nan, np.float32)
        s = TurnGatedFixedMixScaler(1, min_class_bins=1, prior=([0.], [1.]))
        ev.replay(raw, Backend(), args, "ctc_gated_decoder", "rolling_controller", scaler=s,
                  normalized_out=normalized, partner_spans=[(len(user), start)], allow_scaler_update=True)
        assert ev.scaler_metrics(s)["scaler_updates"] == 2
        observed.append(normalized[start:start+48])
    np.testing.assert_array_equal(*observed)


def test_intact_listening_window_keeps_recorded_bins(tmp_path):
    blocks = kunz.load_blocks(mat_file(tmp_path, "listening"), "listening")
    signals = {bid: (np.arange(len(b.raw)) + bid * 1000)[:, None] for bid, b in blocks.items()}
    # Longer than the 32-bin delay interval. Recorded go and rest frames remain in place.
    segments = list(kunz.splice_segments(blocks, signals, "C_kunz_listening", 64))
    pool = kunz.SegmentPool(segments, np.random.default_rng(42))
    for _ in range(len(segments) + 1):
        segment, uses = pool.take(64)
        [(key, lo, hi)] = uses
        bid, trial, bounds = key.split("/")
        start, stop = map(int, bounds.split("-"))
        assert bid == "15" and not blocks[15].trials[int(trial)].is_do_nothing
        assert (lo, hi) == (0, 64)
        np.testing.assert_array_equal(segment, signals[15][start:stop])


def test_reconstructed_tx_recovers_only_unclipped_lattices():
    sys.path.insert(0, str(ROOT / "ops/paper1"))
    try:
        from audit_t15_scaler_replay import reconstructed_tx
    finally:
        sys.path.pop(0)
    counts = np.array([0, 2, 1, 3, 3], np.float32)
    z = np.tile(((counts - 1.25) / 0.75)[:, None], (1, 512))
    z[:, 1] = 0
    z[-1, 2] = -10
    z[-1, 3] = 2.41
    raw, valid = reconstructed_tx(z)
    assert not valid[1:4].any() and valid.sum() == 253
    np.testing.assert_array_equal(raw[:, valid], np.tile(counts[:, None], (1, 253)))
