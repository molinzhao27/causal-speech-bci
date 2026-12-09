import json
from pathlib import Path
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import eval_conversational_streaming as bench
from bit_experiments.conversational_streaming import (
    ConversationalRollingController, Observation, confidence_metrics,
    false_wakes_per_minute, false_words_per_minute, score_stream,
)
from test_causal_future_recal import setup_run  # noqa: F401


class Fake:
    def __init__(self):
        self.obs = Observation(("one",), (.8,), 1, 50361, 0.)
        self.active = True
        self.windows = []

    def activity(self, raw):
        return [float(self.active)] * len(raw)

    def decode(self, raw, time_bin):
        self.windows.append(len(raw))
        return self.obs

    def reset(self):
        self.prompt = [50257, 50362]


def advance(controller, count):
    for _ in range(count):
        controller.step(torch.full((16, 1), controller.cur_bin))


@pytest.mark.parametrize("quanta", [0, 5])
def test_wait_then_stable_eos(quanta):
    backend = Fake()
    c = ConversationalRollingController(backend, quiet_tail_quanta=quanta)
    advance(c, 15)
    assert c.state == "SPEAKING" and c.eos_streak == 0
    backend.obs = Observation(("one",), (.8,), 1, 50256, 0.)
    backend.active = False
    advance(c, 4)
    assert c.state == "SPEAKING" and c.eos_streak == 4
    backend.prompt.append(8)
    advance(c, 1)
    assert c.state == "IDLE" and c.turn_floor == c.cur_bin
    assert c.turns[0]["words"] == [("one", .8, 16)]
    if quanta:
        assert c.turns[0]["endpoint_reason"] == "eos_hold"
    assert backend.prompt == [50257, 50362]
    backend.active = True
    advance(c, 1)
    assert c.win_start == c.turn_floor


def test_false_wake_abort():
    backend = Fake()
    backend.obs = Observation((), (), 0, 50361, 1.)
    c = ConversationalRollingController(backend)
    advance(c, 3)
    assert c.state == "SPEAKING"
    advance(c, 1)
    assert c.events == [("wake", 16), ("false_wake", 64)]
    assert not c.turns


def test_monologue_rollover():
    backend = Fake()
    c = ConversationalRollingController(backend)
    advance(c, 93)
    assert c.events[-1] == ("rollover", 1488)
    assert c.state == "SPEAKING" and c.win_start == 1424
    backend.obs = Observation(("two",), (.7,), 1, 50361, 0.)
    advance(c, 1)
    assert c.pending == [("one", .8, 16), ("two", .7, 1504)]
    assert backend.windows[-1] == 80 and max(backend.windows) == 1488


def test_pure_silence_gate():
    backend = Fake()
    backend.active = False
    c = ConversationalRollingController(backend)
    advance(c, 188)
    assert not backend.windows and not c.events and len(c.buffer) == 144
    assert false_words_per_minute(len(c.pending), 60) == 0
    for mode in ("decoder_only", "ctc_or_nsp"):
        c = ConversationalRollingController(backend, wake_mode=mode)
        advance(c, 1)
        assert c.state == "SPEAKING"


def test_metrics():
    m = confidence_metrics([(.2, False), (.5, False), (.5, True), (.9, True)])
    assert m["auroc"] == .875
    assert m["high_accuracy"] == m["fraction_errors_caught"] == 1
    assert m["low_error_rate"] == pytest.approx(2/3)
    assert confidence_metrics([])["auroc"] is None
    assert false_words_per_minute(3, 30) == 6
    assert false_wakes_per_minute(1, 120) == .5
    scores, samples, matches, errors = score_stream([["first"], ["second"]], [("second", .6, 80)])
    assert scores == [dict(edits=1, words=1), dict(edits=0, words=1)]
    assert matches == [1] and samples == [(.6, True)] and errors == []


def test_validation_required():
    with pytest.raises(SystemExit):
        bench.parser().parse_args("--checkpoint-dir . --cache c --alignments a --out o".split())


@pytest.mark.parametrize("version,setup_run", [(1, None), (2, None), (2, "historical_t12")], indirect=["setup_run"])
def test_cli_tiny_checkpoint(setup_run, tmp_path, version):
    argv, _ = setup_run
    cache = Path(argv[argv.index("--cache")+1])
    ckpt = Path(argv[argv.index("--checkpoint-dir")+1])
    info = json.loads((ckpt / "run.json").read_text())
    manifest = info["manifest"]
    if version == 2:
        config = dict(prefix_sink_bins=4, unet_causal_mode="block", lora_rank=32,
                      lora_targets="attn_ffn", unfreeze_encoder_ln=True, ctc_tap="adapter")
        bench.fd.write_json(ckpt / "run.json", info | dict(config=config))
        model, _ = bench.cw.load_causal_model(ckpt)
        bench.fd.save_checkpoint(ckpt / "BEST.pt", dict(model=bench.cw.learned_state(model),
                                                         config=config, manifest=manifest))
    data = {}
    with h5py.File(cache) as f:
        for name in ("train", "val"):
            split = bench.fd.CacheSplit(f, name)
            ids = split.indices(manifest["past"])
            n = len(ids)
            for key, value in dict(trial_ids=ids, days=split.days[ids], n_bins=np.diff(split.offsets)[ids],
                                   word_intervals_ms=[[520, 1000], [1000, 1280], [1280, 1500]] * n,
                                   word_intervals_offsets=np.arange(n+1)*3, word_intervals_valid=[1]*n,
                                   sentences=[split.reference(i) for i in ids]).items():
                data[name + "/" + key] = value
    path = tmp_path / "intervals.npz"
    np.savez(path, **data)
    path.with_suffix(".json").write_text(json.dumps(dict(scope="past_only_from_scratch", manifest=manifest,
            pretrain_max_day=max(manifest["past"]), npz_sha256=bench.align.file_sha256(path))))
    out = tmp_path / "output"
    args = bench.parser().parse_args(["--val-only", "--checkpoint-dir", str(ckpt), "--cache", str(cache),
            "--alignments", str(path), "--out", str(out), "--pure-silence-sec", ".64", "--tail-sec", ".32",
            "--max-tokens", "3", "--max-trials", "1", "--device", "cpu"])
    if version == 2:
        args.calibrate_ctc_on_train = True
        args.beam_size = 2
        args.policy = "confla3_075_hyst015"
    result = bench.run(args)
    assert result["n_selected"] == 1
    rows = [json.loads(s) for s in (out / "trials.jsonl").read_text().splitlines()]
    assert result["settings"]["quiet_tail_quanta"] == result["quiet_tail_quanta"] == 0
    assert all(row["quiet_tail_quanta"] == 0 for row in rows)
    assert len(rows) == 10
    assert args.flush_bins == 5
    if version == 2:
        assert result["ctc_calibration"]["quiet_windows"] == len(manifest["past"])
    assert {r["suite"] for r in rows} == {"confidence", "pure_silence", "uncued_single"}
    assert all(len(r["checkpoint_sha256"]) == 64 for r in rows)
    assert json.loads((out / "summary.json").read_text())["alignment_sha256"] == bench.align.file_sha256(path)

    if version == 2:
        import shutil
        shutil.copyfile(ckpt / "BEST.pt", ckpt / "FROZEN.pt")
        args.checkpoint_file = "FROZEN.pt"
        args.days = str(manifest["future"][0])
        args.suites = "uncued_single"
        args.out = tmp_path / "future_eval"
        future = bench.run(args)
        assert future["checkpoint_sha256"] == result["checkpoint_sha256"]
        assert future["validation_days"] == [manifest["future"][0]]
        assert {json.loads(line)["day"] for line in (args.out / "trials.jsonl").read_text().splitlines()} == set(future["validation_days"])


def test_same_session_suite_construction():
    class Split:
        days = [12] * 5

        def spikes(self, i):
            return torch.full((96, 1), float(i))

        def reference(self, i):
            return "one two three four five six"

    args = bench.parser().parse_args(
        "--val-only --checkpoint-dir . --cache c --alignments a --out o --tail-sec 0 --device cpu".split())
    ids = list(range(5))
    intervals = {i: [(520+j*160, 600+j*160) for j in range(6)] for i in ids}
    class Backend(Fake):
        eos = 50256

        def decode(self, raw, time_bin, *, final=False):
            return super().decode(raw, time_bin)

    rows = list(bench.evaluate_day(Split(), ids, ids, intervals, Backend(), args,
                                   {"chains", "pause_sweep", "midpause"}, np.random.default_rng(42)))
    summary = bench.summarize(rows)
    assert {m["condition"] for m in summary if m["suite"] == "chains"} == {"2", "3", "5"}
    assert all(len(set(r["trial_ids"])) == len(r["trial_ids"]) for r in rows)
    pauses = [m for m in summary if m["suite"] == "pause_sweep"]
    assert {m["silence_sec"] for m in pauses} == {1, 4, 10, 30, 120}
    assert all(m["full_gap_displayed_fwpm"] is not None and m["post_guard_displayed_fwpm"] is None
               for m in pauses if m["condition"] == "0.5")
    assert all(m["fwpm_sec"] == 0 for m in pauses if m["condition"] == "0.5")
    assert {m["wake_mode"] for m in pauses} == set(bench.WAKE_MODES)
    assert all(set(m["turn_wer"]) == {1, 2} for m in pauses)
    mid = [m for m in summary if m["suite"] == "midpause"]
    assert len(mid) == 4 and all(m["second_half_recall"] == 0 for m in mid)

    capped = bench.parser().parse_args(
        ("--val-only --checkpoint-dir . --cache c --alignments a --out o --tail-sec 0 --device cpu "
         "--max-chains 3 --max-midpause-trials 6 --max-silence-sessions 1 --chain-turns 2 "
         "--all-turn-wake-modes --inter-turn-pauses-sec 0 --midpause-sec 0").split())
    from collections import defaultdict
    counts = defaultdict(int)
    suites = {"chains", "pause_sweep", "midpause", "pure_silence"}
    expected = {12: (2, 2, 5, 1), 13: (1, 1, 1, 0)}
    for day in (12, 13):
        split = Split()
        split.days = [day] * 5
        rows = list(bench.evaluate_day(split, ids, ids, intervals, Backend(), capped, suites,
                                       np.random.default_rng(42), counts))
        for suite, n in zip(("chains", "pause_sweep", "midpause", "pure_silence"), expected[day]):
            group = [r for r in rows if r["suite"] == suite and r["arm"] == "rolling_controller"]
            assert len(group) == n * len(bench.WAKE_MODES)
            if n:
                assert {r["wake_mode"] for r in group} == set(bench.WAKE_MODES)


def test_context_gate_abort_and_slow_onset():
    backend = Fake()
    windows = []
    def activity(raw):
        windows.append(len(raw))
        return [1.] * max(0, len(raw)-32) + [0.] * min(32, len(raw))
    backend.activity = activity
    c = ConversationalRollingController(backend)
    advance(c, 10)
    assert windows[-1] == 144 and c.state == "IDLE"
    backend.activity = lambda raw: [0.] * 32 + [1.] * (len(raw)-32)
    backend.obs = Observation((), (), 0, None, 1.)
    advance(c, 4)
    assert c.state == "IDLE" and c.turn_floor == 0 and len(c.buffer) == 144
    advance(c, 1)
    assert backend.windows[-1] == 144


def test_rollover_keeps_late_uncommitted_display():
    backend = Fake()
    c = ConversationalRollingController(backend)
    advance(c, 92)
    backend.obs = Observation(("one", "late"), (.8, .7), 1, None, 0.)
    advance(c, 1)
    assert c.pending[-1] == ("late", .7, 1488)
    backend.obs = Observation(("late", "next"), (.7, .9), 0, None, 0.)
    advance(c, 1)
    assert [r[0] for r in c.pending] == ["one", "late", "next"]
    assert c.display_bins == [16, 1488, 1504]


def test_guarded_pool_and_display_exposure():
    args = bench.parser().parse_args(
        "--val-only --checkpoint-dir . --cache c --alignments a --out o --device cpu --wake-modes ctc_gated_decoder".split())
    assert args.max_tokens == 96 and args.inter_turn_pauses_sec.startswith("0.5,")
    assert not args.calibrate_ctc_on_train
    class Split:
        days = [0, 0, 0]
        def spikes(self, i):
            return (100*i + torch.arange(64))[:, None]
        def reference(self, i):
            return "word"
    class Backend(Fake):
        eos = 50256
        def activity(self, raw):
            return [float(len(self.windows) < 5)] * len(raw)
        def decode(self, raw, time_bin):
            self.windows.extend(raw[-16:, 0].tolist())
            return self.obs if time_bin == 16 else Observation((), (), 0, None, 1.)
    backend = Backend()
    rows = list(bench.evaluate_day(Split(), [0, 1, 2], [], {i: [(ms, 1120)] for i, ms in
        enumerate([500, 520, 540])}, backend, args, {"pure_silence"}, np.random.default_rng(1)))
    row, = rows
    assert row["silence_source_trials"] == [1, 2]
    assert all(100 <= v < 116 or 200 <= v < 217 for v in backend.windows)
    assert {v//100 for v in backend.windows} == {1, 2}
    m, = bench.summarize(rows)
    assert m["silence_sec"] == 2992/50 and m["committed_fwpm"] == 0
    assert m["displayed_fwpm"] == pytest.approx(60/m["silence_sec"])
    assert m["false_speaking_duty_cycle"] == pytest.approx(4/187)
    assert m["false_wakes_per_idle_min"] == pytest.approx(60/(183*16/50))


def test_cued_final_flush():
    class Backend(Fake):
        def decode(self, raw, time_bin, *, final):
            self.windows.append((raw.clone(), time_bin, final))
            return self.obs
    backend = Backend()
    args = bench.parser().parse_args("--val-only --checkpoint-dir . --cache c --alignments a --out o".split())
    bench.replay(torch.ones(33, 1), backend, args, "", "cued")
    raw, end, final = backend.windows[-1]
    assert final and end == 33 and raw.shape == (57, 1)
    assert raw[33:].count_nonzero() == 0


def test_pause_splice_and_reference_matching_false_display(monkeypatch):
    args = bench.parser().parse_args(
        "--val-only --cache c --checkpoint-dir . --alignments a --out o --device cpu --tail-sec 0"
        " --inter-turn-pauses-sec 0.5,2 --eos-hold-quanta 2".split())
    class Split:
        days = [0, 0]
        def spikes(self, i):
            return (torch.arange(110) + 1000*i)[:, None]
        def reference(self, i):
            return "one"
    signals = []
    def replay(raw, decoder, args, mode, arm):
        signals.append(raw.flatten().tolist())
        return [], [("one", .9, 96)], [], [80, 96], []
    monkeypatch.setattr(bench, "replay", replay)
    rows = list(bench.evaluate_day(Split(), [0, 1], [0, 1], {i: [(600, 960)] for i in (0, 1)},
                                   None, args, {"pause_sweep"}, np.random.default_rng(1)))
    for row, signal in zip(rows, signals, strict=True):
        a, b = row["trial_ids"]
        pause = round(float(row["condition"])*50)
        assert signal[:48] == list(range(1000*a, 1000*a+48))
        assert signal[48+pause:] == list(range(1000*b+30, 1000*b+110))
        assert row["committed_false_words"] == row["displayed_false_words"] == int(pause == 100)
        assert row["fwpm_bins"] == max(0, pause-32)


def test_calibration_constrained_gate_statistic():
    args = bench.parser().parse_args("--val-only --cache c --checkpoint-dir . --alignments a --out o"
                                    " --device cpu --calibrate-ctc-on-train".split())
    assert args.calibrate_ctc_on_train
    class Train:
        days = [0]
        offsets = [0, 160]
        def indices(self, days):
            assert days == [0, 33]
            return [0]
        def spikes(self, i):
            return torch.arange(160)[:, None]
    class Backend:
        def activity(self, raw):
            level = .4 if raw[-1].item() < 96 else .8
            return [1.] + [level] * (len(raw)-1)
    fit = bench.calibrate_ctc(Train(), [0, 33], {0: [(1920, 3200)]}, Backend(), args)
    assert .4 < fit["threshold"] <= .8 and fit["fpr"] == 0 and fit["sensitivity"] == 1
    assert fit["fixed_fpr"] == fit["fixed_sensitivity"] == 1
    with pytest.raises(ValueError, match="historical"):
        bench.calibrate_ctc(Train(), [34], {}, Backend(), args)


@pytest.mark.parametrize("has_lead", [False, True])
def test_day_silence_precedence_and_trailing_fallback(has_lead, monkeypatch):
    ids = [0, 1]
    intervals = {i: [(onset + j*400, onset + (j+1)*400) for j in range(6)]
                 for i, onset in enumerate([640 if has_lead else 80, 80])}

    class Split:
        days = [0, 0]
        offsets = [0, 200, 400]

        def indices(self, days):
            return ids

        def spikes(self, i):
            return torch.arange(200)[:, None].expand(-1, 256) + 1000*i

        def reference(self, i):
            return "one two three four five six"

    args = bench.parser().parse_args(
        ("--val-only --checkpoint-dir . --cache c --alignments a --out o --device cpu "
         "--tail-sec 1 --pure-silence-sec 1 --midpause-sec 1 --inter-turn-pauses-sec 1").split())
    split = Split()
    class Backend(Fake):
        eos = 50256

        def activity(self, raw):
            return [.4] * len(raw)

    backend = Backend()
    fit = bench.calibrate_ctc(split, [0], intervals, backend, args)
    assert fit["active_windows"] > 0
    assert fit["quiet_windows"] == (1 if has_lead else 6)
    seen = []

    original_replay = bench.replay

    def replay(signal, *args):
        seen.append(signal[:, 0])
        return original_replay(signal, *args)

    monkeypatch.setattr(bench, "replay", replay)
    suites = {"pure_silence", "midpause", "pause_sweep"}
    rows = list(bench.evaluate_day(split, ids, ids, intervals, backend, args, suites, np.random.default_rng(7)))
    assert {r["suite"] for r in rows} == suites
    for row, signal in zip(rows, seen, strict=True):
        assert row["silence_source_trials"] == ([0] if has_lead else ids)
        tail = signal[-50:]
        assert len(tail) == 50
        if has_lead:
            assert ((0 <= tail) & (tail < 22)).all()
        else:
            assert ((132 <= tail % 1000) & (tail % 1000 < 190)).all()


def test_five_correct_pending_words_deliver_zero_turns(monkeypatch):
    references = ["one", "two", "three", "four", "five"]
    records = [(word, .99, 32) for word in references]
    monkeypatch.setattr(bench, "replay", lambda *a: ([], records, [], [], []))
    class Split:
        days = [0]*5
        def spikes(self, i):
            return torch.zeros(64, 1)
        def reference(self, i):
            return references[i]
    args = bench.parser().parse_args("--val-only --cache c --alignments a --out o --checkpoint-dir . --device cpu --chain-turns 5".split())
    # Match the constructor's deterministic trial ordering.
    order = np.random.default_rng([args.seed, 0]).permutation(5)
    records[:] = [records[i] for i in order]
    rows = list(bench.evaluate_day(Split(), list(range(5)), list(range(5)), {}, None, args,
                                   {"chains"}, np.random.default_rng(42)))
    for score in bench.summarize(rows):
        assert score["stream_wer"] == 0
        assert score["delivered_turns"] == 0
        assert score["expected_turns"] == score["missed_turns"] == score["missed_turn_deletions"] == 5
        assert score["delivered_turn_wer"] == 1
        assert list(score["turn_wer"].values()) == [1.]*5


def test_round_robin_caps_use_eligible_days():
    class Split:
        offsets = np.arange(31)*120
        def reference(self, i):
            return "one two three four five six"
    args = bench.parser().parse_args(("--val-only --cache c --alignments a --out o --checkpoint-dir . "
                                     "--max-chains 4 --max-midpause-trials 4 --max-silence-sessions 2").split())
    days = {2: range(20, 30), 0: range(10), 1: range(10, 20)}
    iv = {i: [(640+j*100, 720+j*100) for j in range(6)] for i in range(30)}
    quotas = bench.session_quotas(Split(), days, set(iv), iv, args)
    for suite in ("chains", "pause_sweep", "midpause"):
        assert [quotas[d][suite] for d in days] == [2, 1, 1]
    assert [quotas[d]["pure_silence"] for d in days] == [1, 1, 0]


def test_reference_coverage_and_confidence_at_first_display():
    curve = confidence_metrics([(.9, True)], 5)["abstention_curve"]
    assert all(v["emitted_word_coverage"] == 1 and v["reference_normalized_coverage"] == .2 for v in curve)
    backend = Fake()
    c = ConversationalRollingController(backend)
    advance(c, 1)
    backend.obs = Observation(("one",), (.99,), 1, None, 0.)
    advance(c, 1)
    assert c.pending == [("one", .8, 16)]


def test_rollover_new_repeated_word_after_empty_overlap():
    backend = Fake()
    def decode(raw, end):
        words = () if end == 1488 and len(raw) == 64 else ("again",)
        return Observation(words, (.8,)*len(words), 0, None, 0.)
    backend.decode = decode
    c = ConversationalRollingController(backend)
    advance(c, 94)
    assert [r[0] for r in c.pending] == ["again", "again"]


@pytest.mark.parametrize("premature,expected", [(True, 0.), (False, 1.)])
def test_midpause_only_new_reference_words_count(premature, expected):
    words = ("one", "two", "three", "four", "five", "six")
    class Split:
        days = [0]
        def spikes(self, i):
            return torch.ones(120, 1)
        def reference(self, i):
            return " ".join(words)
    class Backend(Fake):
        eos = 50256
        def decode(self, raw, time_bin):
            # With a 3-word boundary at bin 56 and a 50-bin splice, resumption is at 106.
            text = words if time_bin > 106 or (premature and time_bin == 16) else words[:3]
            return Observation(text, (1.,)*len(text), 0, None, 0.)
    args = bench.parser().parse_args(("--val-only --checkpoint-dir . --cache c --alignments a --out o "
                                     "--device cpu --midpause-sec 1 --tail-sec 0").split())
    iv = {0: [(520+j*200, 720+j*200) for j in range(6)]}
    rows = list(bench.evaluate_day(Split(), [0], [0], iv, Backend(), args, {"midpause"}, np.random.default_rng(7)))
    assert bench.summarize(rows)[0]["post_pause_new_word_recall"] == expected


def test_pre_endpoint_activity_cannot_wake_next_turn():
    backend = Fake()
    backend.activity = lambda raw: raw[:, 0].tolist()
    backend.obs = Observation(("end",), (.8,), 1, 50256, 0.)
    c = ConversationalRollingController(backend, eos_hold_quanta=1)
    for active in (1., 1., 0.):
        c.step(torch.full((16, 1), active))
    assert c.events == [("wake", 16), ("endpoint", 32)]
    assert c.state == "IDLE" and not c.buffer.any()


class RecordingReviser:
    def __init__(self, words=None):
        self.words = words
        self.clips = []

    @property
    def calls(self):
        return len(self.clips)

    def revise(self, clip, *, live_words):
        self.clips.append(clip.clone())
        words = live_words if self.words is None else self.words
        return [(word, .91) for word in words]


class QuietTailBackend(Fake):
    eos = 50256
    words = ("one", "two", "three")

    def activity(self, raw):
        return [.9 if raw[-1, 0] > 0 else .01] * 16

    def decode(self, raw, time_bin):
        # Positive frames introduce words. Zero frames retain the display and emit WAIT.
        count = int(raw[:, 0].max())
        words = self.words[:count]
        return Observation(words, (.8,) * len(words), len(words), 50361, 0.)


def test_disabled_quiet_tail_matches_default_live_replay():
    def replay(**kwargs):
        backend = Fake()
        backend.activity_windows = []
        def activity(raw):
            backend.activity_windows.append(len(raw))
            return [0.9] * len(raw)
        backend.activity = activity
        controller = ConversationalRollingController(backend, **kwargs)
        advance(controller, 10)  # WAIT with one stable word.
        backend.obs = Observation(("one",), (.8,), 1, 50256, 0.)
        advance(controller, 5)
        assert controller.events == [("wake", 16), ("endpoint", 240)]
        assert controller.turns[0]["words"] == [("one", .8, 16)]
        assert "endpoint_reason" not in controller.turns[0]
        assert backend.activity_windows == [16]
        assert backend.windows == list(range(16, 241, 16))
        return controller.turns, controller.events, controller.display_bins, controller.pending

    assert replay() == replay(quiet_tail_quanta=0)


@torch.inference_mode()
def test_quiet_tail_reuses_decoder_outputs_after_live_commit(setup_run, monkeypatch):
    argv, _ = setup_run
    directory = Path(argv[argv.index("--checkpoint-dir") + 1])
    args = bench.parser().parse_args(["--val-only", "--cache", "c", "--alignments", "a", "--out", "o",
                                      "--checkpoint-dir", str(directory), "--max-tokens", "3", "--device", "cpu"])
    model, tokenizer = bench.cw.load_causal_model(directory)
    model.eval()
    decoder = bench.Decoder(model, tokenizer, args)
    clip = torch.zeros(32, bench.fd.read_run_info(directory)["in_channels"])
    monkeypatch.setattr(model, "no_speech_probability", lambda *a: pytest.fail("extra prompt-only probe"))
    calls = []
    model.whisper.register_forward_pre_hook(lambda *a: calls.append(1))
    for args.beam_size in (1, 2):
        results = []
        for args.quiet_tail_quanta in (0, 8):
            decoder.reset()
            decoder.policy.committed_ids = (0,)
            decoder.lps = (0.,)
            calls.clear()
            obs = decoder.decode(clip, len(clip))
            assert obs.no_speech_prob == 0. and calls
            results.append((obs, len(calls)))
        assert results[0] == results[1]


@pytest.mark.parametrize("quanta", [-1, 1, 4])
def test_invalid_quiet_tail_rejected_by_controller_and_cli(quanta):
    with pytest.raises(ValueError, match="eos_hold_quanta"):
        ConversationalRollingController(QuietTailBackend(), quiet_tail_quanta=quanta)
    args = bench.parser().parse_args(("--val-only --checkpoint-dir . --cache c --alignments a --out o "
                                     f"--quiet-tail-quanta {quanta}").split())
    with pytest.raises(ValueError, match="eos_hold_quanta"):
        bench.run(args)


def test_quiet_tail_finalizes_convft_wait_turn_and_trims_for_reviser():
    signal = torch.tensor([1, 2, 3] + [0] * 10).repeat_interleave(16)[:, None]
    endpoint = (3 + 8) * 16
    for quanta, trim in [(0, True), (8, True), (8, False)]:
        backend = QuietTailBackend()
        backend.reviser = RecordingReviser()
        args = bench.parser().parse_args(("--val-only --checkpoint-dir . --cache c --alignments a "
                                          "--out o --device cpu").split() +
                                         (["--quiet-tail-quanta", str(quanta)] if quanta else []))
        args.reviser_trim_hold = trim
        floors = {}
        def observe(end, controller):
            floors[end] = controller.turn_floor

        turns, pending, events, _, _ = bench.replay(signal, backend, args, "ctc_gated_decoder",
                                                    "rolling_controller", observe)
        score = bench.delivered_scores([backend.words], turns, [])
        if not quanta:
            assert [w for w, _, _ in pending] == list(backend.words)
            assert (score["delivered_turns"], score["missed_turns"]) == (0, 1)
            assert events == [("wake", 16)] and backend.reviser.calls == 0
            continue
        end = endpoint
        assert (score["delivered_turns"], score["missed_turns"]) == (1, 0)
        assert not pending and events == [("wake", 16), ("endpoint", end)]
        turn, = turns
        assert floors[end] == turn["end_bin"] == end
        assert turn["endpoint_reason"] == "quiet_tail" and not turn["from_eos_hold"]
        stop = end - 112 if trim else end
        assert turn["reviser_window"] == [0, stop]
        clip, = backend.reviser.clips
        assert torch.equal(clip, signal[:stop])


def test_quiet_tail_survives_short_midpause_and_ignores_pure_silence():
    for mode in bench.WAKE_MODES:
        backend = Fake()
        reviser = RecordingReviser()
        c = ConversationalRollingController(backend, wake_mode=mode, quiet_tail_quanta=8, reviser=reviser)
        advance(c, 1)
        backend.active = False
        backend.obs = Observation(("one",), (.8,), 1, 50361, .95)
        advance(c, 4)
        assert c.quiet_tail_streak == 4 and not c.turns
        # A new word alone breaks the streak, even with quiet CTC and high NSP.
        backend.obs = Observation(("one", "more"), (.8, .8), 2, 50361, .95)
        advance(c, 1)
        assert c.quiet_tail_streak == 0
        advance(c, 7)
        backend.active = True
        advance(c, 1)
        assert c.quiet_tail_streak == 0 and not c.turns
        backend.active = False
        advance(c, 7)
        backend.obs = Observation(backend.obs.words, (.8, .8), 2, None, .95)
        advance(c, 1)
        assert c.quiet_tail_streak == 0
        backend.obs = Observation(backend.obs.words, (.8, .8), 2, 50361, 0.)
        advance(c, 8)
        turn, = c.turns
        assert [w for w, _, _ in turn["words"]] == ["one", "more"]
        assert turn["endpoint_reason"] == "quiet_tail" and reviser.calls == 1

    backend = Fake()
    backend.obs = Observation((), (), 0, 50361, .95)
    reviser = RecordingReviser()
    c = ConversationalRollingController(backend, quiet_tail_quanta=8, reviser=reviser, false_wake_abort_quanta=16)
    advance(c, 1)  # Spurious CTC wake with no decoded words.
    backend.active = False
    advance(c, 15)
    assert c.events == [("wake", 16), ("false_wake", 256)] and not c.turns and reviser.calls == 0


def test_quiet_tail_future_perturbation_invariance():
    class SignalReviser(RecordingReviser):
        def revise(self, clip, *, live_words):
            self.words = [str(int(clip.sum()))]
            return super().revise(clip, live_words=live_words)

    def replay(signal):
        reviser = SignalReviser()
        c = ConversationalRollingController(QuietTailBackend(), quiet_tail_quanta=8, reviser=reviser)
        for chunk in signal.split(16):
            c.step(chunk)
        return c, reviser.clips

    signal = torch.tensor([1, 2, 3] + [0] * 8 + [1] + [0] * 8).repeat_interleave(16)[:, None]
    original, clips = replay(signal)
    first, second = original.turns
    end = first["end_bin"]
    assert first["endpoint_reason"] == "quiet_tail" and end == 176
    altered = signal.clone()
    altered[end:end + 16] = 2
    perturbed, new_clips = replay(altered)
    assert original.events == perturbed.events
    assert first == perturbed.turns[0] and torch.equal(clips[0], new_clips[0])
    assert second["words"] != perturbed.turns[1]["words"]


def test_two_pass_future_perturbation_and_turn_floor_invariance():
    def decode(signal):
        backend = Fake()
        backend.obs = Observation(("one",), (.8,), 1, 50256, 0.)
        class SignalReviser(RecordingReviser):
            def revise(self, clip, *, live_words):
                self.words = [str(clip.sum().item())]
                return super().revise(clip, live_words=live_words)
        reviser = SignalReviser()
        control = ConversationalRollingController(backend, reviser=reviser, eos_hold_quanta=3)
        for chunk in signal.split(16):
            control.step(chunk)
        return control.turns, reviser.clips

    signal = torch.arange(128).view(-1, 1)
    (first, second), clips = decode(signal)
    end = first["end_bin"]
    assert end == 64
    assert first["reviser_window"] == [0, 32]
    assert second["reviser_window"] == [end, 96]
    for t, clip in zip((first, second), clips, strict=True):
        start, stop = t["reviser_window"]
        assert torch.equal(clip, signal[start:stop])
    signal_pert = signal.clone()
    signal_pert[end:] = 10**6
    (first_pert, second_pert), (first_clip, second_clip) = decode(signal_pert)
    assert first_pert == first
    assert torch.equal(first_clip, clips[0])
    assert second_pert["reviser_window"] == second["reviser_window"]
    assert torch.equal(second_clip, signal_pert[end:96])
    assert second_pert["words"] != second["words"]


def test_two_pass_pure_silence_and_false_wake_zero_calls():
    backend, reviser = Fake(), RecordingReviser()
    backend.active = False
    c = ConversationalRollingController(backend, reviser=reviser, w_reviser_max=96)
    advance(c, 188)
    assert not c.events and reviser.calls == 0
    backend.active = True
    backend.obs = Observation((), (), 0, None, 1.)
    advance(c, 4)
    assert c.events[-1] == ("false_wake", c.cur_bin)
    assert c.active_wake_bin is None and c.reviser_buf_start == c.cur_bin - 96
    assert not c.turns and reviser.calls == false_words_per_minute(len(c.pending), 60) == 0
    assert c._finalize_turn([], from_eos_hold=False)["reviser_fallback_reason"] == "empty_live"
    assert reviser.calls == 0


@pytest.mark.parametrize("live,rev,reason", [
    ("a b c", "a b c d e f", "guard_length"),
    ("a b c d", "a", "guard_length"),
    ("hi", "hi there", "guard_length"),
    ("hi there", "hi there again", "guard_length"),
    ("one", "", "guard_empty"),
    ("a b c d", "a b", None),
])
def test_two_pass_symmetric_length_guards(live, rev, reason):
    backend, reviser = Fake(), RecordingReviser(rev.split())
    words = tuple(live.split())
    backend.obs = Observation(words, (.8,)*len(words), 0, 50256, 0.)
    c = ConversationalRollingController(backend, reviser=reviser, eos_hold_quanta=1)
    advance(c, 2)
    turn, = c.turns
    expected = [(w, .8, 16) for w in words]
    assert turn["live_words"] == expected
    assert turn["reviser_fallback_reason"] == reason
    assert reviser.calls == 1 and turn["reviser_called"]
    assert turn["revised"] == (reason is None)
    assert turn["words"] == (expected if reason else [(w, .91, 32) for w in rev.split()])


def test_two_pass_truncated_window_exceeds_max_and_insufficient_lead_fallbacks():
    for reason, settings in [("truncated_buffer", dict(w_reviser_max=32)),
                             ("insufficient_lead", dict(reviser_min_lead_bins=112))]:
        backend, reviser = Fake(), RecordingReviser()
        backend.obs = Observation(("one",), (.8,), 0, 50256, 0.)
        c = ConversationalRollingController(backend, reviser=reviser, **settings)
        advance(c, 6)
        turn, = c.turns
        assert turn["words"] == turn["live_words"] == [("one", .8, 16)]
        assert turn["reviser_fallback_reason"] == reason and reviser.calls == 0
        assert bench.revision_counts([["one"]], [turn], [])["pass2_fallback_counts"] == {reason: 1}

    # Isolate the capacity guard. In bounded replay a lost start frame takes precedence.
    reviser = RecordingReviser()
    c = ConversationalRollingController(Fake(), reviser=reviser)
    c.active_wake_bin, c.cur_bin = 16, 1504
    records = [("one", .8, 16)]
    turn = c._finalize_turn(records, from_eos_hold=False)
    assert turn["reviser_window"] == [0, 1504]
    assert turn["reviser_fallback_reason"] == "exceeds_max_bins"
    assert turn["words"] == turn["live_words"] == records and reviser.calls == 0


@pytest.mark.parametrize("quanta", [0, 8])
def test_two_pass_timeout_no_trim_and_rollover_fallback(quanta):
    backend, reviser = Fake(), RecordingReviser()
    c = ConversationalRollingController(backend, reviser=reviser, w_active=96, w_preroll=32,
                                        false_wake_abort_quanta=2, quiet_tail_quanta=quanta)
    advance(c, 2)
    turn = c._finalize_turn(c.pending, from_eos_hold=False)
    assert turn["reviser_window"] == [0, 32] and len(reviser.clips[0]) == 32
    advance(c, 4)
    assert c.turn_rolled_over
    backend.obs = Observation((), (), 0, None, 1.)
    advance(c, 2)
    turn, = c.turns
    assert not turn["from_eos_hold"]
    if quanta:
        assert turn["endpoint_reason"] == "timeout"
    assert turn["reviser_window"] == [0, 128]
    assert turn["words"] == turn["live_words"] == [("one", .8, 16)]
    assert turn["reviser_fallback_reason"] == "rollover" and reviser.calls == 1
    assert c.reviser_buf is c.active_wake_bin is None and not c.turn_rolled_over


def test_two_pass_live_timing_untouched_and_revised_gap_fwpm(monkeypatch):
    class Split:
        days = [0, 0]

        def spikes(self, i):
            return torch.ones(128, 1)

        def reference(self, i):
            return "one"
    def turn(live, revised, arrival, wake, end):
        return dict(live_words=[(live, .5, arrival)], words=[(revised, .95, end)],
                    end_bin=end, wake_bin=wake, reviser_called=True, revised=True,
                    reviser_fallback_reason=None)
    # The splice gap is (48, 148]. A real turn finishes inside it. A gap wake ends after it.
    turns = [turn("wrong", "one", 32, 16, 112), turn("one", "bad", 160, 144, 176)]
    events = [(kind, t[key]) for t in turns for kind, key in (("wake", "wake_bin"), ("endpoint", "end_bin"))]
    monkeypatch.setattr(bench, "replay", lambda *args: (turns, [("pending", .2, 208)], events, [], []))
    args = bench.parser().parse_args(("--val-only --cache c --alignments a --out o --checkpoint-dir . "
                                      "--device cpu --tail-sec 0 --inter-turn-pauses-sec 2 --reviser-ckpt-dir . "
                                      "--wake-modes decoder_only").split())
    row, = bench.evaluate_day(Split(), [0, 1], [0, 1], {i: [(600, 960)] for i in (0, 1)}, None,
                              args, {"pause_sweep"}, np.random.default_rng(1))
    pooled, = bench.summarize([row])
    assert pooled["full_gap_committed_fwpm"] == pooled["post_guard_committed_fwpm"] == 0
    assert pooled["revised_gap_committed_fwpm"] == row["revised_gap_committed_fwpm"] == 30
    assert row["confidence_at_release"] == [.5, .5, .2]
    assert row["samples"] == [(.5, False), (.5, True), (.2, False)]
    for score in (row, pooled):
        assert score["live_wake_in_gap_committed_fwpm"] == 30
        assert score["live_stream_wer"] == score["stream_wer"] == 1
        assert score["live_delivered_turn_wer"] == score["delivered_turn_wer"] == .5
        assert score["pass2_turns_helped"] == score["pass2_turns_hurt"] == 1
        assert score["pass2_edits_helped"] == score["pass2_edits_hurt"] == 1
        assert score["pass2_correct_broken"] == score["pass2_wrong_fixed"] == 1
        assert score["pass2_turns_revised_frac"] == score["pass2_word_revision_rate"] == 1
        assert score["pass2_calls"] == score["pass2_turns_revised"] == 2

    turns[1]["live_words"].append(("extra", .5, 160))
    row, = bench.evaluate_day(Split(), [0, 1], [0, 1], {i: [(600, 960)] for i in (0, 1)}, None,
                              args, {"pause_sweep"}, np.random.default_rng(1))
    assert row["live_wake_in_gap_committed_fwpm"] == 60
    assert row["revised_gap_committed_fwpm"] == 30


def test_two_pass_pending_silence_words_count_without_endpoint():
    class Split:
        days = [0]

        def spikes(self, i):
            return torch.zeros(128, 1)

        def reference(self, i):
            return "one"

    class Backend(Fake):
        eos = 50256

        def decode(self, raw, time_bin):
            words = ("one", "two") if time_bin == 64 else ("one",)
            return Observation(words, (.8,) * len(words), 0, None, 0.)

    backend = Backend()
    backend.reviser = RecordingReviser()
    args = bench.parser().parse_args(("--val-only --checkpoint-dir . --cache c --alignments a --out o "
                                      "--device cpu --reviser-ckpt-dir . --wake-modes decoder_only "
                                      "--pure-silence-sec 1.28 --tail-sec 0").split())
    row, = bench.evaluate_day(Split(), [0], [0], {0: [(600, 960)]}, backend, args,
                              {"pure_silence"}, np.random.default_rng(1))
    assert row["turns"] == [] and backend.reviser.calls == 0
    assert row["pending"] == [("one", .8, 16), ("two", .8, 64)]
    assert row["revised_gap_committed"] == row["live_wake_in_gap_committed"] == row["full_gap_committed"] == 2
    pooled, = bench.summarize([row])
    assert pooled["revised_gap_committed_fwpm"] == pooled["full_gap_committed_fwpm"] == 93.75
    assert pooled["live_wake_in_gap_committed_fwpm"] == pooled["revised_gap_committed_fwpm"]


def test_two_pass_manifest_lock_allows_future_subset_rejects_mismatch():
    validate = bench.TurnReviser.validate_manifest
    manifest = dict(past=list(range(34)), train_index_sha256="train", val_index_sha256="val",
                    future=list(range(34, 45)))
    saved = manifest | dict(future=list(range(34, 39)))
    info = dict(in_channels=512, dataset="brandman_2024_text")
    validate(saved, manifest, info, info)
    missing_train = {k: v for k, v in saved.items() if k != "train_index_sha256"}
    for reviser, live in [(missing_train, manifest), (saved, missing_train), (missing_train, missing_train)]:
        with pytest.raises(ValueError, match="train_index_sha256"):
            validate(reviser, live, info, info)
    for key, value in [("past", [0]), ("train_index_sha256", "other"), ("val_index_sha256", "other")]:
        with pytest.raises(ValueError):
            validate(saved | {key: value}, manifest, info, info)
    for key, value in [("dataset", "other"), ("in_channels", 256)]:
        with pytest.raises(ValueError):
            validate(saved, manifest, info | {key: value}, info)
    with pytest.raises(ValueError):
        validate({}, manifest, info, info)


def test_two_pass_zero_prohibited_terminology():
    term = "ora" + "cle"
    for file in [Path(__file__), Path(bench.__file__), Path(sys.modules[ConversationalRollingController.__module__].__file__)]:
        assert term not in file.read_text().casefold()


def test_two_pass_midpause_recovery_and_delivered_words():
    words = ("one", "two", "three", "four", "five", "six")

    class Split:
        days = [0]

        def spikes(self, i):
            return torch.ones(192, 1)

        def reference(self, i):
            return " ".join(words)

    class Backend(Fake):
        eos = 50256

        def decode(self, raw, time_bin):
            text = words[:3] if time_bin <= 106 else (*words[:5], "wrong")
            return Observation(text, (.75,) * len(text), 0, self.eos if time_bin > 112 else None, 0.)

        def activity(self, raw):
            return [float(self.reviser.calls == 0)] * len(raw)

    backend = Backend()
    backend.reviser = RecordingReviser(words)
    args = bench.parser().parse_args(("--val-only --checkpoint-dir . --cache c --alignments a --out o "
                                     "--device cpu --midpause-sec 1 --tail-sec 0 --reviser-ckpt-dir .").split())
    iv = {0: [(520 + j * 200, 720 + j * 200) for j in range(6)]}
    row, = bench.evaluate_day(Split(), [0], [0], iv, backend, args, {"midpause"}, np.random.default_rng(7))
    summary, = bench.summarize([row])
    args.reviser_ckpt_dir = None
    live_backend = Backend()
    live_backend.activity = lambda raw: [1.] * len(raw)
    live_row, = bench.evaluate_day(Split(), [0], [0], iv, live_backend, args, {"midpause"}, np.random.default_rng(7))
    live_summary, = bench.summarize([live_row])
    def gap_fields(metrics):
        return {k: v for k, v in metrics.items()
                if any(term in k for term in ("gap", "fwpm", "false_", "silence_bins", "silence_sec", "idle_"))}
    assert gap_fields(row) == gap_fields(live_row)
    assert gap_fields(summary) == gap_fields(live_summary)
    for metrics in (row, summary):
        assert metrics["live_post_pause_recovery_rate"] == 2/3
        assert metrics["revised_post_pause_recovery_rate"] == 1
        assert metrics["live_delivered_turn_wer"] == metrics["live_stream_wer"] == 1/6
        assert metrics["delivered_turn_wer"] == metrics["stream_wer"] == 0
        assert metrics["pass2_wrong_fixed"] == metrics["pass2_edits_helped"] == 1


def test_two_pass_reviser_window_settings():
    for name, value in [("w_reviser_preroll", 95), ("w_reviser_max", 15),
                         ("reviser_min_lead_bins", -1), ("reviser_max_len_delta", -1)]:
        with pytest.raises(ValueError):
            ConversationalRollingController(Fake(), **{name: value})
    for configured, effective in [(None, 144), (96, 96), (144, 144), (224, 224)]:
        backend = Fake()
        backend.active = False
        backend.obs = Observation(("one",), (.7,), 0, 50256, 0.)
        c = ConversationalRollingController(backend, reviser=RecordingReviser(), w_reviser_preroll=configured,
                                           reviser_trim_hold=False)
        advance(c, 18)
        backend.active = True
        advance(c, 6)
        turn, = c.turns
        assert turn["reviser_window"] == [turn["wake_bin"] - effective, turn["end_bin"]]
        assert turn["reviser_lead_bins"] == effective and turn["from_eos_hold"]


@pytest.mark.parametrize("setup_run", ["v2d_t12"], indirect=True)
def test_conversational_calibration_and_replay_use_recording_day(setup_run):
    argv, _ = setup_run
    directory = Path(argv[argv.index("--checkpoint-dir") + 1])
    args = bench.parser().parse_args(["--val-only", "--cache", "c", "--alignments", "a", "--out", "o",
                                      "--checkpoint-dir", str(directory), "--max-tokens", "2", "--device", "cpu",
                                      "--tail-sec", "0"])
    model, tokenizer = bench.cw.load_causal_model(directory)
    model.configure("zero_shot", adapt_augment="off")
    decoder = bench.Decoder(model.eval(), tokenizer, args)
    calls = []
    model.day_input.register_forward_pre_hook(lambda _, inputs: calls.extend(inputs[1]))
    split = SimpleNamespace(days=[1, 0, 9], offsets=[0, 96, 192, 288], in_channels=model.in_channels,
                            indices=lambda days: [0, 1], reference=lambda i: "Hello",
                            spikes=lambda i: torch.ones(96, model.in_channels))
    intervals = {i: [(960, 1600)] for i in (0, 1, 2)}
    bench.calibrate_ctc(split, [0, 1], intervals, decoder, args)
    assert list(dict.fromkeys(calls)) == [1, 0]
    for i in (0, 2):
        calls.clear()
        rows = list(bench.evaluate_day(split, [i], [i], intervals, decoder, args, {"uncued_single"},
                                       np.random.default_rng(7)))
        assert rows and set(calls) == {split.days[i]}
    assert decoder.day_id == -1


def test_two_pass_cpu_checkpoint_beam_ancestry_and_word_confidence(setup_run, tmp_path):
    argv, _ = setup_run
    live_dir = Path(argv[argv.index("--checkpoint-dir") + 1])
    info = bench.fd.read_run_info(live_dir)
    directory = tmp_path / "reviser"
    directory.mkdir()
    (directory / "backbone").symlink_to(live_dir / "backbone", target_is_directory=True)
    info["architecture"] = dict(day_ids=info["manifest"]["past"], day_input_mode="ortho",
                                adapter_widths=[16, 12, 12, 12])
    bench.fd.write_json(directory / "run.json", info)
    model, _ = bench.fd.load_model(directory)
    checkpoint = directory / "FROZEN.pt"
    bench.fd.save_checkpoint(checkpoint, dict(model=bench.fd.learned_state(model), manifest=info["manifest"]))
    args = bench.parser().parse_args(["--val-only", "--cache", "c", "--alignments", "a", "--out", "o",
                                      "--checkpoint-dir", str(live_dir), "--reviser-ckpt-dir", str(directory),
                                      "--reviser-checkpoint-file", "FROZEN.pt", "--max-tokens", "2", "--device", "cpu"])
    reviser = bench.TurnReviser(args, info["manifest"], info)
    decoder = bench.Decoder(*bench.cw.load_causal_model(live_dir), args)
    decoder.reviser = reviser
    days_seen = []
    reviser.model.day_input.register_forward_pre_hook(lambda _, inputs: days_seen.extend(inputs[1]))
    assert reviser.sha256 == bench.align.file_sha256(checkpoint)
    whisper = reviser.model.whisper
    eos = whisper.config.eos_token_id
    # Hello leads initially, but Good followed by EOS wins across two steps.
    def logits(module, inputs, kwargs, out):
        z = out.logits
        last = kwargs["decoder_input_ids"]
        z.fill_(-30.)
        z[..., 0] = 0.
        z[..., 3] = -.1
        z[last == 0] = 0.
        z[..., eos].masked_fill_(last == 0, .01)
        z[..., eos].masked_fill_(last == 3, 30.)
        return out

    hook = whisper.register_forward_hook(logits, with_kwargs=True)
    try:
        clip = torch.zeros(32, info["in_channels"])
        for beam in (1, 2, 3):
            day = 9 if beam == 3 else 1
            session = bench.decoder_for_day(decoder, day)
            session.reviser.beam_size = beam
            days_seen.clear()
            words = session.reviser.revise(clip, live_words=["different"])
            # Greedy also rescores the selected tokens to compute word confidence.
            assert days_seen == [day] * (2 if beam == 1 else 1)
            assert reviser.day_id == -1
            p_first = 1 / (1 + np.exp(-.1))
            if beam == 1:
                assert words[0][0] == "hello"
                assert words[0][1] == pytest.approx(p_first)
            else:
                assert len(words) == 1 and words[0][0] == "good"
                assert words[0][1] == pytest.approx(1 - p_first)
    finally:
        hook.remove()
