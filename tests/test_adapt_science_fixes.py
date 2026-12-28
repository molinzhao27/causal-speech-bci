"""CPU regressions for the actual validation-only adaptation and scoring paths."""

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import eval_days39_44_unsup_adapt as adapt
from bit_experiments.fettuccine_whisper import InputRecalibration


class Split:
    def __init__(self, keys):
        self.days, self.blocks = np.array(keys).T
        rng = torch.Generator().manual_seed(13)
        self.frames = [torch.randn(16 + i, 2, generator=rng) + i / 2 for i in range(len(keys))]

    def indices(self, days):
        return np.flatnonzero(np.isin(self.days, days)).tolist()

    def spikes(self, i):
        return self.frames[i]


def splits():
    # Deliberately interleave days and leave a train block tied with validation.
    train = Split([(41, 5), (42, 1), (40, 99), (41, 3), (39, 2), (41, 7), (41, 3)])
    val = Split([(41, b) for b in (2, 2, 4, 4, 5, 5, 6, 6)])
    return train, val


def test_reference_cutoffs_with_unsorted_days_and_unequal_frame_counts():
    train, _ = splits()
    val = Split([(42, 1), (41, 6), (41, 2), (41, 5), (40, 1)])
    refs = adapt.build_train_references(train, val, [42, 41, 40])
    for (day, block), ids in {
        (40, 1): [4],
        (41, 2): [2, 4],
        (41, 5): [3, 6],
        (41, 6): [0, 3, 6],
        (42, 1): [0, 2, 3, 4, 5, 6],
    }.items():
        expected = adapt.compute_frame_moments([train.spikes(i) for i in ids])
        for actual, target in zip(refs[day], expected, strict=True):
            torch.testing.assert_close(actual[block], target, rtol=0, atol=0)


def test_no_historical_train_fails_closed():
    with pytest.raises(ValueError, match="No earlier training data"):
        adapt.build_train_references(Split([(0, 2), (0, 3)]), Split([(0, 2)]), [0])


class Probe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))

    def configure(self, condition, **kwargs):
        self.pre_adapter = InputRecalibration(condition, in_channels=2)


@pytest.mark.parametrize("arm", ["block", "day", "online"])
def test_real_arms_ignore_future_validation_and_train(monkeypatch, arm):
    train, val = splits()

    def observe(model, tokenizer, xs, *args, **kwargs):
        assert kwargs["causal_only"] and len(xs) == 1
        x = xs[0]
        return [dict(signal=model.pre_adapter(x[None])[0].detach().clone(),
                     _ctc_active=np.isin(np.arange(len(x)), [3, 4, 7, 8, 9]))]

    # Replace only the expensive model decode. Exercise real moment fitting,
    # InputRecalibration, detector states, prior, transform and finalize_turn.
    monkeypatch.setattr(adapt, "decode_and_score_trials", observe)

    def replay():
        refs = adapt.build_train_references(train, val, [41])[41]
        options = dict(c_beam=2, f_beam=8, max_tokens=4)
        if arm == "online":
            rows = adapt.run_online_turn_gated_arm(
                Probe(), None, val.frames, 41, *refs, None, day_blocks=val.blocks,
                min_class_bins=2, max_turns=3, **options,
            )
        else:
            rows = adapt.run_moment_matching_arm(
                Probe(), None, val.frames, 41, val.blocks, *refs, None,
                mode="causal", alpha=0.75, group_by_block=arm == "block", **options,
            )
        return [row["signal"] for row in rows]

    before = replay()
    assert not torch.equal(before[1], val.frames[1])
    for cut in range(1, len(before)):
        original = val.frames
        val.frames = original[:cut] + [x * -3 + 4 for x in original[cut:]]
        after = replay()
        val.frames = original
        assert max((before[j] - after[j]).abs().max().item() for j in range(cut)) == 0.0
        assert not torch.equal(before[cut], after[cut])

    for i in train.indices([41, 42]):
        original = train.frames[i]
        train.frames[i] = original * 2 + 6
        after = replay()
        train.frames[i] = original
        block = train.blocks[i]
        protected = [j for j, b in enumerate(val.blocks) if b <= block or train.days[i] > 41]
        assert max((before[j] - after[j]).abs().max().item() for j in protected) == 0.0
        if len(protected) < len(before):
            assert not torch.equal(before[-1], after[-1])

    # Day-wide arms must retain prior validation turns across the block boundary.
    val.frames[1] = val.frames[1] + 2
    assert torch.equal(before[2], replay()[2]) == (arm == "block")


def test_causal_decode_skips_bidirectional_encoder_beam_and_forced_scores(monkeypatch):
    model = Probe()
    model.neural_capacity = 64
    model.whisper = SimpleNamespace(config=SimpleNamespace(eos_token_id=9))
    model.ctc_log_probs = lambda enc: (torch.zeros(1, 32, 2).log_softmax(-1), torch.tensor([32]))
    calls = []

    def encode(model, xs, days, *, bidirectional):
        calls.append(("encode", bidirectional))
        return bidirectional

    def beam(model, tokenizer, enc, *args, **kwargs):
        calls.append(("beam", enc))
        return [(int(enc),)]

    class Decoder:
        def __init__(self, model, hidden):
            self.hidden = hidden

        def sequence_scores(self, paths, prompt):
            calls.append(("score", self.hidden))
            return [-1.0] * len(paths)

    deps = dict(fd=SimpleNamespace(autocast=lambda device: nullcontext()), flush=adapt.flush,
                vector_encode=encode, native_beam=beam, ProjectedDecoder=Decoder,
                valid_hidden=lambda enc, i: enc, eos_paths=lambda paths, i, eos: paths,
                text_of=lambda tokenizer, path: "future" if path[0] else "past")
    monkeypatch.setattr(adapt, "_import_adapt_deps", lambda: deps)
    args = model, SimpleNamespace(prefix_tokens=[]), [torch.zeros(8, 2)], [41], Decoder(model, "bg")
    row = adapt.decode_and_score_trials(*args)[0]
    assert calls == [("encode", False), ("beam", False), ("score", False), ("score", "bg")]
    assert row["texts"] == ["past"] and row["beam_F8"] == row["forced_F"] == []
    mixed = adapt.decode_and_score_trials(*args, causal_only=False)[0]
    assert mixed["texts"] == ["past", "future"] and mixed["beam_F8"] == [1]


def candidates():
    return dict(texts=["past", "other words"], beam_C32=[0, 1], c32_top1_text="past",
                forced_C=[-3.0, -4.0], forced_bg=[-1.0, -1.0], forced_F=[-500.0, 500.0])


def evaluate(row, **opts):
    return adapt.score_arm_predictions({1: row}, {1: "past"}, {1: 41}, **opts)


def test_causal_flags_and_f8_rejection():
    parser = adapt.build_parser()
    defaults = parser.parse_args(["--val-only"])
    assert defaults.causal_only and not defaults.allow_missing_lm_penalty
    assert not parser.parse_args(["--val-only", "--no-causal-only"]).causal_only
    opts = parser.parse_args(["--val-only", "--causal-only"])
    row = dict(candidates(), beam_F8=[1], f8_top1_text="other words")
    with pytest.raises(ValueError, match="F8"):
        adapt.pick_unsupervised_pseudo_labels([row], causal_only=opts.causal_only)
    with pytest.raises(ValueError, match="F8"):
        evaluate(row, causal_only=opts.causal_only)
    assert adapt.pick_unsupervised_pseudo_labels([row], causal_only=False)[0] == ["other words"]


def test_causal_forces_zero_pass2_and_restricts_oracle_and_lm_to_c_beam():
    row = candidates()
    assert adapt.pick_unsupervised_pseudo_labels([row], w_pass2=1.0)[0] == ["past"]
    assert evaluate(row, w_pass2=1.0)["ac_map_edits"] == 0
    row.update(beam_C32=[1], c32_top1_text="other words")
    opts = dict(lm_scores_by_text={"other words": -1.0})
    assert adapt.pick_unsupervised_pseudo_labels([row], **opts)[0] == ["other words"]
    result = evaluate(row, **opts)
    assert result["f8_top1_edits"] is None
    assert result["oracle_edits"] == result["lm_map_edits"] == 2


@pytest.mark.parametrize("lookup", [{}, {"past": -10.0}])
def test_missing_lm_fails_for_every_candidate(lookup):
    with pytest.raises(KeyError, match="Missing LM score"):
        adapt.pick_unsupervised_pseudo_labels([candidates()], lm_scores_by_text=lookup)
    with pytest.raises(KeyError, match="Missing LM score"):
        evaluate(candidates(), lm_scores_by_text=lookup)


def test_explicit_lm_penalty_equals_complete_lookup_for_both_paths():
    args = adapt.build_parser().parse_args(["--val-only", "--allow-missing-lm-penalty"])
    fallback = dict(lm_scores_by_text={"past": -18.0}, allow_missing_lm_penalty=args.allow_missing_lm_penalty)
    complete = dict(lm_scores_by_text={"past": -18.0, "other words": -24.0})
    labels = adapt.pick_unsupervised_pseudo_labels([candidates()], **fallback)
    assert labels == adapt.pick_unsupervised_pseudo_labels([candidates()], **complete)
    assert labels[0] == ["past"]
    scored = evaluate(candidates(), **fallback)
    assert scored["missing_lm_texts"] == 1 and scored["lm_map_edits"] == 0
    assert scored == dict(evaluate(candidates(), **complete), missing_lm_texts=1)


def test_rescore_incomplete_cache_is_explicit(monkeypatch, tmp_path):
    path = tmp_path / "candidates.json"
    path.write_text(json.dumps(dict(
        arms={"baseline_zero_shot": {"1": candidates()}}, days={"1": 41}, references={"1": "past"},
    )))
    fake = SimpleNamespace(
        parse_model_specs=lambda specs: [("fixture", "fixture")], FALLBACK_MODELS={},
        score_hf_model_on_wave4=lambda *a, **kw: {"text_scores": {"past": -18.0}},
    )
    monkeypatch.setitem(sys.modules, "eval_surprisal_multilm", fake)
    options = dict(models_spec="fixture", device="cpu", batch_size=1)
    with pytest.raises(KeyError, match="other words"):
        adapt.rescore_adapted_candidates_with_lms(path, tmp_path, **options)
    assert "lm_scores" not in json.loads(path.read_text())
    result = adapt.rescore_adapted_candidates_with_lms(path, tmp_path, **options, allow_missing_lm_penalty=True)
    assert result["baseline_zero_shot"]["fixture"]["missing_lm_texts"] == 1
    assert json.loads(path.read_text())["lm_rescore_settings"]["penalized_texts"] == {"fixture": ["other words"]}


def test_cli_routes_block_references_and_scoring_through_all_arms(monkeypatch, tmp_path):
    train, val = splits()
    cache = tmp_path / "tiny.h5"
    with h5py.File(cache, "w") as f:
        f.attrs["dataset"] = "brandman_2024_text"
        for name, split in (("train", train), ("val", val)):
            group = f.create_group(name)
            group["day_idx"] = split.days
            group["day"] = [f"[2025, 1, {d - 38}]" for d in split.days]
            group["block"] = split.blocks
            group["trial_num"] = np.arange(len(split.frames))[::-1]
            group["offsets"] = np.cumsum([0, *map(len, split.frames)])
            group["spikes"] = torch.cat(split.frames).numpy()
        f["val"]["sentence"] = ["past"] * len(val.frames)
    wave = tmp_path / "wave.json"
    wave.write_text(json.dumps(dict(
        ledger={"trials": [{"text": ["past"]}]},
        nbest={"trials": [{"lm_text": [0], "w8": {"period": [-1.0]}}]},
    )))
    model = Probe()
    model.in_channels = 2
    model.configure("zero_shot")
    deps = adapt._import_adapt_deps()
    deps.update(vector_encode=lambda *a, **kw: None, valid_hidden=lambda *a: None, ProjectedDecoder=lambda *a: None)
    monkeypatch.setattr(adapt, "_import_adapt_deps", lambda: deps)
    monkeypatch.setattr(adapt, "load_soup3_model", lambda *a, **kw: (model, None, {}, "fixture"))
    monkeypatch.setattr(adapt, "fit_pre_adapter_unsup", lambda *a, **kw: {"param_l2": 0.0})

    def decode(model, tokenizer, xs, *args, **kwargs):
        assert kwargs["causal_only"]
        return [dict(candidates(), forced_F=[], beam_F8=[], _ctc_active=np.zeros(len(x), bool),
                     signal=model.pre_adapter(x[None])[0].tolist()) for x in xs]

    monkeypatch.setattr(adapt, "decode_and_score_trials", decode)
    argv = ["--val-only", "--cache", str(cache), "--wave4-json", str(wave), "--device", "cpu",
            "--out-dir", str(tmp_path), "--target-days", "41", "--alphas", "0.5"]
    with pytest.raises(KeyError, match="other words"):
        adapt.main(argv)
    assert adapt.main([*argv, "--allow-missing-lm-penalty"]) == 0
    summary = json.loads((tmp_path / "unsup_adapt_summary.json").read_text())
    assert summary["causal_only"] and summary["allow_missing_lm_penalty"]
    assert all(s["missing_lm_texts"] == len(val.frames) for s in summary["arms"].values())
    payload = json.loads((tmp_path / "days39_44_adapted_candidates.json").read_text())
    assert payload["f_beam"] == 0
    # In native physical order trial 1 precedes 0. The first block has
    # no earlier same-day training data and must use days 39 and 40.
    source = adapt.compute_frame_moments([val.spikes(1)])
    target = adapt.compute_frame_moments([train.spikes(2), train.spikes(4)])
    expected = adapt.transform_with_shrinkage_moments(val.spikes(0), *source, *target, 0.5)
    actual = payload["arms"]["mm_causal_a0.5"]["0"]["signal"]
    torch.testing.assert_close(torch.tensor(actual), expected)
