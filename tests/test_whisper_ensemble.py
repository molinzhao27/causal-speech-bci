"""Reference-free synthetic tests plus the public-in-repo validation replay."""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
pytest.importorskip("transformers")
from test_causal_fettuccine_whisper import TINY_PROMPT, TINY_WIDTHS, _make_tiny_backbone

from bit_experiments import causal_fettuccine_whisper as cw
from bit_experiments import whisper_ensemble as we
from bit_experiments.fettuccine_whisper import FettuccineWhisper


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def tiny(causal=False, multilingual=False, *, inter=False):
    backbone = _make_tiny_backbone(eos_token_id=99 if multilingual else 100, encoder_layers=6 if inter else 2)
    backbone.generation_config.suppress_tokens = [1, 7, 105]
    backbone.generation_config.begin_suppress_tokens = [0, 9, backbone.config.eos_token_id]
    if causal:
        model = cw.CausalFettuccineWhisper(
            backbone,
            TINY_WIDTHS,
            in_channels=16,
            max_source_positions=68,
            prefix_sink_bins=4,
            unet_causal_mode="frame_ln",
            inter_ctc_layer=6 if inter else 0,
        )
    else:
        model = FettuccineWhisper(backbone, TINY_WIDTHS, in_channels=16, aux_ctc_type="phoneme41", aux_ctc_weight=0.1)
    model.configure("zero_shot", "off")
    return model.eval().requires_grad_(False)


@pytest.mark.parametrize("causal,multilingual", [(False, False), (False, True), (True, False)])
def test_beam_one_matches_greedy_and_forced_scores_are_allowed_eos_sums(causal, multilingual):
    model = tiny(causal, multilingual)
    x = torch.randn(44, 16)
    enc = model.encode([x])
    d = we.ProjectedDecoder.from_encoder(model, enc)
    prompt = TINY_PROMPT + ((111,) if multilingual else ())
    native = model.greedy([x], prompt, 12)[0]
    greedy = d.beam(prompt, 1, max_tokens=12)[0]
    assert list(greedy.tokens) == native.tokens and greedy.complete == native.complete
    # Independent full forward (without the cached encoder KV) and dense masked reference.
    paths = [(2, 0, 9), (3,), (12, 3, 2, 4, 2), (4, 0)]
    expected = []
    for path in paths:
        ids = torch.tensor([[*prompt, *path]])
        h = model.whisper.model.decoder(
            input_ids=ids, encoder_hidden_states=enc.last_hidden_state, use_cache=False
        ).last_hidden_state
        logits = model.whisper.proj_out(h)[0, len(prompt) - 1 :].double()
        logits[:, [1, 7]] = -math.inf
        logits[:, d.eos + 1 :] = -math.inf
        logits[0, [0, 9, d.eos]] = -math.inf
        expected.append(float(logits.log_softmax(-1)[range(len(path) + 1), [*path, d.eos]].sum()))
    assert d.sequence_scores(paths, prompt, batch_size=3) == pytest.approx(expected, abs=4e-6)
    assert d.sequence_scores([(7,), (9,), ()], prompt) == [-math.inf] * 3
    with pytest.raises(ValueError, match="lexical"):
        d.sequence_scores([(d.eos,)], prompt)
    assert d.sequence_scores([], prompt) == []
    # Give <|nocaptions|>, timestamps and suppressed lexical IDs arbitrarily large mass.
    logits = torch.randn(2, model.whisper.config.vocab_size)
    ref = d._allowed_log_softmax(logits, step1=True)
    logits[:, d.eos + 1 :] = 1e6
    logits[:, [0, 1, 7, 9]] = 1e6
    assert torch.equal(ref, d._allowed_log_softmax(logits, step1=True))
    assert torch.allclose(ref.exp().sum(-1), torch.ones(2))


@pytest.mark.parametrize("width", [4, 32, 64])
def test_ensemble_matches_independent_raw_forcing_after_branching(width):
    model = tiny()
    a, b, bg = (we.ProjectedDecoder(model, torch.randn(1, n, 16)) for n in (15, 23, 9))
    paths = we.ensemble_beam([a, b], [0.6, 0.4], TINY_PROMPT, width=width, max_tokens=5, background=bg, gamma_step=0.1)
    assert len(paths) == width and all(p.complete and 1 <= len(p.tokens) < 5 for p in paths)
    assert all(p.rank == pytest.approx(p.logprob / (len(p.tokens) + 1) ** 0.2) for p in paths)
    assert len({p.tokens for p in paths}) == width
    assert all(p.rank >= q.rank for p, q in itertools.pairwise(paths))
    scores = np.array([d.sequence_scores([p.tokens for p in paths], TINY_PROMPT) for d in (a, b, bg)])
    np.testing.assert_allclose([p.logprob for p in paths], np.array([0.6, 0.4, -0.1]) @ scores, atol=4e-6)
    with pytest.raises(ValueError, match="identical tokenizer"):
        we.ensemble_beam([a, we.ProjectedDecoder(tiny(False, True), b.hidden)], [0.6, 0.4], TINY_PROMPT)


def test_fusion_precedes_pruning_and_suppression_stays_finite():
    class Fixed:
        hidden = torch.zeros(1, 1, 2)
        whisper = SimpleNamespace(config=SimpleNamespace(max_target_positions=12, vocab_size=6))
        eos, forbidden, initial, vocab_key = 3, [], [3], None

        def __init__(self, row):
            self.row = row

        def next_logprobs(self, ids, cache, *, step1):
            p = self.row if step1 else [0.001, 0.001, 0.001, 0.997]
            return torch.tensor([p]).log().expand(len(ids), -1)

    a, b = Fixed([0.51, 0.01, 0.48, 0.0]), Fixed([0.01, 0.51, 0.48, 0.0])
    assert [we.ensemble_beam([x], [1.0], [4], width=1)[0].tokens for x in (a, b)] == [(0,), (1,)]
    fused = we.ensemble_beam([a, b], [0.5, 0.5], [4], width=1, background=a, gamma_step=0.01)[0]
    assert fused.tokens == (2,) and fused.complete and math.isfinite(fused.logprob)


def test_global_dedup_linear_then_marginal_and_best_background():
    groups = we.pool_paths(
        [(1, 2), (3,), (1, 2), (5,), (6,)],
        ["ALPHA.", "alpha", "alpha", "beta", ""],
        [0, 1, 3, 4, 0, 2],
        {"a": [-5.0, -1.0, -5.0, -2.0, 0.0], "b": [0.0, -7.0, 0.0, -4.0, 0.0]},
        {"a": 0.75, "b": 0.25},
    )
    assert [g.text for g in groups] == ["alpha", "beta"]
    assert groups[0].paths == (0, 1) and groups[0].best == 1
    assert groups[0].acoustic == pytest.approx(np.logaddexp(-3.75, -2.5))
    assert groups[1].acoustic == -2.5


def test_exact_ctc_against_enumeration_including_repeats_and_blank():
    logp = torch.tensor(
        [[0.6, 0.2, 0.2], [0.3, 0.6, 0.1], [0.7, 0.2, 0.1], [0.05, 0.8, 0.15]], dtype=torch.float64
    ).log()
    targets = [[], [1, 1], [1, 2], [2], [1, 1, 1]]
    actual = we.ctc_log_scores(logp, targets, batch_size=2)
    for seq, score in zip(targets, actual, strict=True):
        paths = [
            (float(sum(logp[i, v] for i, v in enumerate(path))), path)
            for path in itertools.product(range(3), repeat=4)
            if [v for v, _ in itertools.groupby(path) if v] == seq
        ]
        if not paths:
            assert score == -math.inf
            with pytest.raises(ValueError, match="no CTC alignment"):
                we.ctc_viterbi(logp, seq)
            continue
        exact = np.logaddexp.reduce([p for p, _ in paths])
        assert score == pytest.approx((exact - float(logp[:, 0].sum())) / max(1, len(seq)))
        best = max(paths)[1]
        spans = we.ctc_viterbi(logp, seq)
        rebuilt = [0] * 4
        for v, (lo, hi) in zip(seq, spans, strict=True):
            rebuilt[lo:hi] = [v] * (hi - lo)
        assert tuple(rebuilt) == best
    with pytest.raises(ValueError, match="blank"):
        we.ctc_log_scores(logp, [[0]])


def test_heads_and_silence_are_view_specific(monkeypatch):
    ca, off = tiny(True, inter=True), tiny()
    raw = torch.randn(37, 16)
    enc = ca.encode([raw, raw[:16]], apply_jitter=False)
    lp = we.sirloin_ctc(ca, enc, row=1)
    assert lp["L12"].shape == (16, 28) and lp["L6"].shape == (16, 41)
    torch.testing.assert_close(lp["L12"], ca.ctc_head(enc.last_hidden_state[1, 4:20]).log_softmax(-1))
    torch.testing.assert_close(lp["L6"], ca.inter_ctc_head(enc.inter_hidden[1, :16]).log_softmax(-1))
    features = off.adapter_features([raw])
    assert we.offline_ctc(off, features, len(raw)).shape == (37, 41)
    assert we.offline_ctc(off, features, 100).shape == (64, 41)
    assert we.offline_ctc(off, features.repeat(1, 40, 1), 1613).shape == (1500, 41)
    with pytest.raises(ValueError, match="unflushed"):
        we.offline_ctc(off, features, 0)
    assert we.ProjectedDecoder.silence(ca).hidden.shape[1] == 68
    assert we.ProjectedDecoder.silence(off).hidden.shape[1] == 64
    calls = []
    monkeypatch.setattr(we.fd, "phoneme_ctc_encoder", lambda: lambda s: calls.append(s) or [8, 40, 7, 40])
    assert we.ctc_targets(["Hello world!"], 41) == [[8, 40, 7, 40]]
    assert calls == ["hello world"]


def test_differing_word_masks_use_candidates_and_preserve_duration():
    x = torch.full((42, 28), -10.0)
    x[:, 0] = -1.0
    for i, ch in enumerate(cw.encode_ctc_text("a b c")):
        x[5 + 6 * i, ch] = 4.0
    x[17, 5] = 4.0
    mask, control = we.differing_word_masks(x.log_softmax(-1), "a b c", "a d c", raw_bins=35, seed=3, padding=2)
    assert mask.nonzero().flatten().tolist() == list(range(15, 20))
    assert mask.sum() == control.sum() and not torch.equal(mask, control)
    assert not we.differing_word_masks(x, "a b", "a b", raw_bins=35, seed=1).any()


import eval_wer2_phase0 as phase


def test_split_blocks_equal_prompts_and_validation():
    refs = ["A!", "b", "to go", "john", "yes", "a", "B!", "next", "other", "no"]
    days = [0] * 5 + [1] * 5
    fit, held = phase.prompt_split(refs, days, fraction=0.4, blocked=["to go", "b"])
    assert len(held) == 4 and len(fit) == 6
    assert set(fit).isdisjoint(held)
    assert {days[i] for i in fit} == {0, 1}
    assert {we.normalize(refs[i]) for i in fit}.isdisjoint(we.normalize(refs[i]) for i in held)
    assert {1, 2, 6}.issubset(fit)
    assert (fit, held) == phase.prompt_split(refs, days, fraction=0.4, blocked=["to go", "b"])
    with pytest.raises(SystemExit):
        phase.parser().parse_args(["--stage", "replay"])
    with pytest.raises(SystemExit):
        phase.parser().parse_args(["--stage", "replay", "--val-only", "--split", "test"])


def test_wave4_at_both_widths_and_reference_free_join():
    if not phase.WAVE.exists():
        pytest.skip("Missing validation ledger")
    d = phase.wave4()
    checks, _ = phase.replay(d)
    assert checks["C16"]["matched_saved"] == 713 and checks["C16"]["map_edits"] == 175
    assert checks["C32"]["oracle"] == 67 and checks["C32"]["mbr_edits"] == 165
    assert checks["C32"]["map_edits"] == 167
    i = next(i for i, n in enumerate(d["nbest"]["trials"]) if 0 not in n["text"])
    d["ledger"]["trials"][i]["text"][0] = "a deliberately impossible choice"
    assert "a deliberately impossible choice" not in phase.archived_case(d, i)["texts"]


def test_saved_output_audit_checks_all_trials_without_refitting(tmp_path, monkeypatch):
    if not phase.WAVE.exists():
        pytest.skip("Missing validation ledger")
    d = phase.wave4()
    checks, control = phase.replay(d)
    metadata = {"words": [r["words"] for r in d["ledger"]["trials"]]}
    refs = [r["text"][0] for r in d["ledger"]["trials"]]
    work = tmp_path / "_phase0_work"
    frozen = {"generator_sha256": "gen", "plans": {"A": (phase.BASE, "A")}}
    phase.write_json(work / "frozen.json", frozen)
    with (work / "shard-0.jsonl").open("w") as stream:
        for i in range(phase.NUM_VAL):
            row = phase.archived_case(d, i)
            record = {key: row[key] for key in ("trial", "texts", "beam", "split")}
            stream.write(json.dumps(record | {"signature": "gen"}) + "\n")
    selections = [{} for _ in refs]
    arms = {}
    for name, (pred, pools) in control.items():
        errs = [phase.text_errors(r, t) for r, t in zip(refs, pred, strict=True)]
        oracle = [min(phase.text_errors(r, t) for t in ts) for r, ts in zip(refs, pools, strict=True)]
        keys = [phase.fingerprint((i, t))[:16] for i, t in enumerate(pred)]
        for i, key in enumerate(keys):
            selections[i][key] = pred[i]
        stats = {
            "edits": sum(errs),
            "sdi": [sum(errs), 0, 0],
            "wer_pct": 100 * sum(errs) / 4675,
            "oracle": sum(oracle),
            "regret": sum(errs) - sum(oracle),
        }
        arm = {
            "selected": keys,
            "edits_by_trial": errs,
            "oracle_by_trial": oracle,
            "pairs": sum(map(len, pools)),
            "strata": {"all": stats},
        }
        arms["archive." + name] = arm
        if name.startswith("C32"):
            arms["A." + name.split("_")[1]] = arm
    ledger = {
        **frozen,
        "val_only": True,
        "cohort": {"split": "val"},
        "metadata": metadata,
        "replay": checks,
        "frozen_sha256": phase.fingerprint(frozen),
        "arms": arms,
        "selected_texts": selections,
    }
    phase.write_json(tmp_path / "phase0_ledger.json", ledger)
    (tmp_path / "summary.md").write_text("verified")
    monkeypatch.setattr(phase, "format_summary", lambda _: "verified")
    monkeypatch.setattr(phase, "replay", lambda _: (checks, control))
    args = SimpleNamespace(work=work, out=tmp_path, wave4=phase.WAVE)
    phase.verify_results(args)
    arms["A.MBR"]["edits_by_trial"][20] += 1
    phase.write_json(tmp_path / "phase0_ledger.json", ledger)
    with pytest.raises(ValueError, match="edit count"):
        phase.verify_results(args)


def test_checkpoint_journal_requires_full_lines_and_signature(tmp_path):
    journal = tmp_path / "shard-0.jsonl"
    valid = {"split": "train", "trial": 5, "signature": "abc"}
    journal.write_text(json.dumps(valid) + "\n" + '{"split":')
    assert phase.resume_shard(journal, "abc") == {("train", 5)}
    assert list(phase.shard_records(tmp_path)) == [valid]
    with pytest.raises(ValueError):
        phase.resume_shard(journal, "different")
    journal.write_text(journal.read_text() * 2)
    with pytest.raises(ValueError):
        phase.resume_shard(journal, "abc")


def test_actual_generation_on_tiny_synthetic_models(monkeypatch, tmp_path):
    torch.manual_seed(185)

    class Tokenizer:
        prefix_tokens = TINY_PROMPT

        def batch_decode(self, paths, **kwargs):
            return ["cat" if tokens[0] % 2 else "cap" for tokens in paths]

        def encode(self, text, **kwargs):
            return [3, 12, 13, 14, 15] if text == "cat" else [2]

        def decode(self, path, **kwargs):
            return self.batch_decode([path])[0]

    key = ("tiny", TINY_PROMPT, 100)
    experts = {}
    for name in "CTRM":
        model = tiny(name != "T", inter=name == "C")
        if name == "C":
            model.mode_embedding = torch.nn.Embedding(2, 16).requires_grad_(False)
        experts[name] = phase.Expert(model, Tokenizer(), key, name, we.ProjectedDecoder.silence(model, vocab_key=key))
    monkeypatch.setattr(we.fd, "phoneme_ctc_encoder", lambda: lambda t: [8, 40])
    raw = torch.randn(35, 16)
    assert all(v["matched"] for v in phase.verify_greedy(experts, raw, 0).values())
    archived = {"beam": {"C32": [0, 1], "F8": [1]}, "paths": [[3], [2]], "texts": ["cat", "cap"]}
    with torch.inference_mode():
        row = phase.generate_case(experts, raw, 0, "val", 0, archived)
        train = phase.generate_case(experts, raw, 0, "train", 0, expand_train=True)
    assert set(train["beam"]) == {"C32", "F8", "F32", "T32", "R32", "M32", "E"}
    for beam in ("F32", "C64", "C128", "T32", "R32", "M32", "E", "ET", "EM", "ER", "ETM"):
        assert len(row["beam"][beam]) == (int(beam[1:]) if beam.startswith("C") else 32)
    assert set(row["ctc"]) == {"aux", "L6", "L12"}
    phase.validate_generation_row(row, expanded=True)
    phase.validate_generation_row(train, expanded=True)
    with pytest.raises(ValueError, match="cannot contain labels"):
        phase.validate_generation_row(row | {"ref": "forbidden"}, expanded=True)
    with pytest.raises(ValueError, match="nonfinite"):
        phase.validate_generation_row(row | {"lp": row["lp"] | {"T": [float("nan")]}}, expanded=True)
    with pytest.raises(ValueError, match="outside"):
        phase.validate_generation_row(row | {"beam": row["beam"] | {"F8": [-1]}}, expanded=True)
    assert "reference" not in row
    assert set(row["lp"]) == {"bg", "bgT", "bgR", "bgM", "C", "F", "R", "T", "M"}
    assert len(set(row["paths"])) == len(row["paths"])
    assert np.isfinite([*row["lp"].values()]).all()
    with torch.inference_mode():
        extra = phase.generate_case(
            experts | {"X0": experts["T"]}, raw, 0, "val", 0, archived, reuse=row, repair=("cat",)
        )
        assert phase.generate_case(experts, raw, 0, "train", 0, reuse=train) == train
        with pytest.raises(ValueError, match="metadata"):
            phase.generate_case(experts, raw, 0, "train", 1, reuse=train)
    assert extra["beam"]["repair"] and not row["beam"]["repair"]
    assert extra["beam"]["EX0"] and extra["beam"]["X032"]
    assert len(extra["lp"]["X0"]) == len(extra["lp"]["bgX0"]) == len(extra["paths"])
    for field in ("lp", "ctc"):
        for key, values in row[field].items():
            assert extra[field][key][: len(values)] == values
            assert len(extra[field][key]) == len(extra["paths"])
    assert extra["timing"]["C128"] == row["timing"]["C128"]

    # Exercise the same six-dose pilot used by the two Franklin workers.
    synthetic = tmp_path / "synthetic.h5"
    with phase.h5py.File(synthetic, "w"):
        pass

    def read_train_only(f, split):
        assert split == "train"
        return SimpleNamespace(spikes=lambda i: raw, days=[0])

    monkeypatch.setattr(phase.fd, "CacheSplit", read_train_only)
    monkeypatch.setattr(phase, "NUM_VAL", 1)
    monkeypatch.setattr(phase, "archived_case", lambda *_: row)
    args = SimpleNamespace(work=tmp_path, workers=1, pilot_dir=tmp_path, cache=synthetic)
    profile = phase.calibration_pilot(0, args, experts, {}, {"calibration": [0]}, "cpu")
    assert len(profile["pilots"]) == 6
    assert profile["target_median"] == phase.acoustic_gap(row)
    assert profile == json.loads((tmp_path / "matched/profile.json").read_text())


def test_extension_requires_matching_calibration_identity(tmp_path):
    meta = {
        "val_only": True,
        "workers": 1,
        "split_sha256": "split",
        "manifest": {},
        "extra_proposals": phase.fingerprint({}),
    }
    digests = dict.fromkeys(phase.CHECKPOINTS, "sha")
    signature = phase.fingerprint([phase.CACHE_VERSION, 1, digests, "split", meta["extra_proposals"]])
    profile = {"noise_sd": 0.9}
    matched = phase.fingerprint([signature, profile])
    phase.write_json(tmp_path / "cohort.json", meta)
    phase.write_json(tmp_path / "matched/profile.json", profile)
    phase.write_json(tmp_path / "model-0.json", {"signature": signature, "models": digests})
    phase.write_json(tmp_path / "matched/model-0.json", {"signature": matched, "models": digests})
    origin = phase.inherited_manifest(tmp_path, meta)
    phase.write_json(tmp_path / "shard-0.jsonl", {"split": "val", "trial": 0, "signature": signature})
    phase.write_json(tmp_path / "matched/shard-0.jsonl", {"split": "train", "trial": 2, "signature": matched})
    jobs = [("train", 2), ("val", 0)]
    assert set(phase.inherited_rows(tmp_path, origin, jobs, 0)) == set(jobs)
    with pytest.raises(ValueError, match="Incomplete"):
        phase.inherited_rows(tmp_path, origin, jobs + [("train", 4)], 0)
    with pytest.raises(ValueError, match="original"):
        phase.inherited_manifest(tmp_path, meta | {"split_sha256": "new"})
    phase.write_json(tmp_path / "matched/profile.json", {"noise_sd": 1.8})
    with pytest.raises(ValueError, match="calibration"):
        phase.inherited_manifest(tmp_path, meta)


def synthetic_calibration():
    rows, labels = [], {}
    for i in range(20):
        a, b = ("purple" if i % 2 else "blue") + " jade", "a green " + chr(97 + i)
        rows.append(
            {
                "split": "train",
                "trial": i,
                "day": i % 3,
                "bins": 4,
                "paths": [(4, 1), (5, 2), (6,), (6,)],
                "texts": [a, b, b, b],
                "beam": {"C32": [0, 1], "F8": [2, 3, 1]},
                "lp": {
                    "C": [-1.0, -2.0, -2.5, -2.5],
                    "F": [-1.0, -3.0, -4.0, -4.0],
                    "bg": [-1.0, -2.0, -2.0, -2.0],
                    "T": [-16.0, -0.03, -0.2, -0.2],
                    "bgT": [-5.0, -3.0, -4.0, -4.0],
                    "R": [-2.0, -8.0, -1.0, -1.0],
                    "bgR": [-10.0] * 4,
                    "M": [-3.0] * 4,
                    "bgM": [-5.0] * 4,
                },
                "lm": {a: -4.0, b: -6.0},
                "ctc": {"L6": [-1.0, 3.0, 3.0, 3.0], "L12": [1.0] * 4, "aux": [-3.0] * 4},
                "surprisal": float(i + 1),
                "span": {"indices": [0, 1], "evidence": -0.4},
            }
        )
        labels[str(i)] = b
    return rows, {"prior_counts": {"green": 8, "purple": 10}, "calibration": list(range(20)), "cal_labels": labels}


def test_teacher_votes_once_per_text_and_length_applies_per_bpe_path():
    rows, meta = synthetic_calibration()
    row = rows[0]
    row["beam"].update(T32=[1, 2, 0], R32=[2], M32=[0, 2, 3])
    a, b = row["texts"][:2]
    assert phase.teacher_agreement(row) == {a: 1 + 1 / 3, b: 2.5}
    features = phase.rank_data([row], phase.BASE, ("agreement", "tokens"), meta, 5.0)
    assert features.texts == [[a, b]]
    np.testing.assert_allclose(features.other_x, [[1 + 1 / 3, 0], [2.5, 0], [2.5, 0]])
    np.testing.assert_array_equal(features.path_x, [[0, 2], [0, 2], [0, 1]])
    assert "tokens" not in row["lp"]
    row["trial"] = 87
    shuffled = phase.rank_data([row], ("F8", "C32"), ("agreement", "tokens"), meta, 5.0, shuffle=True)
    assert dict(zip(shuffled.texts[0], shuffled.scores([0.3, 0.1]), strict=True)) == pytest.approx(
        dict(zip(features.texts[0], features.scores([0.3, 0.1]), strict=True))
    )


def test_ragged_path_pooling_and_exact_analytic_gradient():
    rows, meta = synthetic_calibration()
    names = ("T", "bgT", "L6", "gate", "span")
    data = phase.rank_data(rows, phase.BASE, names, meta, 8.0)
    zero = np.zeros(len(names))
    groups = phase.pooled(rows[0], phase.BASE)
    np.testing.assert_allclose(data.scores(zero)[:2], phase.wave_scores(rows[0], groups))
    logits = data.scores(np.array([0.1, 0.025, 0.0, 0.0, 0.0]))
    forced = phase.pooled(rows[0], phase.BASE, phase.VIEWS | {"T": 0.1})
    np.testing.assert_allclose(
        logits[:2],
        phase.wave_scores(rows[0], forced) - 0.025 * np.array([rows[0]["lp"]["bgT"][g.best] for g in forced]),
    )
    assert len(logits) == 40 and len(data.path0) == 60
    obj = phase.listwise_objective(
        data, np.tile([1, 0], len(rows)), np.arange(len(rows)) % 2 == 0, np.linspace(0.5, 1.5, len(names))
    )
    w = np.array([0.05, 0.04, 0.3, 0.12, 0.1])
    expected = np.array([(obj(w + step)[0] - obj(w - step)[0]) / (2.0e-6) for step in np.eye(len(w)) * 1.0e-6])
    np.testing.assert_allclose(expected, obj(w)[1], atol=2e-8)


def test_train_folds_learn_teacher_and_cannot_see_validation():
    rows, meta = synthetic_calibration()
    fit = phase.fit_ranker(rows, meta, ("T", "bgT"))
    assert fit["weights"][0] > 0 and fit["weights"][1] == 0.0
    assert fit["train_oof_mbr_edits"] == fit["train_oof_map_edits"] == 0
    strange = [r | {"reference": "misleading", "oracle": 0, "id": 80, "edits": [-10, -50]} for r in rows]
    assert phase.fit_ranker(strange, meta, ("T", "bgT")) == fit
    assert fit["fit"]["double_weight_trials"] == 0
    assert phase.fit_ranker(rows, meta, ("T", "bgT"), close_weight=True)["fit"]["double_weight_trials"] == 20
    with pytest.raises(ValueError, match="Only train"):
        phase.fit_ranker([*rows[:-1], rows[-1] | {"split": "val"}], meta, ("T",))
    with pytest.raises(ValueError, match="18"):
        phase.fit_ranker(rows, meta, ["gate"] + [f"f{i}" for i in range(15)])
    with pytest.raises(ValueError, match="12"):
        phase.fit_ranker(rows, meta, ["gate"] + [f"f{i}" for i in range(9)], max_dof=12)
    with pytest.raises(ValueError, match="exactly"):
        phase.fit_ranker(rows[:-1], meta, ("T",))


def test_mbr_uses_edit_distance_and_ties_by_score():
    texts = ["we sat", "we sit", "they sit"]
    x = np.log([0.40, 0.35, 0.25])
    assert phase.select_mbr(texts, x) == 1
    assert phase.select_mbr(texts, x, top_k=1) == 0
    assert phase.select_mbr(texts, x, top_k=2) == 0
    assert phase.select_mbr(texts, [2.0, 2.0, -200.0]) in (0, 1)
    assert phase.select_mbr(texts[:2], [0.0, 0.0]) == 0
    with pytest.raises(ValueError):
        phase.select_mbr(texts, x, temperature=0.0)


def test_paired_bootstrap_clusters_whole_days_and_mcnemar_is_sentence_based():
    got = phase.paired([0, 1, 1, 2], [2, 0, 2, 1], [0, 0, 1, 1], [1, 3, 1, 3])
    assert got["day_bootstrap_pp95"] == [-25.0, 0.0]
    assert got["newly_exact"] == got["newly_wrong"] == 1
    assert got["fixed_edits"] == 3 and got["added_edits"] == 2
    assert got["mcnemar_p"] == 1.0
    assert phase.paired([0] * 6, [1] * 6, list(range(6)), [1] * 6)["mcnemar_p"] == 0.03125


def test_stratum_comparisons_keep_only_days_in_the_subset():
    rows = [{"day": day, "surprisal": 10 if i < 2 else 5, "bins": 600} for i, day in enumerate([0, 0, 4, 41])]
    standards = {"C32_MBR": np.array([1, 1, 0, 0]), "C16_MAP": np.array([1, 0, 0, 1])}
    options = [["apple", "pear"]] * 4
    arm = phase.report_arm(
        ["apple"] * 4,
        ["apple", "apple", "pear", "pear"],
        options,
        {},
        phase.trial_strata(rows, [3]),
        [0, 0, 4, 41],
        standards,
        options,
    )
    assert arm["paired"]["C32_MBR"]["delta_edits"] == 0
    high = arm["strata"]["high_surprisal"]["paired"]
    assert high["C32_MBR"]["recording_days"] == 1
    assert high["C32_MBR"]["day_bootstrap_pp95"] == [-100.0, -100.0]
    assert high["C16_MAP"]["delta_edits"] == -1
    assert "paired" not in arm["strata"]["long"]


def test_sparse_sidecar_join_uses_text_not_ledger_positions(tmp_path):
    wave = {"ledger": {"trials": [{"text": ["restricted reference", "candidate", "other"], "day": 2}]}}
    ledger = tmp_path / "scores.json"
    payload = {
        "val_only": True,
        "trials": [{"id": 0, "day": 2, "lm_text": [2, 1], "scores": {"w8": [30.0, 40.0], "opt": [-3.0, -4.0]}}],
    }
    phase.write_json(ledger, payload)
    tables = phase.load_sidecar(ledger, wave, kind="lm")
    assert list(tables) == ["opt"]
    row = {"split": "val", "trial": 0, "texts": ["candidate", "other", "unavailable"]}
    phase.attach_sidecars([row], list(tables.values()), "extra_lm")
    assert row["extra_lm"] == {"candidate": -4.0, "other": -3.0}
    assert phase.read_repairs([ledger]) == {}
    phase.write_json(
        ledger,
        {
            "val_only": True,
            "trials": [
                {"id": 0, "text_indices": [2, 1], "norm_sub": [-1.0, 2.0], "proposals": [{"text": "New WORD!"}]}
            ],
        },
    )
    assert phase.read_repairs([ledger]) == {0: ["new word"]}
    assert phase.load_sidecar(ledger, wave, kind="phone")["norm_sub"]["val", 0, "candidate"] == 2.0
    phase.write_json(ledger, payload | {"val_only": False})
    with pytest.raises(ValueError):
        phase.load_sidecar(ledger, wave, kind="lm")
    with pytest.raises(ValueError):
        phase.read_repairs([ledger])
    phase.write_json(ledger, {"val_only": True, "trials": [{"id": 713, "proposals": ["outside"]}]})
    with pytest.raises(ValueError, match="outside"):
        phase.read_repairs([ledger])


def test_fixed_sidecar_controls_only_use_complete_pools():
    rows, _ = synthetic_calibration()
    for row in rows:
        a, b = row["texts"][:2]
        row.update(extra_lm={a: -5.0, b: -3.0}, extra_phone={a: 1.0})
    plans = {"A": (phase.BASE, "A"), "union": (phase.BASE, "T")}
    coverage = phase.config_for_sidecars(rows, plans, "T")
    assert phase.complete_external(rows) == ("extra_lm",)
    assert coverage["A.extra_lm"] == {"scored": 40, "required": 40}
    assert coverage["A.extra_phone"] == {"scored": 20, "required": 40}
    assert "sidecar.lm.A" in plans and "sidecar.phone.A" not in plans
    for row in rows:
        row["extra_phone"][row["texts"][1]] = 2.0
    phase.config_for_sidecars(rows, plans, "T")
    assert plans["sidecar.lm+phone.baseline"] == (phase.BASE, "A")
    assert plans["sidecar.lm+phone.A"] == (phase.BASE, "T")


def test_all_candidate_sidecars_fit_only_on_training_lists():
    rows, meta = synthetic_calibration()
    for row in rows:
        a, b = row["texts"][:2]
        row.update(extra_lm={a: -8.0, b: -3.0}, extra_phone={a: -9.0, b: 2.0})
        row["lp"]["X0"], row["lp"]["bgX0"] = row["lp"]["T"], row["lp"]["bgT"]
        row["beam"]["X032"] = [1]
    validation = rows[0] | {"split": "val", "extra_phone": {}}
    assert phase.complete_external([*rows, validation]) == ("extra_lm",)
    validation["extra_phone"] = rows[0]["extra_phone"]
    meta["complete_external"] = phase.complete_external([*rows, validation])
    models, _ = phase.fit_catalog(rows, meta)
    model = models["integrated"]
    assert model["names"][-4:] == ["X0", "bgX0", "extra_lm", "extra_phone"]
    assert len(model["names"]) + 2 <= 12
    assert model["train_oof_mbr_edits"] == 0
    plans = {"A": (phase.BASE, "A"), "union": (phase.BASE, "integrated")}
    phase.config_for_sidecars([validation], plans, "integrated")
    assert all(v[1] == "A" for k, v in plans.items() if k.startswith("sidecar."))
    data = phase.rank_data([validation], phase.BASE, ("extra_lm", "extra_phone"), meta, 5)
    np.testing.assert_allclose(data.other_x, [[-4, -9], [3, 2], [3, 2]])


def test_cross_family_uses_proposed_text_only_and_checks_all_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(phase, "NUM_VAL", 1)
    phase.write_json(tmp_path / "cohort.json", {"val_only": True, "calibration": [2], "inherited": {"key": "x"}})
    phase.write_json(tmp_path / "model-0.json", {"signature": "x"})
    proposed = [
        {"split": "val", "trial": 0, "texts": ["a cat", "the cat"], "signature": "x", "ref": "blocked"},
        {"split": "train", "trial": 2, "texts": ["a cat", "a dog", ""], "signature": "x"},
    ]
    (tmp_path / "shard-0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in proposed))
    texts, words = phase.cross_inputs(tmp_path)
    assert texts == ["a cat", "a dog", "the cat"] and words == ["a", "cat", "dog", "the"]
    models = {}
    for i, (name, identifier) in enumerate(phase.CROSS_FAMILY.items()):
        cache = tmp_path / f"{name}.json"
        phase.write_json(
            cache,
            {
                "model_key": name,
                "model_id": identifier,
                "batch_parity_diff": 0.01,
                "text_scores": dict.fromkeys(texts, -2.0 * i - 1.0),
                "word_scores": dict.fromkeys(words, -i - 1.0),
            },
        )
        models[name] = {"sha256": phase.file_sha256(cache), "filename": cache.name}
    digest = phase.fingerprint({"val_only": True, "texts": texts, "words": words})
    phase.write_json(tmp_path / "manifest.json", {"val_only": True, "candidate_sha256": digest, "models": models})
    phase.attach_cross_lm(proposed, tmp_path)
    assert proposed[0]["cross"]["a cat"] == (-2.0, -3.0)
    assert "" not in proposed[1]["cross"]
    cache.write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        phase.attach_cross_lm(proposed, tmp_path)


def test_cross_family_threshold_and_temperature_are_train_fitted():
    rows, meta = synthetic_calibration()
    for row in rows:
        a, b = row["texts"][:2]
        row["cross"] = {a: (-18.0, -9.0), b: (-2.0, -4.0)}
    result = phase.fit_ranker(rows, meta, ("xgate",))
    assert 0.0 < result["weights"][0] <= 0.60000001
    assert result["gate_threshold"] == np.quantile(np.arange(1, 21), 0.875)
    with pytest.raises(ValueError, match="18"):
        phase.fit_ranker(rows, meta, ["xgate"] + [f"f{i}" for i in range(15)])


def test_noise_pilot_matches_unlabelled_gap_distribution_and_is_deterministic():
    profile = phase.match_gap_profile(
        {0.65: [5.0, 7.0, 8.0], 1.15: [1.0, 3.0, 4.0], 1.4: [0.0, 0.01, 0.1]}, [1.1, 3.2, 4.1]
    )
    assert profile["noise_sd"] == 1.15 and profile["target_close_fraction"] == pytest.approx(1 / 3)
    raw = torch.randn(256, 512)
    a = phase.noisy_train(raw, 101, noise_sd=profile["noise_sd"])
    b = phase.noisy_train(raw, 101, noise_sd=profile["noise_sd"])
    assert torch.equal(a, b) and a.shape == raw.shape
    assert not torch.equal(a, phase.noisy_train(raw, 102, noise_sd=profile["noise_sd"]))


def test_train_catalog_uses_only_train_labels_and_keeps_fixed_rules():
    rows, meta = synthetic_calibration()
    models, chosen = phase.fit_catalog(rows, meta)
    assert chosen in models
    assert all(len(m["weights"]) + ("gate" in m["names"]) + 2 <= 12 for m in models.values())
    plans = phase.experiment_plan(rows, models, chosen)
    assert plans["B.T"][1] == plans["D.T"][1] == "T"
    assert plans["A"][1] == plans["C.T"][1] == "A"
    assert plans["B.T"][0] == plans["A"][0] and plans["C.T"][0] == plans["D.T"][0]
    ev = phase.PoolEvaluator(rows, meta)
    pool, predictions = ev.predict(phase.BASE, models["A"])
    assert all(p == q[0] for p, q in zip(predictions["MAP"], pool, strict=True))
    _, learned = ev.predict(phase.BASE, models["T"])
    assert learned["MBR"] == [meta["cal_labels"][str(i)] for i in range(len(rows))]


def test_complete_experiments_and_metrics_on_synthetic_candidates(tmp_path):
    rows, meta = synthetic_calibration()
    model = phase.fit_ranker(rows, meta, ("T", "bgT"))
    models = {
        name: model
        for name in (
            "T",
            "R",
            "M",
            "TR",
            "TM",
            "RM",
            "TRM",
            "L12",
            "L6",
            "aux",
            "ctc",
            "gate",
            "span",
            "TRMctc",
            "TRMspan",
            "TRMgate",
            "calibrated",
        )
    }
    models["A"] = {"names": [], "weights": [], "gate_threshold": 0.0, "tau": 1.0, "top_k": None}
    meta.update(train_counts={"jade": 3}, seen_ids=[0], fit_n=20, cal_n=20)
    generator = phase.select_pool(rows, meta, models, "T")
    assert generator["selected"] == "C32+F8" and generator["totals"]["C32+F8"]["MBR"] == 0
    rows = rows[:3]
    for row in rows:
        row.update(native=row["lp"], split="val", compressed=[], timing={"C32": 0.25}, span=None)
        for arm in ("C64", "C128", "F32", "T32", "M32", "R32", "E", "ET", "ER", "EM", "ETM", "nativeC32", "nativeF8"):
            row["beam"][arm] = [1, 2]
    plans = phase.experiment_plan(rows, models, "T")
    plans["selected"] = (generator["sources"], generator["rule"])
    base_pool, base = phase.PoolEvaluator(rows, meta).predict(phase.BASE, models["A"])
    ctrl = {
        "C16_MAP": (base["MAP"], base_pool),
        "C32_MAP": (base["MAP"], base_pool),
        "C32_MBR": (base["MBR"], base_pool),
    }
    refs = [row["texts"][1] for row in rows]
    assert phase.config_for_sidecars(rows, plans, "T") == {}
    done = phase.results_for_arms(meta, rows, refs, ctrl, models, "T", plans)
    primary = done["arms"]["primary.MBR"]
    assert primary["strata"]["all"]["edits"] == 0 and primary["promotion"]
    assert primary["strata"]["unseen_sentences"]["trials"] == 2
    assert "change_from_removal" in done["arms"]["without.F32.MBR"]
    assert done["arms"]["E.TRM.MAP"]["strata"]["all"]["regret"] == 0
    assert done["arms"]["E.TRM.MBR"]["proposals_vs_A"] == {
        "added_pairs": 0,
        "omitted_pairs": 3,
        "trials_with_new_text": 0,
    }
    for i, winner in enumerate(primary["selected"]):
        assert done["selected_texts"][i][winner] == refs[i]
    summary = done | {
        "primary": "T",
        "observed_lowest_mbr": "primary.MBR",
        "calibration": meta,
        "generator_choice": generator,
        "diagnostics": phase.observable_diagnostics(rows, rows),
    }
    report = phase.format_summary(summary)
    assert "E.TRM.MBR" in report and "MAP with the same scores" in report
    assert "days 0–33" in report and "outside the original pool" in report
    phase.write_json(tmp_path / "ledger.json", summary)
    assert json.loads((tmp_path / "ledger.json").read_text())["arms"] == done["arms"]


def test_multiple_extra_teachers_all_included_and_dead_M_droppable():
    rows, meta = synthetic_calibration()
    # Make T, R, M, X0 uninformative/misleading while X1 and X2 carry the true acoustic signal.
    for row in rows:
        row["lp"]["T"] = [-2.0, -2.0, -2.0, -2.0]
        row["lp"]["bgT"] = [-3.0] * 4
        row["lp"]["R"] = [-2.0] * 4
        row["lp"]["M"] = [-2.0] * 4
        row["lp"]["X0"] = [-2.0] * 4
        row["lp"]["bgX0"] = [-3.0] * 4
        row["lp"]["X1"] = [-18.0, -0.05, -0.1, -0.1]
        row["lp"]["bgX1"] = [-5.0, -2.0, -2.0, -2.0]
        # X2 deliberately omits bgX2 to verify optional bgX* handling.
        row["lp"]["X2"] = [-14.0, -0.1, -0.15, -0.15]
        a, b = row["texts"][:2]
        row["cross"] = {a: (-4.5, -4.5), b: (-5.5, -5.5)}
        for arm in ("F32", "T32", "R32", "M32", "E", "X032", "X132", "X232"):
            row["beam"][arm] = [1]
    models, primary = phase.fit_catalog(rows, meta)
    assert {"X0", "X1", "X2", "extra", "extra_nom", "extra_gate", "extra_family", "extra_scaled", "integrated", "integrated_scaled"}.issubset(models)
    for key in ("extra", "extra_nom", "extra_gate", "extra_family", "extra_scaled", "integrated", "integrated_scaled"):
        names = models[key]["names"]
        assert {"X0", "bgX0", "X1", "bgX1", "X2"}.issubset(names), f"{key} dropped extra teacher: {names}"
        assert "bgX2" not in names
        dof = len(names) + bool(set(names) & {"gate", "xgate"}) + 2
        assert dof <= phase.MAX_RANKER_DOF
    # Dead M/bgM are cleanly dropped in extra_nom, extra_family, extra_scaled, integrated, integrated_scaled.
    for key in ("extra_nom", "extra_family", "extra_scaled", "integrated", "integrated_scaled"):
        assert "M" not in models[key]["names"] and "bgM" not in models[key]["names"]
    # X1/X2 drive OOF MBR to 0 even though X0 and T/R/M are flat.
    assert models["extra"]["train_oof_mbr_edits"] == 0
    assert models["extra_scaled"]["train_oof_mbr_edits"] == 0
    assert models["integrated_scaled"]["train_oof_mbr_edits"] == 0
    w_extra = dict(zip(models["extra"]["names"], models["extra"]["weights"], strict=True))
    assert w_extra["X1"] > 0.0 and w_extra["X2"] > 0.0
    # select_pool exposes the clean offline-teacher union C32+F8+T32+X032+X132+X232.
    gen = phase.select_pool(rows, meta, models, primary)
    assert "C32+F8+T32+X032+X132+X232" in gen["totals"]
    # experiment_plan registers all X0..X2 and scaled/nom arms.
    plans = phase.experiment_plan(rows, models, primary)
    for expected in ("B.X1", "D.X2", "B.extra_nom", "B.extra_scaled", "union.extra_scaled", "union.integrated_scaled"):
        assert expected in plans


def test_unfrozen_lm_and_word_scaling_beats_060_ceiling():
    rows, meta = synthetic_calibration()
    # Multi-teacher acoustic scale favors wrong 2-word `a` over right 3-word `b` by ~10 nats,
    # while cross-family LM strongly prefers `b` (+12 nats vs `a`) and Qwen prefers `b` (+8 nats).
    for row in rows:
        a, b = row["texts"][:2]
        row["lp"]["C"] = [-0.5, -8.5, -9.0, -9.0]
        row["lp"]["F"] = [-0.5, -8.5, -9.0, -9.0]
        row["lp"]["T"] = [-0.5, -4.5, -5.0, -5.0]
        row["lp"]["R"] = [-0.5, -4.5, -5.0, -5.0]
        row["lp"]["M"] = [-0.5, -4.5, -5.0, -5.0]
        row["lm"] = {a: -12.0, b: -4.0}
        row["cross"] = {a: (-18.0, -18.0), b: (-2.0, -2.0)}
    frozen_fam = phase.fit_ranker(rows, meta, ("T", "bgT", "R", "bgR", "M", "bgM", "L12", "L6", "family"))
    scaled_fam = phase.fit_ranker(
        rows, meta, ("T", "bgT", "R", "bgR", "M", "bgM", "L12", "L6", "family", "qwen", "words")
    )
    w_frozen = dict(zip(frozen_fam["names"], frozen_fam["weights"], strict=True))
    w_scaled = dict(zip(scaled_fam["names"], scaled_fam["weights"], strict=True))
    # Frozen TRMfamily hits the 0.60 ceiling on family; scaled unfreezes total LM (>0.60) and words.
    assert w_frozen["family"] <= 0.6000001
    assert scaled_fam.get("unfreeze_lm") is True
    assert 0.60 + w_scaled["qwen"] > 0.60
    assert w_scaled["family"] > 0.60 or w_scaled["qwen"] > 0.40 or w_scaled["words"] > 0.0
    assert scaled_fam["train_oof_mbr_edits"] <= frozen_fam["train_oof_mbr_edits"]
    assert scaled_fam["train_oof_mbr_edits"] == 0
    # Legacy calibrated (no cross/extra/ctc) keeps legacy qwen <= 0.40 bound.
    legacy_cal = phase.fit_ranker(rows, meta, ("T", "bgT", "R", "M", "L12", "L6", "gate", "words", "qwen"))
    assert "unfreeze_lm" not in legacy_cal
    w_cal = dict(zip(legacy_cal["names"], legacy_cal["weights"], strict=True))
    assert -0.4000001 <= w_cal["qwen"] <= 0.4000001


def test_multi_ctc_sidecars_distinct_columns_and_strict_coverage(tmp_path):
    rows, meta = synthetic_calibration()
    # Make acoustic teachers flat so only ctc_bpe129 separates b from a.
    for row in rows:
        row["lp"]["T"] = [-2.0] * 4
        row["lp"]["R"] = [-2.0] * 4
        row["lp"]["M"] = [-2.0] * 4
        row["lp"]["X0"] = [-2.0] * 4
        row["lp"]["bgX0"] = [-3.0] * 4
        row["lp"]["X1"] = [-2.0] * 4
        row["lp"]["bgX1"] = [-3.0] * 4
        a, b = row["texts"][:2]
        row["cross"] = {a: (-4.0, -4.0), b: (-4.0, -4.0)}
    val_row = rows[0] | {"split": "val", "trial": 0}
    all_rows = [*rows, val_row]
    # Write 4 distinct CTC sidecars using both flat rows and per-trial norm_sub/scores formats.
    specs = [
        ("phoneme41", False),
        ("char28", False),
        ("bpe129", True),
        ("causal_ctc", False),
    ]
    ctc_columns = {}
    for idx, (stem, informative) in enumerate(specs):
        path = tmp_path / f"{stem}.json"
        if idx % 2 == 0:
            payload = {
                "val_only": True,
                "feature_name": stem,
                "rows": [
                    {
                        "split": r["split"],
                        "trial": r["trial"],
                        "text": t,
                        "score": (5.0 if (informative and t == r["texts"][1]) else 0.0),
                    }
                    for r in all_rows
                    for t in dict.fromkeys(r["texts"])
                    if t
                ],
            }
        else:
            payload = {
                "val_only": True,
                "ctc_type": stem,
                "trials": [
                    {
                        "split": r["split"],
                        "trial": r["trial"],
                        "texts": list(dict.fromkeys(r["texts"])),
                        "norm_sub": [
                            (5.0 if (informative and t == r["texts"][1]) else 0.0) for t in dict.fromkeys(r["texts"])
                        ],
                    }
                    for r in all_rows
                ],
            }
        phase.write_json(path, payload)
        loaded = phase.load_sidecar(path, {}, kind="ctc")
        for raw_name, table in loaded.items():
            ctc_columns[phase.ctc_feature_name(raw_name)] = table
    cov = phase.attach_extra_ctc(all_rows, ctc_columns, strict=True)
    assert set(cov) == {"ctc_phoneme41", "ctc_char28", "ctc_bpe129", "ctc_causal_ctc"}
    assert phase.extra_ctc_names(all_rows) == ("ctc_bpe129", "ctc_causal_ctc", "ctc_char28", "ctc_phoneme41")
    models, _ = phase.fit_catalog(rows, meta)
    assert {"extra_ctc", "integrated", "integrated_scaled"}.issubset(models)
    for key in ("extra_ctc", "integrated", "integrated_scaled"):
        names = models[key]["names"]
        assert {"ctc_bpe129", "ctc_causal_ctc", "ctc_char28", "ctc_phoneme41"}.issubset(names)
        assert len(names) + bool(set(names) & {"gate", "xgate"}) + 2 <= phase.MAX_RANKER_DOF
    w_int = dict(zip(models["integrated_scaled"]["names"], models["integrated_scaled"]["weights"], strict=True))
    assert w_int["ctc_bpe129"] > 0.0
    assert models["integrated_scaled"]["train_oof_mbr_edits"] == 0
    # Strict 100% coverage failure reports exact train and val missing counts.
    bad_table = dict(ctc_columns["ctc_bpe129"])
    del bad_table[("train", 0, rows[0]["texts"][0])]
    del bad_table[("val", 0, val_row["texts"][0])]
    del bad_table[("val", 0, val_row["texts"][1])]
    with pytest.raises(ValueError, match=r"missing 3/.*train=1/.*val=2/"):
        phase.attach_extra_ctc(all_rows, {"ctc_bpe129": bad_table}, strict=True)
    # Global text_scores in a CTC sidecar must be rejected.
    bad_ctc = tmp_path / "global_ctc.json"
    phase.write_json(bad_ctc, {"val_only": True, "text_scores": {"hello": 1.0}})
    with pytest.raises(ValueError, match="per-trial"):
        phase.load_sidecar(bad_ctc, {}, kind="ctc")


def test_cross_family_models_flag_and_custom_attachment(tmp_path):
    assert phase.resolve_cross_family(None) == phase.CROSS_FAMILY
    gate_a = phase.resolve_cross_family("olmo2_7b,opt_6_7b,mistral_small_24b,gemma3_12b")
    assert gate_a == {
        "olmo2_7b": "allenai/OLMo-2-1124-7B",
        "opt_6_7b": "facebook/opt-6.7b",
        "mistral_small_24b": "mistralai/Mistral-Small-24B-Base-2501",
        "gemma3_12b": "google/gemma-3-12b-pt",
    }
    compact = phase.resolve_cross_family("olmo2_1b,opt_1_3b,qwen35_2b_spoken=/local/qwen35_2b_spoken")
    assert compact == {
        "olmo2_1b": "allenai/OLMo-2-0425-1B",
        "opt_1_3b": "facebook/opt-1.3b",
        "qwen35_2b_spoken": "/local/qwen35_2b_spoken",
    }
    parsed = phase.parser().parse_args(
        [
            "--val-only",
            "--stage",
            "combine",
            "--cross-family",
            "--cross-family-models",
            "olmo2_7b,opt_6_7b,mistral_small_24b,gemma3_12b",
            "--extra-ctc-json",
            "a.json",
            "--extra-ctc-json",
            "b.json",
        ]
    )
    assert parsed.cross_family_models == "olmo2_7b,opt_6_7b,mistral_small_24b,gemma3_12b"
    assert [p.name for p in parsed.extra_ctc_json] == ["a.json", "b.json"]
    with pytest.raises(ValueError, match="Unknown cross-family"):
        phase.resolve_cross_family("unknown_lm_key")
    # Attach 4-model cross-family cache and verify exact average + missing-text error.
    rows = [{"split": "val", "trial": 0, "texts": ["a cat", "the cat"]}]
    texts = ["a cat", "the cat"]
    words = ["a", "cat", "the"]
    manifest_models = {}
    for idx, (name, model_id) in enumerate(gate_a.items()):
        p = tmp_path / f"{name}.json"
        phase.write_json(
            p,
            {
                "model_key": name,
                "model_id": model_id,
                "batch_parity_diff": 0.01,
                "text_scores": {t: -float(idx + 1) for t in texts},
                "word_scores": {w: -0.5 * float(idx + 1) for w in words},
            },
        )
        manifest_models[name] = {"filename": p.name, "sha256": phase.file_sha256(p), "model_id": model_id}
    digest = phase.fingerprint({"val_only": True, "texts": texts, "words": words})
    phase.write_json(tmp_path / "manifest.json", {"val_only": True, "candidate_sha256": digest, "models": manifest_models})
    phase.attach_cross_lm(rows, tmp_path, models=gate_a)
    assert rows[0]["cross"]["a cat"] == pytest.approx((-2.5, -2.5))
    # Requesting default 2-model tuple against a 4-model manifest must fail loudly.
    with pytest.raises(ValueError, match="different candidates or models"):
        phase.attach_cross_lm(rows, tmp_path)


def test_days39_44_adapt_pools_zero_cross_day_leakage_and_strict_checks(tmp_path):
    rows, meta = synthetic_calibration()
    # Build a 4-trial validation cohort: trials 0,1 on days 5,34 (days 0-38); trials 2,3 on days 39,44.
    val_rows = []
    for i, day in enumerate((5, 34, 39, 44)):
        r = rows[i] | {"split": "val", "trial": i, "day": day, "native": rows[i]["lp"], "compressed": [], "timing": {"C32": 0.1}, "span": None}
        a, b = r["texts"][:2]
        r["cross"] = {a: (-4.0, -4.0), b: (-5.0, -5.0)}
        for arm in ("C64", "C128", "F32", "T32", "M32", "R32", "E", "ET", "ER", "EM", "ETM", "nativeC32", "nativeF8"):
            r["beam"][arm] = [0, 1]
        val_rows.append(r)
    refs = [r["texts"][1] for r in val_rows]
    # Build separate mm_causal_a0.75 (fixes trial 2) and mm_offline_a0.75 (fixes trials 2 & 3).
    lm_qwen = {}
    lm_cross = {}
    adapt_arms = {"mm_causal_a0.75": {}, "mm_offline_a0.75": {}}
    for arm_name in adapt_arms:
        for i in (2, 3):
            a, b = val_rows[i]["texts"][:2]
            fix = (arm_name == "mm_offline_a0.75") or (i == 2)
            adapt_arms[arm_name][str(i)] = {
                "tokens": [[4, 1], [5, 2]],
                "texts": [a, b],
                "beam_C32": [0, 1],
                "beam_F8": [0, 1],
                "forced_C": [-8.0, -0.5] if fix else [-0.5, -8.0],
                "forced_F": [-8.0, -0.5] if fix else [-0.5, -8.0],
                "forced_bg": [-2.0, -2.0],
            }
            lm_qwen[a], lm_qwen[b] = -4.0, -6.0
            lm_cross[a], lm_cross[b] = -4.0, -5.0
    adapt_path = tmp_path / "adapt.json"
    payload = {
        "val_only": True,
        "target_days": [39, 40, 41, 42, 43, 44],
        "days": {"2": 39, "3": 44},
        "references": {"2": "MUST_NOT_BE_READ", "3": "MUST_NOT_BE_READ"},
        "arms": adapt_arms,
        "lm_scores": {"qwen35_2b": lm_qwen, "crossfamily_mean": lm_cross},
    }
    phase.write_json(adapt_path, payload)
    loaded = phase.load_days39_44_adapt(adapt_path, val_rows, cross_models=phase.CROSS_FAMILY)
    assert loaded["target_trials"] == [2, 3]
    assert list(loaded["arms"]) == ["mm_causal_a0.75", "mm_offline_a0.75"]
    # Wire into results_for_arms and verify separate causal/offline rows and zero days 0-38 drift.
    meta.update(train_counts={}, seen_ids=[], fit_n=20, cal_n=20, days39_44_adapt=loaded)
    models = {
        "A": {"names": [], "weights": [], "gate_threshold": 0.0, "tau": 1.0, "top_k": None},
        "family": {
            "names": ["family"],
            "weights": [0.2],
            "gate_threshold": 0.0,
            "tau": 1.0,
            "top_k": None,
            "train_oof_map_edits": 0,
            "train_oof_mbr_edits": 0,
        },
    }
    plans = {"A": (phase.BASE, "A"), "B.family": (phase.BASE, "family")}
    base_pool, base = phase.PoolEvaluator(val_rows, meta).predict(phase.BASE, models["A"])
    ctrl = {"C16_MAP": (base["MAP"], base_pool), "C32_MAP": (base["MAP"], base_pool), "C32_MBR": (base["MBR"], base_pool)}
    adapt_plans = phase.adapt_arm_plans(meta, models)
    assert set(adapt_plans) == {
        "adapt.mm_causal_a0.75.A",
        "adapt.mm_causal_a0.75.family",
        "adapt.mm_offline_a0.75.A",
        "adapt.mm_offline_a0.75.family",
    }
    done = phase.results_for_arms(meta, val_rows, refs, ctrl, models, "A", plans)
    # Zero cross-day leakage: days 0-38 edits and selections are strictly identical to A.MBR.
    assert done["arms"]["adapt.mm_causal_a0.75.A.MBR"]["edits_by_trial"][:2] == done["arms"]["A.MBR"]["edits_by_trial"][:2]
    assert done["arms"]["adapt.mm_offline_a0.75.A.MBR"]["edits_by_trial"][:2] == done["arms"]["A.MBR"]["edits_by_trial"][:2]
    # Causal fixes trial 2 (days 39-44 edits drop vs A); offline fixes trials 2 & 3 (0 edits on days 39-44).
    assert done["arms"]["adapt.mm_causal_a0.75.A.MBR"]["strata"]["days_39_44"]["edits"] < done["arms"]["A.MBR"]["strata"]["days_39_44"]["edits"]
    assert done["arms"]["adapt.mm_offline_a0.75.A.MBR"]["strata"]["days_39_44"]["edits"] == 0
    # Verify format_summary renders both custom cross-family weights and the Days 39-44 adaptation table.
    mock_ledger = done | {
        "primary": "A",
        "observed_lowest_mbr": "adapt.mm_offline_a0.75.A.MBR",
        "calibration": meta,
        "generator_choice": {"selected": "C32+F8", "rule": "family_scaled", "words": 10, "totals": {"C32+F8": {"MBR": 0}, "Wave4": {"MBR": 1}}},
        "models": models | {"family_scaled": {"names": ["family", "qwen", "words"], "weights": [0.9, 0.8, 0.2], "tau": 1.0, "top_k": None, "train_oof_map_edits": 0, "train_oof_mbr_edits": 0}},
        "sidecars": {
            "cross_family": {
                "models": {
                    "olmo2_7b": {"model_id": "allenai/OLMo-2-1124-7B"},
                    "opt_6_7b": {"model_id": "facebook/opt-6.7b"},
                    "mistral_small_24b": {"model_id": "mistralai/Mistral-Small-24B-Base-2501"},
                    "gemma3_12b": {"model_id": "google/gemma-3-12b-pt"},
                }
            }
        },
        "adapt_arms": adapt_plans,
        "diagnostics": phase.observable_diagnostics(val_rows, val_rows),
    }
    mock_ledger["arms"]["selected.MBR"] = done["arms"]["A.MBR"]
    mock_ledger["arms"]["selected.MAP"] = done["arms"]["A.MAP"]
    mock_ledger["arms"]["primary.MBR"] = done["arms"]["A.MBR"]
    mock_ledger["arms"]["E.TRM.MBR"] = done["arms"]["A.MBR"]
    mock_ledger["arms"]["union.MBR"] = done["arms"]["A.MBR"]
    md = phase.format_summary(mock_ledger)
    assert "### Days 39–44 adaptation (zero cross-day leakage)" in md
    assert "`adapt.mm_causal_a0.75.A.MBR`" in md and "`adapt.mm_offline_a0.75.A.MBR`" in md
    assert "total LM weight 1.4000" in md and "olmo2_7b" in md and "gemma3_12b" in md
    # Negative checks: leakage onto day < 39 and missing LM scores both fail loudly.
    bad_day = tmp_path / "bad_day.json"
    phase.write_json(bad_day, payload | {"days": {"1": 34, "2": 39, "3": 44}})
    with pytest.raises(ValueError, match="Cross-day leakage"):
        phase.load_days39_44_adapt(bad_day, val_rows)
    bad_lm = tmp_path / "bad_lm.json"
    trimmed = dict(lm_qwen)
    trimmed.pop(val_rows[2]["texts"][0])
    phase.write_json(bad_lm, payload | {"lm_scores": {"qwen35_2b": trimmed}})
    with pytest.raises(ValueError, match=r"Incomplete LM coverage.*missing 1/"):
        phase.load_days39_44_adapt(bad_lm, val_rows)


def test_real_days39_44_adapt_file_loads_cleanly_if_present():
    adapt_path = phase.PAPER / "wer2_multilm_adapt/days39_44_adapted_candidates.json"
    if not (phase.WAVE.exists() and adapt_path.exists()):
        pytest.skip("Missing Wave 4 or real days39-44 adapt file")
    d = phase.wave4()
    val_rows = [phase.archived_case(d, i) for i in range(phase.NUM_VAL)]
    loaded = phase.load_days39_44_adapt(adapt_path, val_rows, cross_models=phase.CROSS_FAMILY)
    assert loaded["target_days"] == [39, 40, 41, 42, 43, 44]
    assert len(loaded["target_trials"]) == 84
    assert set(loaded["arms"]) == {"mm_causal_a0.75", "mm_offline_a0.75"}
    assert loaded["cross_lm_source"] == ["llama31_8b", "opt_6_7b"]


def test_committed_phase0_ledger_exact_verify_parity():
    ledger_path = phase.OUT / "phase0_ledger.json"
    if not (phase.WAVE.exists() and ledger_path.exists() and (phase.OUT / "_phase0_work/frozen.json").exists()):
        pytest.skip("Missing committed Phase 0 ledger or work directory")
    args = phase.parser().parse_args(["--val-only", "--stage", "verify"])
    args.work = args.out / "_phase0_work"
    phase.verify_results(args)
    ledger = json.loads(ledger_path.read_text())
    assert ledger["generator_choice"]["selected"] == "C32+F8+T32"
    assert ledger["generator_choice"]["rule"] == "TRMfamily"
    assert ledger["arms"]["selected.MBR"]["strata"]["all"]["edits"] == 122
    assert ledger["arms"]["selected.MAP"]["strata"]["all"]["edits"] == 120
    assert phase.format_summary(ledger) == (phase.OUT / "summary.md").read_text()
