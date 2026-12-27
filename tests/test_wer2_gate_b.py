"""Official T15 validation metadata and synthetic P0 / Gate B regressions."""
import json
import math
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import eval_days39_44_unsup_adapt as adapt
import eval_phoneme_span_ger as ger
import eval_wer2_phase0 as phase
import train_causal_fettuccine as causal
from bit_experiments import fettuccine_data as fd
from bit_experiments.fettuccine_whisper import InputRecalibration
from test_fettuccine_whisper import save_tiny_backbone
from test_whisper_ensemble import synthetic_calibration


@pytest.mark.parametrize("single", [True, False])
@torch.no_grad()
def test_kd_teacher_exact_short_and_long(tmp_path, single):
    torch.manual_seed(7)
    source, student = tmp_path / "backbone", tmp_path / "student/backbone"
    save_tiny_backbone(source)
    save_tiny_backbone(student)  # Same tokenizer, different frozen weights.
    model = fd.WhisperForConditionalGeneration.from_pretrained(source, local_files_only=True)
    model.config.max_source_positions = 1500
    model = fd.WhisperForConditionalGeneration(model.config)
    model.save_pretrained(source)
    arch = dict(adapter_widths=[16, 12, 8, 4], lora_rank=4,
                extend_encoder_positions=2560, single_gelu=single, ema_decay=0.99)
    split = dict(past=[0], future=[], train_index_sha256="train", val_index_sha256="val")
    expected = fd.teacher_from_metadata(model, dict(architecture=arch))
    path = tmp_path / "BEST.pt"
    fd.save_checkpoint(path, dict(model=fd.learned_state(expected), manifest=split, architecture=arch))
    ref, digest = fd.load_teacher(path, student, split, "cpu")
    kd, kd_digest = causal.load_teacher(path, student, split, "cpu")
    assert kd_digest == digest and not kd.training and not any(p.requires_grad for p in kd.parameters())
    assert kd.single_gelu is single and kd.whisper.config.max_source_positions == 2560
    assert torch.equal(kd.whisper.model.decoder.embed_tokens.weight, model.model.decoder.embed_tokens.weight)
    tok = fd.load_tokenizer(source)
    assert tok.prefix_tokens == fd.load_tokenizer(student).prefix_tokens
    assert tok.eos_token_id == kd.whisper.config.eos_token_id
    for length in (250, 1600):
        trials = [torch.randn(length, 512)]
        a, b = ref.encode(trials), kd.encode(trials)
        assert a.last_hidden_state.shape[1] == 2560
        assert torch.equal(a.last_hidden_state, b.last_hidden_state)
        targets = [[0, 1, tok.eos_token_id]]
        assert torch.equal(causal.teacher_forced(ref, a, targets, tok.prefix_tokens)[0],
                           causal.teacher_forced(kd, b, targets, tok.prefix_tokens)[0])
    vocab = student / "tokenizer.json"
    data = json.loads(vocab.read_text())
    data["model"]["vocab"].update(a=1, b=0)
    vocab.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="tokenizer IDs"):
        causal.load_teacher(path, student, split, "cpu")
    source.rename(tmp_path / "unavailable")
    (tmp_path / "run.json").write_text(json.dumps({"hf_model": "medium.en"}))
    with pytest.raises(ValueError, match="provenance"):
        causal.load_teacher(path, student, split, "cpu", student_hf_model="small.en")


@pytest.mark.parametrize("major,legacy", [(7, False), (8, False), (7, True), (8, True)])
def test_native_cuda_only(monkeypatch, major, legacy):
    def supported(**kwargs):
        assert kwargs == {"including_emulation": False} or legacy
        if legacy and kwargs:
            raise TypeError
        return legacy or major >= 8

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", supported)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (major, 5))
    cast = Mock()
    monkeypatch.setattr(torch, "autocast", cast)
    assert isinstance(fd.autocast(torch.device("cpu")), nullcontext)
    context = fd.autocast(torch.device("cuda"))
    if major >= 8:
        cast.assert_called_once_with("cuda", dtype=torch.bfloat16)
        assert context is cast.return_value
    else:
        assert isinstance(context, nullcontext)
        cast.assert_not_called()


class ValMetadata(fd.CacheSplit):
    """Wave-4 index only. No transcripts or neural cache are needed."""
    def __init__(self, wave):
        rows = wave["ledger"]["trials"]
        self.days = np.array([r["day"] for r in rows])
        self.blocks = np.array([r["block"] for r in rows])
        self.offsets = np.cumsum([0] + [r["bins"] for r in rows])
        self.trials = np.arange(len(rows))
        self.dataset, self.in_channels = "brandman_2024_text", 512
        self.group = type("Group", (dict,), {"name": "/val"})()
        self.signals = {i: torch.randn(5, 2) for i in self.indices(range(39, 45))}

    def spikes(self, i):
        return self.signals[i]


def test_wave_identity_and_causal_fail_closed(tmp_path, monkeypatch):
    wave = phase.wave4()
    val = ValMetadata(wave)
    row = wave["ledger"]["trials"][0]
    for field in ("id", "day", "block", "bins", "physical_trial"):
        row[field] += 1
        with pytest.raises(ValueError):
            fd.verified_t15_val_trials(val, wave)
        row[field] -= 1
    val.group["trial_num"] = np.zeros(len(val.days), dtype=int)
    with pytest.raises(ValueError, match="duplicate"):
        fd.verified_t15_val_trials(val, wave)
    del val.group["trial_num"]
    row.pop("physical_trial")
    with pytest.raises(ValueError):
        fd.verified_t15_val_trials(val, wave)
    ids = list(val.signals)
    monkeypatch.setattr(ger, "_precompute_train_moments", lambda *a, **k: {})
    for bad in (ids, [ids[0], ids[0]]):
        with pytest.raises(ValueError):
            ger._prepare_val_trials(val, bad, None, adapt_mode="causal", wave4=tmp_path / "absent")
    assert len(ger._prepare_val_trials(val, ids, None, adapt_mode="offline", wave4=tmp_path / "absent")) == 84


def test_future_physical_trials_have_exact_zero_effect(monkeypatch):
    torch.manual_seed(19)
    wave = phase.wave4()
    val = ValMetadata(wave)
    physical = fd.verified_t15_val_trials(val, wave)
    ids = list(val.signals)
    days = range(39, 45)
    ordered = {d: adapt.chronological_order(val.indices([d]), val.blocks, physical) for d in days}
    pairs = [(i, j) for day in ordered.values() for n, i in enumerate(day)
             for j in day[n + 1:] if val.blocks[i] == val.blocks[j]]
    assert len(ids) == 84 and len(pairs) == 416 and sum(i > j for i, j in pairs) == 226
    refs = {d: (torch.zeros(2), torch.ones(2)) for d in days}
    monkeypatch.setattr(ger, "_precompute_train_moments", lambda *a, **k: refs)

    class Probe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(()))

        def configure(self, condition, **kwargs):
            self.pre_adapter = InputRecalibration(condition, in_channels=2)

    def observe(model, tokenizer, trials, *args, **kwargs):
        recal = model.pre_adapter
        return [(recal.delta_gain.clone(), recal.bias.clone(), recal(x[None])[0]) for x in trials]

    monkeypatch.setattr(adapt, "decode_and_score_trials", observe)

    def replay(d):
        order = ordered[d]
        outputs = adapt.run_moment_matching_arm(
            Probe(), None, [val.spikes(i) for i in order], d, val.blocks[order], *refs[d], None,
            alpha=0.75, mode="causal", group_by_block=True, c_beam=1, f_beam=1, max_tokens=2,
        )
        shuffled = sorted(order)
        ctc = ger._prepare_val_trials(val, shuffled, None, adapt_mode="causal", wave4=wave)
        return {i: (*out, ctc[shuffled.index(i)]) for i, out in zip(order, outputs, strict=True)}

    for d, order in ordered.items():
        before = replay(d)
        for pos, i in enumerate(order):
            raw = val.signals[i]
            val.signals[i] = raw + 100.0
            after = replay(d)
            val.signals[i] = raw
            assert not torch.equal(before[i][-1], after[i][-1])
            for j in order[:pos]:
                for a, b in zip(before[j], after[j], strict=True):
                    assert (a - b).abs().max().item() == 0.0


CTC_NAMES = ("ctc_phoneme_ens", "ctc_char28_ens", "ctc_bpe129_ens", "ctc_k7_phoneme")


def test_named_ctc_and_impossible_paths(tmp_path):
    rows, meta = synthetic_calibration()
    argv = ["--val-only", "--stage", "combine", "--gate-b", "--expanded-fit", "--word-support"]
    for j, name in enumerate(CTC_NAMES):
        path = tmp_path / name / "phase0_ctc_scores.json"
        trials = [dict(split="train", trial=i, texts=r["texts"][:2],
                       norm_sub=[-1e9 if i else -2.5e8, j if i else -1e9]) for i, r in enumerate(rows)]
        phase.write_json(path, dict(val_only=True, trials=trials))
        argv.extend(["--extra-ctc-json", f"{name}={path}"])
    args = phase.parser().parse_args(argv)
    assert args.gate_b and args.expanded_fit and args.word_support
    manifest = {}
    columns = phase.load_ctc_columns(args.extra_ctc_json, {}, manifest)
    assert tuple(columns) == CTC_NAMES and len(manifest) == 4
    for alias, path, key in phase.ctc_sources(args.extra_ctc_json):
        assert manifest[key]["sha256"] == phase.file_sha256(path)
        assert manifest[key]["columns"] == {alias: 40}
    with pytest.raises(ValueError, match="Duplicate"):
        phase.load_ctc_columns(args.extra_ctc_json * 2, {}, {})
    counts = phase.attach_extra_ctc(rows, columns)
    for j, name in enumerate(CTC_NAMES):
        assert counts[name]["impossible"] == len(rows) + 1
        assert set(rows[0]["extra_ctc"][name].values()) == {0.0}
        assert list(rows[1]["extra_ctc"][name].values()) == [j - 5.0, j]
    model = phase.fit_ranker(rows, meta, CTC_NAMES)
    assert max(model["fit"]["scale"]) <= 2.5


def test_word_support_alignment_gaps_duplicates_and_no_labels():
    texts = ["go home", "go right home", "go", "go right home", "go left now home"]
    row = dict(texts=texts, beam={"C32": [0], "T32": [1, 3], "X032": [2]},
               lp={key: [0.0] * 5 for key in ("C", "T", "X0")})
    scores = phase.aligned_word_support(row, row["lp"])
    # Three equal expert votes. T inserts "right", X deletes "home".
    assert scores["go home"] == pytest.approx(2 * math.log(2 / 3))
    assert scores["go"] == scores["go right home"] == pytest.approx(math.log(2 / 9))
    assert scores["go left now home"] == pytest.approx(math.log(1e-4) + math.log(2 / 3))
    row.update(label="go", reference="go", edits=[999] * 5)
    row["beam"]["T32"] = [1]
    assert scores == phase.aligned_word_support(row, row["lp"])


def test_gate_b_matched_pool_oof_and_legacy_parity(monkeypatch):
    rows, meta = synthetic_calibration()
    for row in rows:
        a, b = row["texts"][:2]
        # The correct candidate occurs only in X032. C and F favor the wrong one.
        row["beam"] = {"C32": [0], "F8": [0], "T32": [0], "X032": [1],
                       "R32": [0], "M32": [0], "F32": [0], "E": [0]}
        row["lp"].update(X0=[-1.0, 0.0, 0.0, 0.0], bgX0=[-1.0] * 4)
        row["cross"] = {a: (-4., -4.), b: (-6., -6.)}
        row["extra_ctc"] = {name: {a: -1.0, b: 1.0} for name in CTC_NAMES}
    legacy, _ = phase.fit_catalog(rows, meta)
    assert "integrated_unpinned" not in legacy
    models, primary = phase.fit_catalog(rows, meta, gate_b=True, word_support=True, expanded_fit=True)
    assert all(models[k] == m for k, m in legacy.items())
    plain, ws = models["integrated_unpinned"], models["integrated_unpinned_ws"]
    assert ws["names"] == plain["names"] + ["word_support"]
    assert set(plain["names"]) >= {"C", "F", "bg", "T", "bgT", "X0", "bgX0", "family", "qwen", "words", *CTC_NAMES}
    assert {"C", "F", "family"} <= set(models["family_unpinned"]["names"])
    assert ws["fit_sources"] == plain["fit_sources"] == ["C32", "F8", "T32", "X032"]
    assert len(ws["names"]) + 2 <= phase.MAX_RANKER_DOF
    assert plain["train_oof_mbr_edits"] == ws["train_oof_mbr_edits"] == 0
    assert primary != "integrated_unpinned_ws"
    assert legacy["integrated_scaled"]["train_oof_mbr_edits"] > 0
    weights = dict(zip(plain["names"], plain["weights"], strict=True))
    assert weights["C"] < 0 and weights["F"] < 0
    assert sum(plain["effective_cf"].values()) < 1
    evaluator = phase.PoolEvaluator(rows, meta)
    expected = evaluator.predict(plain["fit_sources"], ws)
    evaluator.predict(phase.BASE, ws)
    assert evaluator.predict(plain["fit_sources"], ws) == expected
    assert len(evaluator.support_cache) == len(rows)
    plan = phase.experiment_plan(rows, models, primary)
    assert plan["matched.integrated_unpinned"] == (tuple(plain["fit_sources"]), "integrated_unpinned")
    original = phase.fit_weights
    held = []

    def observe(data, errors, active, names, **kwargs):
        assert all(len(ts) == 2 for ts in data.texts)
        held.append(set(np.flatnonzero(~active)))
        return original(data, errors, active, names, **kwargs)

    monkeypatch.setattr(phase, "fit_weights", observe)
    generator = phase.select_pool(rows, meta, models, "integrated_unpinned")
    assert generator["selected"] in ("C32+F8+X032", "C32+F8+T32+X032", "union")
    assert len(held) == 3 and set.union(*held) == set(range(len(rows)))
    for i, row in enumerate(rows):
        fold = int(phase.fingerprint(meta["cal_labels"][str(row["trial"])])[:12], 16) % 3
        assert i in held[fold]
    del rows[-1]["beam"]["X032"]
    with pytest.raises(ValueError, match="matched"):
        phase.fit_catalog(rows, meta, expanded_fit=True)
