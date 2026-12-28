"""CPU-only regressions for calibration isolation, scoring provenance and replay."""
import io
import json
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import eval_surprisal_multilm as mlm
import eval_wer2_causal as causal
import eval_wer2_phase0 as phase
import train_causal_fettuccine as train
import train_spoken_qwen_lora as spoken
from bit_experiments import causal_fettuccine_whisper as cw
from test_paper1_training_speedups import _make_variable_length_cache_and_alignments, make_tiny_whisper
from test_wer2_causal_climb import row


def test_day_sign_flips_are_exact_and_clustered():
    deltas = [2, -1, 4, 0, 3]
    expected = sum(abs(sum(a * b for a, b in zip(signs, deltas))) >= abs(sum(deltas))
                   for signs in product((-1, 1), repeat=5)) / 32
    assert causal.day_sign_flip_p([1, 1, 0, 4, 0, 3], [0, 0, 1, 0, 0, 0], [0, 0, 1, 2, 3, 4]) == expected
    assert causal.day_sign_flip_p([1] * 41, [0] * 41, range(41)) == 2 / 2**41
    assert causal.day_sign_flip_p([1], [1], [2]) == 1


def test_prior_and_cache_guards(tmp_path):
    args = causal.parser().parse_args(["--val-only", "--stage", "combine"])
    assert args.cal_noise == 1.65 and args.prior_mode == "wave4"
    with pytest.raises(ValueError, match="--w8-cache"):
        causal.evaluate(args, False)
    args.allow_missing_w8 = True
    assert causal.attach_caches(args, tmp_path, [row()], {}, {}) == ((), {})
    with pytest.raises(ValueError, match="candidate LM"):
        causal.rank_data([row()], ("C",), {"qwen": {"one": -1.0}})
    lm = {"qwen": {"one": -1., "two": -2.}}
    names, base = causal.rank_data([row()], ("C",), lm)
    _, zero = causal.rank_data([row()], ("C",), lm, prior_mode="zero")
    assert base.other0 == pytest.approx([.22 - .6 - 1, .22 - 1.2 - 1])
    assert np.array_equal(zero.other0, np.zeros(2))
    assert np.array_equal(zero.scores(np.zeros(len(names))), [-1, -2])
    with pytest.raises(ValueError, match="cal-noise"):
        causal.main(["--val-only", "--stage", "generate", "--cal-noise", "nan"])


def score_assets(tmp_path):
    w8 = tmp_path / "w8.jsonl"
    w8.write_text('{"key":"one","lp":-1}\n{"key":"two","lp":-2}\n')
    phase.write_json(tmp_path / "w8_check.json", dict(
        weight_sha256=phase.W8_SHA, count=2, format="sentPeriod", checks={"max": 0.}, tokenizer_sha256="fixture",
    ))
    wave = {"capacity": {"packs": {"w8": {"tokenizerSHA256": "fixture"}}},
            "ledger": {"trials": [{"text": ["one"]}, {"text": ["one"]}]}}
    phase.write_json(tmp_path / "wave.json", wave)
    specs = ["olmo2_1b", "opt_6_7b", "olmo2_7b", "mistral_small_24b", "spoken_qwen2b_lora=unscreened"]
    for k, mid in phase.resolve_cross_family(",".join(specs)).items():
        lp = -100 if k == "spoken_qwen2b_lora" else -5
        phase.write_json(tmp_path / f"{k}.json", dict(
            val_only=True, model_key=k, model_id=mid, batch_parity_diff=0., text_scores={"one": lp, "two": -1},
        ))
    return wave, ["--val-only", "--out-dir", str(tmp_path / "run"), "--wave4", str(tmp_path / "wave.json"),
                  "--cross-family", "--cross-family-models", ",".join(specs), "--cross-dir", str(tmp_path),
                  "--w8-cache", str(w8)]


@pytest.mark.parametrize("missing", ["w8", "olmo2_7b", "spoken_qwen2b_lora"])
def test_missing_scores_fail_closed(tmp_path, missing):
    wave, argv = score_assets(tmp_path)
    args = causal.parser().parse_args([*argv, "--stage", "combine"])
    if missing == "w8":
        args.w8_cache.write_text('{"key":"one","lp":-1}\n{"key":"other","lp":-2}\n')
    else:
        path = tmp_path / f"{missing}.json"
        data = json.loads(path.read_text())
        del data["text_scores"]["two"]
        phase.write_json(path, data)
    with pytest.raises(ValueError, match="candidate|incomplete"):
        causal.attach_caches(args, tmp_path, [row()], wave, {})


def test_replay_selects_oof_before_validation_and_builds_clean_controls(tmp_path, monkeypatch):
    wave, argv = score_assets(tmp_path)
    monkeypatch.setattr(phase, "wave4", lambda _: wave)
    monkeypatch.setattr(phase, "NUM_VAL", 2)
    rows = [row(), dict(row(), split="val"), dict(row(1), split="val", day=40)]
    for r in rows:
        r["beam"]["M32"] = [0, 1]
        r["lp"].update(M=[-1., -2.], bgM=[-1., -1.])
    meta = dict(seen_ids=[1], split_sha256="fixture")
    monkeypatch.setattr(causal, "read_generation", lambda *a: (meta, causal.ARCHIVED, rows))
    calls = []

    def fit(training, metadata, active, lm, cols, **kwargs):
        assert training == rows[:1]
        features, _ = causal.rank_data(training, active, lm, cols, **kwargs)
        family = lm["family"]["one"] if "family" in lm else None
        calls.append((active, family))
        # Deliberately make the OOF winner worse on validation.
        weights = dict(R=2.) if len(active) == 2 else {}
        return dict(names=list(features), weights=[weights.get(k, 0.) for k in features], tau=1, top_k=None,
                    ws=True, oof_edits={"False": 1 if weights else 5, "True": 6})

    monkeypatch.setattr(causal, "fit_ranker", fit)
    causal.main([*argv, "--stage", "combine-archived"])
    causal.main(["--val-only", "--stage", "verify", "--out-dir", str(tmp_path / "run")])
    records = [json.loads(s) for s in (tmp_path / "run/reproducibility_ledger.jsonl").read_text().splitlines()]
    assert [r["replay_status"] for r in records] == ["PENDING", "REPLAY_VERIFIED"]
    report = records[1]
    assert report["selected_by_oof_arm"] == "C32+R32"
    assert report["selected_by_oof_val_edits"] == 2 and report["selected_by_oof_val_wer"] == 100
    assert report["unseen_prompt_edits"] == 1 and report["unseen_prompt_wer"] == 100
    assert report["results"]["C32"]["edits"] == 0
    assert report["results"]["C32"]["paired_vs_C32"]["day_sign_flip_p"] == 1.
    assert len(report["results"]["clean_no_spoken_lora"]["server_lms"]) == 4
    assert (("C", "R", "M"), -5) in calls and (("C", "R", "M"), -24) in calls
    assert (("C",), None) in calls and (("C", "R", "M"), None) in calls
    for label in report["on_device_w8_only"].values():
        assert not report["results"][label]["server_lms"]
        assert "family" not in report["results"][label]["fit"]["names"]


def test_parity_is_random_stratified_and_checks_every_score(monkeypatch):
    sequences = [([i] * (i // 100 + 2), 1) for i in range(1000)]
    seen = []

    def scores(model, sample, device, *, batch_size):
        seen.append([ids[0] for ids, _ in sample])
        return [float(i) + (model if batch_size > 1 and i >= 900 else 0) for i in seen[-1]]

    monkeypatch.setattr(mlm, "score_sequences_exact_batches", scores)
    assert mlm.verify_stratified_parity(0., sequences, "cpu") == 0
    assert len(set(seen[0])) == 256 and {i // 100 for i in seen[0]} == set(range(10))
    assert mlm.verify_stratified_parity(.01, sequences, "cpu", atol=.02) == pytest.approx(.01)
    assert seen[0] == seen[2]
    with pytest.raises(ValueError, match="parity failed"):
        mlm.verify_stratified_parity(.01, sequences, "cpu", atol=.001)
    with pytest.raises(ValueError, match="parity failed"):
        mlm.verify_stratified_parity(float("nan"), sequences, "cpu")


def test_decontaminate_train_and_val_even_if_corpus_preexists(tmp_path, monkeypatch):
    path = tmp_path / "prompt.h5"
    with h5py.File(path, "w") as f:
        f["train/sentence"] = ["A red apple fell down"]
        f["val/sentence"] = ["The quick fox jumped high"]
    (tmp_path / "spoken_corpus_1_s42.json").write_text(json.dumps({"sentences": ["a red apple fell down"]}))
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as archive:
        archive.writestr("dialogues_train.txt", "A red apple fell down. Red apple fell down yesterday. "
                         "Quick fox jumped high again. This sentence is completely different.")
    monkeypatch.setattr(spoken, "_download_bytes",
                        lambda url, dest: b"chat_history\n" if url.endswith(".csv") else raw.getvalue())
    sentences, stats = spoken.build_spoken_corpus(tmp_path, num_sentences=1, exclude_train_h5=path)
    assert sentences == ["this sentence is completely different"]
    assert stats["excluded_t15_train_exact"] == stats["excluded_t15_train_4gram"] == 1
    assert stats["excluded_t15_val_4gram"] == 1 and stats["excluded_unique"] == 3
    with pytest.raises(ValueError, match="required"):
        spoken.build_spoken_corpus(tmp_path, num_sentences=1)


def test_val_coverage_rejects_missing_rows():
    model = SimpleNamespace(eval=lambda: None)
    split = SimpleNamespace(offsets=np.array([0, 1]))
    with pytest.raises(AssertionError, match="Incomplete validation"):
        train.predict_full_val(model, None, split, [0], 1, torch.device("cpu"), 1, rank=1)


def test_internal_selection_never_opens_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(cw, "WHISPER_WAIT_ID", 3)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    cache, align = _make_variable_length_cache_and_alignments(tmp_path, 512, 18, all_days=True)
    with np.load(align) as src:
        arrays = {k: src[k] for k in src if k.startswith("train/")}
    texts = ["Hello " + chr(97 + i) for i in range(18)]
    arrays["train/sentences"] = np.asarray(texts)
    np.savez(align, **arrays)
    sidecar = align.with_suffix(".json")
    phase.write_json(sidecar, dict(json.loads(sidecar.read_text()), npz_sha256=phase.file_sha256(align)))
    with h5py.File(cache, "r+") as h:
        del h["val"]
        h["train/sentence"][:] = texts
        inner, cal = phase.prompt_split(texts, h["train/day_idx"][:])
    make_tiny_whisper(tmp_path / "tiny")
    out = tmp_path / "held"
    argv = ["--cache", str(cache), "--alignments", str(align), "--hf-model", str(tmp_path / "tiny"),
            "--out", str(out), "--epochs", "1", "--device", "cpu", "--all-days", "--val-only",
            "--holdout-cal-split", "--select-on-internal-cal", "--adapter-widths", "16,8,8,8",
            "--max-source-positions", "128", "--max-tokens", "2", "--micro-batch-size", "2",
            "--unet-causal-mode", "frame_ln_stationary", "--prefix-sink-bins", "4"]
    order = train.epoch_order
    sampled = []

    def trace(ids, *a):
        sampled.extend(ids)
        return order(ids, *a)

    monkeypatch.setattr(train, "epoch_order", trace)
    train.run(train.parser().parse_args(argv))
    assert sampled == inner
    info = train.fd.read_run_info(out)
    assert info["n_inner_train"] == len(inner) and info["n_internal_cal"] == len(cal)
    assert info["internal_cal_sha256"] == phase.fingerprint((inner, cal))
    assert info["best_ckpt_epoch"] == info["best_wer_ckpt_epoch"] == 0
    assert info["best_ckpt_wer"] == info["best_wer_ckpt_wer"]
    for name in ("BEST", "BEST_WER", "LAST", "FINAL_EMA"):
        state = torch.load(out / f"{name}.pt", weights_only=True)
        assert state["manifest"] == info["manifest"]
        assert state["manifest"]["holdout_cal_split"]
        if name == "LAST":
            assert [r["trial_id"] for r in state["best"]["rows"]] == cal
    train.run(train.parser().parse_args([*argv, "--resume"]))
    assert sampled == inner


def test_phase0_assets_parallel_and_conflicting_targets(tmp_path, monkeypatch):
    import huggingface_hub

    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setitem(sys.modules, "nltk", SimpleNamespace(data=SimpleNamespace(find=lambda name: None)))
    target = tmp_path / "model.safetensors"
    target.touch()
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a: str(target))
    args = SimpleNamespace(checkpoint_root=tmp_path)
    with ThreadPoolExecutor(8) as pool:
        destinations = list(pool.map(phase.prepare_assets, [args] * 16))
    assert (destinations[0] / target.name).resolve() == target
    other = tmp_path / "other/model.safetensors"
    other.parent.mkdir()
    other.touch()
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a: str(other))
    with pytest.raises(ValueError, match="Conflicting"):
        phase.prepare_assets(args)


def test_best_wer_tracks_eligible_epochs_independently(tmp_path, monkeypatch):
    monkeypatch.setattr(cw, "WHISPER_WAIT_ID", 3)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    cache, align = _make_variable_length_cache_and_alignments(tmp_path, 512, 4, all_days=True)
    make_tiny_whisper(tmp_path / "tiny")
    out = tmp_path / "conv"
    argv = ["--cache", str(cache), "--alignments", str(align), "--hf-model", str(tmp_path / "tiny"),
            "--out", str(out), "--epochs", "4", "--eval-every", "1", "--device", "cpu", "--all-days",
            "--val-only", "--adapter-widths", "16,8,8,8", "--max-source-positions", "128",
            "--micro-batch-size", "2", "--unet-causal-mode", "frame_ln_stationary", "--prefix-sink-bins", "4",
            "--stop-token", "nocaptions", "--midpause-aug-prob", ".2", "--save-eval-snapshots"]
    # Parent, best conversational, best WER, ineligible lower WER, tied WER.
    scores = iter([.5, .4, .3, .2, .3])
    prefixes = iter([(.6, .8), (.9, .8), (.7, .8), (1., .0), (.7, .8)])
    monkeypatch.setattr(train, "predict_full_val", lambda *a, **kw: [dict(wer=next(scores))])
    monkeypatch.setattr(train.fd, "metrics", lambda rows: rows[0])

    def prefix(*a, **kw):
        score, recall = next(prefixes)
        return dict(conv_score=score, post_pause_recovery_rate=recall, aligned_complete_word_recall=recall)

    monkeypatch.setattr(train, "evaluate_val_prefixes", prefix)
    train.run(train.parser().parse_args(argv))
    info = train.fd.read_run_info(out)
    assert (info["best_ckpt_epoch"], info["best_ckpt_wer"]) == (0, .4)
    assert (info["best_wer_ckpt_epoch"], info["best_wer_ckpt_wer"]) == (1, .3)
    (out / "BEST_WER.pt").unlink()
    train.run(train.parser().parse_args([*argv, "--resume"]))
    for name, ep in [("BEST", 0), ("BEST_WER", 1)]:
        actual = train.read_last(out / f"{name}.pt")
        assert actual["epoch"] == ep
        torch.testing.assert_close(actual["model"], train.read_last(out / f"EVAL{ep}.pt")["model"], atol=0, rtol=0)


def test_frozen_phase0_membership_and_checkpoint_provenance(tmp_path):
    cohort = phase.OUT / "_phase0_work/cohort.json"
    if not cohort.is_file():
        pytest.skip("Local frozen Phase 0 calibration manifest unavailable")
    meta = json.loads(cohort.read_text())
    # Only use the frozen /train labels. The other rows have distinct placeholder prompts.
    refs = [meta["cal_labels"].get(str(i), "synthetic training placeholder") for i in range(8072)]
    with h5py.File(tmp_path / "labels.h5", "w") as cache:
        cache["train/sentence"] = refs
        split = SimpleNamespace(dataset="brandman_2024_text", group=cache["train"], in_channels=512,
                                days=np.zeros(8072, dtype=int), signature=lambda: meta["manifest"]["train_index_sha256"])
        inner, cal, audit = train.internal_cal_split(split, cohort)
        assert cal == meta["calibration"] and len(inner) == 6861
        assert audit["internal_cal_sha256"] == meta["split_sha256"]
        info = dict(model_kind="causal_fettuccine_whisper", causal_unet=True, lookahead_bins=0,
                    unet_causal_mode="frame_ln", dataset=split.dataset, in_channels=512, n_train=len(inner),
                    manifest=meta["manifest"] | audit, **audit)
        causal.check_run(info)
        with pytest.raises(ValueError, match="held-out"):
            causal.check_run(dict(info, internal_cal_sha256="wrong"))
        cache["train/sentence"][inner[0]] = refs[cal[0]]
        with pytest.raises(ValueError, match="Prompt overlap"):
            train.internal_cal_split(split, cohort)


def test_noise_zero_bypasses_all_perturbations(tmp_path, monkeypatch):
    args = causal.parser().parse_args(["--stage", "generate", "--val-only", "--cal-noise", "0",
                                       "--cache", str(tmp_path / "input.h5"), "--out-dir", str(tmp_path),
                                       "--device", "cpu"])
    with h5py.File(args.cache, "w"):
        pass
    monkeypatch.setattr(phase, "NUM_VAL", 1)
    raw = torch.tensor([[1.0, 2.0]])
    monkeypatch.setattr(causal.fd, "CacheSplit", lambda *a: SimpleNamespace(days=[0], spikes=lambda i: raw))
    monkeypatch.setattr(phase, "wave4", lambda p: {})
    monkeypatch.setattr(phase, "cohort", lambda *a: {"calibration": [0]})
    monkeypatch.setattr(causal, "check_cohort", lambda *a: None)
    monkeypatch.setattr(causal, "load_expert", lambda *a: SimpleNamespace(digest="fake", key=causal.EN))
    monkeypatch.setattr(causal, "backbone_hash", lambda p: "fake")
    monkeypatch.setattr(phase, "file_sha256", lambda p: "fake")
    monkeypatch.setattr(phase, "noisy_train", lambda *a, **kw: pytest.fail("Perturbed held-out input"))
    inputs = []

    def capture(experts, weights, x, day, split, trial):
        inputs.append((split, x.tolist()))
        return {}

    monkeypatch.setattr(causal, "generate_case", capture)
    causal.generate(args)
    assert inputs == [("train", raw.tolist()), ("val", raw.tolist())]
    assert json.loads((tmp_path / "_causal_work/model-0.json").read_text())["cal_noise"] == 0.
