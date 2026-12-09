"""CPU integration and protocol tests for chronological causal Whisper recalibration."""
import csv
import json
import runpy
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers
from transformers import WhisperTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import eval_causal_future_recal as bench
from eval_fettuccine_recal import paired_stats
from bit_experiments import causal_fettuccine_whisper as cw
from bit_experiments import ctc_recal as ctc
from bit_experiments import fettuccine_data as fd
from bit_experiments import phoneme_frames
from test_causal_fettuccine_train import make_tiny_whisper


@pytest.fixture
def setup_run(tmp_path, monkeypatch, request):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(18)
    variant = getattr(request, "param", "") or ""
    historical_t12 = variant == "historical_t12"
    asymmetric = getattr(request, "param", None) == "asymmetric_t12"
    dataset, channels = ("willett_2023_text", 256) if asymmetric or historical_t12 or variant.endswith("_t12") else ("brandman_2024_text", 512)
    cache = tmp_path / "cache.h5"
    rng = np.random.default_rng(99)
    with h5py.File(cache, "w") as f:
        f.attrs["dataset"] = dataset
        for split, days, blocks in (
            # Include train trials in scoring and later blocks. Earlier blocks are out of index order.
            ("train", [0, 1, 2, 2, 2, 2, 3, 3, 3, 3], [1, 1, 2, 1, 3, 4, 3, 1, 4, 2]),
            ("val", [0, 1, 2, 3], [2, 2, 3, 3]),
        ):
            if historical_t12:
                days = list(range(17))
                blocks = [1] * len(days)
            g = f.create_group(split)
            g["day_idx"] = days
            g["day"] = [json.dumps([2024, 1, d + 1]) for d in days]
            if asymmetric and split == "train":
                blocks[9] = 3  # Only one earlier trial on day 3.
            g["block"] = blocks
            g["trial_num"] = np.arange(len(days)) + 10
            g["sentence"] = ["Hello morning today" if split == "val" else "Hello world today"] * len(days)
            offsets = np.r_[0, np.cumsum([82 + i % 4 for i in range(len(days))])]
            g["offsets"] = offsets
            g["spikes"] = rng.normal(size=(offsets[-1], channels)).astype("f4")
    with h5py.File(cache) as f:
        manifest = fd.manifest(fd.CacheSplit(f, "train"), fd.CacheSplit(f, "val"), pretrain_max_day=15 if historical_t12 else 1)
    directory = tmp_path / "gate1"
    backbone_dir = directory / "backbone"
    backbone, _ = make_tiny_whisper(backbone_dir)
    # Gate 1 treats IDs above EOS as special tokens, as in the real Whisper vocabulary.
    vocab = {word: i for i, word in enumerate(("Hello", " world", " today", "Good", " morning", " now",
                                               "hello", "good", "<|endoftext|>", "<|startoftranscript|>",
                                               "<|notimestamps|>", "<|nocaptions|>"))}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
    backend.pre_tokenizer = pre_tokenizers.Split(pattern=" ", behavior="merged_with_next")
    tokenizer = WhisperTokenizerFast(tokenizer_object=backend, eos_token="<|endoftext|>",
                                     bos_token="<|startoftranscript|>", pad_token="<|endoftext|>")
    # Transformers 5 reconstructs Whisper's byte tokenizer on reload. Register our tiny
    # vocabulary as literal lexical tokens so teacher forcing has genuine word targets.
    tokenizer.add_tokens([AddedToken(w, normalized=False) for w in vocab if not w.startswith("<|")])
    tokenizer.save_pretrained(backbone_dir)
    assert fd.load_tokenizer(backbone_dir)("Hello world today", add_special_tokens=False).input_ids == [0, 1, 2]
    for config in (backbone.config, backbone.generation_config):
        config.pad_token_id = config.eos_token_id = tokenizer.eos_token_id
        config.decoder_start_token_id = config.bos_token_id = tokenizer.bos_token_id
    backbone.generation_config.begin_suppress_tokens = []
    backbone.generation_config.suppress_tokens = []
    # Give the tiny random decoder measurable sensitivity to its neural encoder.
    with torch.no_grad():
        backbone.model.decoder.layers[0].encoder_attn.out_proj.weight.mul_(10)
    backbone.save_pretrained(backbone_dir)
    info = dict(model_kind="causal_fettuccine_whisper", dataset=dataset, in_channels=channels,
                widths=[16, 12, 12, 12], max_source_positions=128, wait_token_id=vocab["<|nocaptions|>"], stop_mode="nocaptions",
                alignments_scope="past_only_from_scratch", alignments_sha256="1" * 64, lookahead_bins=0,
                silence_ctc_weight=0.2, lambda_ctc=0.12, word_end_margin_ms=180, settings={"final_flush_pad_ms": 100},
                manifest=manifest)
    if variant.startswith(("v2", "convft")):
        mode = "frame_ln" if variant.startswith("v2d") else ("frame" if variant.startswith("v2b") else "block")
        info["config"] = dict(prefix_sink_bins=4, lora_rank=4, unet_causal_mode=mode,
                              adapter_widths=info.pop("widths"), unfreeze_encoder_ln=True)
        info["settings"]["pretrain_max_day"] = max(manifest["past"])
        info["max_source_positions"] = 68  # 64 neural bins; all fixture trials overflow.
        if mode == "frame_ln":
            info["config"].update(dual_mask_bidir_prob=.2, aux_phoneme_ctc_weight=.1, day_input_mode="ortho")
        if variant.startswith("convft"):
            info["settings"]["init_from_ckpt"] = "v2c_parent"
    fd.write_json(directory / "run.json", info)
    model, _ = cw.load_causal_model(directory)
    fd.save_checkpoint(directory / "BEST.pt", dict(model=cw.learned_state(model), manifest=manifest, epoch=3,
                                                   config=info.get("config")))
    gru_init = ctc.GruCTC.__init__
    monkeypatch.setattr(ctc.GruCTC, "__init__", lambda self, channels: gru_init(self, channels, hidden=8))
    monkeypatch.setattr(phoneme_frames, "bit_phoneme_sequences",
                        lambda sentences, vocab: [[1, 2, 40, 3, 4, 40, 5, 6, 40] for _ in sentences])
    aligner = tmp_path / "scratch_gru.pt"
    gru = ctc.CTCRecal("gru_phoneme_ctc", info["dataset"])
    fd.save_checkpoint(aligner, dict(model=gru.decoder.state_dict(), manifest=manifest,
                                     run=dict(backbone="gru_phoneme_ctc", dataset=info["dataset"], in_channels=channels,
                                              provenance=dict(scope="past_only_from_scratch", init="none"))))
    args = ["--cache", str(cache), "--checkpoint-dir", str(directory), "--out", str(tmp_path / "eval"),
            "--eval-cohort", "checkpoint", "--adapt-epochs", "2", "--aligner-recal-epochs", "2", "--max-tokens", "4", "--budgets", "0", "all",
            "--batch-size", "2", "--micro-batch-size", "1", "--chunk-ms", "320", "--n-boot", "37",
            "--device", "cpu", "--val-only", "--arms", bench.ZERO, bench.FULL, bench.PREFIX]
    yield args, aligner
    torch.set_num_threads(previous)


def test_split_selection_and_test_lock(setup_run):
    argv, _ = setup_run
    args = bench.parser().parse_args(argv + ["--split", "test", "--arms", bench.ZERO])
    with pytest.raises(ValueError, match="--allow-test"):
        bench.run(args)
    with h5py.File(args.cache) as f:
        train, val = fd.CacheSplit(f, "train"), fd.CacheSplit(f, "val")
        for d, expected in [(2, [3, 2]), (3, [7, 9])]:
            earlier, scoring = fd.calibration_pool(train, val, d)
            assert earlier == expected
            assert all(train.blocks[i] < min(val.blocks[scoring]) for i in earlier)
            assert fd.select_budget(earlier, "1", 99, d) == expected[:1]
    with pytest.raises(ValueError, match="--allow-no-aligner"):
        bench.run(bench.parser().parse_args(argv))


@pytest.mark.parametrize("bad", ["scope", "init", "encoder_sha256", "past", "path"])
def test_historical_aligner_provenance(setup_run, bad):
    argv, path = setup_run
    args = bench.parser().parse_args(argv)
    ckpt, _ = fd.load_checkpoint(path)
    manifest = json.loads(json.dumps(ckpt["manifest"]))
    if bad == "past":
        ckpt["manifest"].update(past=[0, 1, 2], future=[3])
    elif bad == "path":
        path = path.with_name("BEST_core.pt")
    else:
        ckpt["run"]["provenance"][bad] = dict(scope="future", init="BEST_core",
                                               encoder_sha256="some-other-encoder")[bad]
    fd.save_checkpoint(path, ckpt)
    with h5py.File(args.cache) as f, pytest.raises(ValueError, match="Refusing|past days"):
        bench.FrozenAligner(path, manifest, fd.CacheSplit(f, "train"), torch.device("cpu"))


def test_exact_future_cohorts_and_defaults():
    dates = {str(i): date for i, date in zip(range(34, 39), fd.PAPER_DATES)}
    dates.update({str(i): f"2025.01.{i-38:02d}" for i in range(39, 45)})
    manifest = dict(dates=dates, past=list(range(34)), future=list(range(34, 39)))
    assert bench.cohort_days(manifest, "brandman_2024_text", "all_future") == {
        "all_future": list(range(34, 45)), "tail2025": list(range(39, 45)), "fettuccine5": list(range(34, 39))}
    manifest = dict(dates={str(i): str(i) for i in range(24)}, past=list(range(16)), future=list(range(16, 24)))
    for name in ("checkpoint", "all_future"):
        assert bench.cohort_days(manifest, "willett_2023_text", name) == {name: list(range(16, 24))}
    args = bench.parser().parse_args(["--cache", "a", "--checkpoint-dir", "b", "--out", "c"])
    assert (args.split, args.allow_test, args.carry_state, args.selection_mode) == ("val", False, False, "prefix")
    assert args.budgets == ["0", "5", "10", "20", "50", "all"] and args.seeds == [42] and args.arms == list(bench.ARMS)
    assert (args.lr, args.adapt_epochs, args.batch_size, args.micro_batch_size) == (None, 100, 16, 4)
    assert (args.max_tokens, args.aligner_recal_epochs, args.mic_lead_ms) == (48, 30, None)
    assert not bench.parser().allow_abbrev


def test_cli_all_arms_and_resume(setup_run, capsys, monkeypatch):
    argv, path = setup_run
    argv = argv + ["--frozen-aligner-ckpt", str(path), "--lr", "0.01", "--adapt-epochs", "6"]
    # Exercise the same __main__, parser, model/backbone IO and outputs as the shell entry point.
    monkeypatch.setattr(sys, "argv", [bench.__file__, *argv])
    extracted = []
    original = bench.align.extract_split_alignments

    def extract(model, split, ids, targets, **kw):
        assert not model.training and not torch.is_grad_enabled()
        assert all(not p.requires_grad for p in model.parameters())
        extracted.append((split.group.name, tuple(ids)))
        return original(model, split, ids, targets, **kw)

    monkeypatch.setattr(bench.align, "extract_split_alignments", extract)
    runpy.run_path(bench.__file__, run_name="__main__")
    assert "CAUSAL_FUTURE_RECAL_DONE" in capsys.readouterr().out
    assert extracted == [("/val", (2,)), ("/val", (3,)), ("/train", (3, 2)), ("/train", (7, 9))]
    args = bench.parser().parse_args(argv)
    out = args.out
    summary = json.loads((out / "summary.json").read_text())
    assert len(summary["sessions"]) == 6
    assert summary["primary_cohort"] == "checkpoint"
    assert set(summary["aligner_free_metrics"]) == {"wer", "cer", "word_revision_rate", "normalized_erasure_ref"}
    params = summary["provenance"]["trainable_parameters"]
    assert params["decoder"] == 0
    assert all(params[key] > 0 for key in ("adapter", "encoder_lora", "ctc_head"))
    assert all(m["mic_lead_ms_used"] is None for m in summary["pooled"] if m["chunk_ms"])
    # A tiny random Whisper may produce identical hypotheses after fitting.
    # Check every reported contrast against the two independently scored corpora.
    observed = {(r["arm"], r["budget"], r["chunk_ms"], r["policy"]): r["wer"] for r in summary["pooled"]}
    for e in summary["paired"]:
        actual = observed[e["arm"], e["budget"], e["chunk_ms"], e["policy"]]
        base = observed[e["baseline_arm"], e["baseline_budget"], e["baseline_chunk_ms"], e["baseline_policy"]]
        assert e["wer"]["pooled_delta"] == pytest.approx(actual - base)
    assert any(m["aligned_complete_word_recall"] and m["aligned_complete_word_recall"] > 0
               for m in summary["pooled"] if m["chunk_ms"])
    assert {e["policy"] for e in summary["paired"] if e["arm"] == e["baseline_arm"] == bench.ZERO
            and e["baseline_policy"] == "offline"} == {"unconstrained", "append_only", "la3", "ar_tail_w2_hyst",
                                                        "conf_085"}
    assert summary["provenance"]["training"] == dict(lambda_ctc=0.12, word_end_margin_ms=180,
                                                      silence_ctc_weight=0.2, final_flush_pad_ms=100, final_pad_bins=5,
                                                      prespeech_crop_prob=0.30)
    for s in summary["sessions"]:
        expected = {2: [3, 2], 3: [7, 9]}[s["day"]]
        assert s["calibration_ids"] == ([] if s["arm"] == bench.ZERO else expected)
        assert s["scoring_ids"] == [s["day"]] and s["aligned_scoring_trials"] == 1
        if s["arm"] == bench.PREFIX:
            assert s["aligned_calibration_trials"] == 2
    assert len(summary["pooled"]) == 2 * 3 * 6  # offline plus five streaming policies per arm
    assert len(summary["per_day"]) == len(list(csv.DictReader((out / "per_day_metrics.csv").open()))) == 36
    assert len(summary["paired"]) == 2 * (3 * 6 + 2 * 2 + 5)
    for entry in summary["paired"]:
        assert entry["day_ids"] == [2, 3] and entry["trials"] == 2
        assert entry["wer"]["sign_flip_patterns"] == 4
        assert entry["exact_signflip_min_p"] == entry["wer"]["exact_signflip_min_p"] == 0.5
        assert 0 <= entry["cer"]["sign_flip_p"] <= 1
        if entry["chunk_ms"] and entry["baseline_chunk_ms"]:
            assert "mean_commit_upl_neural_nonfinal_ms" in entry
            assert "mean_stabilized_upl_neural_nonfinal_ms" in entry
            assert "pre_onset_hallucination_rate" in entry and "normalized_erasure_ref" in entry
    for arm in (bench.ZERO, bench.FULL, bench.PREFIX):
        stem = f"{arm}_k{'0' if arm == bench.ZERO else 'all'}_s42_chunk320"
        rows = bench.read_jsonl(out / f"rows_{stem}_la3.jsonl")
        assert [r["day"] for r in rows] == [2, 3]
        assert all("comm_upl_nonfinal_ms" in r and "aligned_complete_hits" in r for r in rows)
        trace = bench.read_jsonl(out / f"onset_trace_{stem}.jsonl")
        assert {r["day"] for r in trace} == {2, 3}
        assert min(r["t_ms"] for r in trace) == 320
    words = [w for path in out.glob("rows_*_chunk320_*.jsonl") for row in bench.read_jsonl(path) if row["hyp"]
             for w in row["word_latencies"]]
    assert any(w["ref_word_idx"] < 2 and w["stab_upl_ms"] and w["comm_upl_ms"] for w in words)
    # Resume must verify raw files and reconstruct all summaries without fitting or scoring again.
    monkeypatch.setattr(bench.stream, "evaluate_chunk_size", lambda *a, **k: pytest.fail("rescored"))
    assert bench.run(bench.parser().parse_args(argv + ["--resume"])) == summary
    with pytest.raises(ValueError, match="identical"):
        bench.run(bench.parser().parse_args(argv + ["--resume", "--carry-state"]))
    next(out.glob("rows*.jsonl")).write_text("")
    with pytest.raises(ValueError, match="Corrupt completed"):
        bench.run(bench.parser().parse_args(argv + ["--resume"]))


@pytest.mark.parametrize("carry", [False, True])
def test_reset_and_trainable_parameters(setup_run, monkeypatch, carry):
    argv, path = setup_run
    args = bench.parser().parse_args(argv + ["--arms", bench.FULL, bench.PREFIX, "--frozen-aligner-ckpt", str(path),
                                             "--policies", "unconstrained"] + (["--carry-state"] if carry else []))
    base, _ = fd.load_checkpoint(args.checkpoint_dir / "BEST.pt")
    previous = {}
    decoder = {}
    original = bench.fit_day
    make_example = bench.train_cli.make_training_example
    examples = []

    def inspect_example(*a, **kw):
        example = make_example(*a, **kw)
        assert kw["prespeech_crop_prob"] == 0.30
        if example["is_crop"]:
            assert not example["jitter"]
        else:
            assert example["jitter"] and len(example["spikes"]) == len(a[0]) + 5
        examples.append((kw["crop_prob"], example["is_crop"]))
        return example

    def inspect_fit(model, tokenizer, split, ids, iv, arm, seed, day, *rest):
        assert split.group.name == "/train"
        assert (set(iv) == set(ids)) if arm == bench.PREFIX else iv is None
        start = cw.learned_state(model)
        expected = previous[arm] if carry and day == 3 else base["model"]
        assert all(torch.equal(v, expected[k]) for k, v in start.items())
        dec = model.whisper.model.decoder
        assert all(not p.requires_grad for p in dec.parameters())
        if not decoder:
            decoder.update({k: v.clone() for k, v in dec.state_dict().items()})
        assert model.adapt_augment == "on"
        assert {n for n, p in model.named_parameters() if p.requires_grad} == set(start)
        examples.clear()
        diag = original(model, tokenizer, split, ids, iv, arm, seed, day, *rest)
        assert diag["jitter_steps"] == 5
        assert {p for p, _ in examples} == ({0.5} if arm == bench.PREFIX else {0.0})
        if arm == bench.FULL:
            assert diag["crops"] == 0
        assert all(torch.equal(v, decoder[k]) for k, v in dec.state_dict().items())
        previous[arm] = cw.learned_state(model)
        assert any(not torch.equal(start[k], v) for k, v in previous[arm].items())
        return diag

    monkeypatch.setattr(bench.train_cli, "make_training_example", inspect_example)
    monkeypatch.setattr(bench, "fit_day", inspect_fit)
    result = bench.run(args)
    assert sum(s["fit"]["crops"] for s in result["sessions"] if s["arm"] == bench.PREFIX and "fit" in s) > 0
    assert set(previous) == {bench.FULL, bench.PREFIX}


def test_fallback_and_underfilled_budgets(setup_run, monkeypatch):
    argv, _ = setup_run
    args = bench.parser().parse_args(argv + ["--allow-no-aligner", "--budgets", "3", "all", "--policies", "la3"])
    original = bench.train_cli.train_causal_batch
    synthetic = []
    def inspect(model, optimizer, examples, *args, **kw):
        for ex in examples:
            if ex["is_crop"]:
                synthetic.append(ex)
                assert ex["spikes"].count_nonzero() == 0 and len(ex["spikes"]) == 16
                assert ex["target"] == [11] and ex["ctc_target"] == [] and not ex["jitter"]
        return original(model, optimizer, examples, *args, **kw)
    monkeypatch.setattr(bench.train_cli, "train_causal_batch", inspect)
    summary = bench.run(args)
    assert synthetic
    assert summary["provenance"]["prefix_source"] == "synthetic_silence_and_full_trial"
    assert all(s["status"] == "insufficient_budget" for s in summary["sessions"] if s["budget"] == "3")
    assert all(m["pre_onset_hallucination_rate"] is None and m["mic_lead_ms_used"] is None
               for m in summary["pooled"] if m["chunk_ms"])
    assert all(r["budget"] != "3" for r in summary["paired"])


def test_session_inference_matches_reference_and_rejects_unpaired_trials():
    # Unequal trial/word counts and two seeds: seeded trial-level or unweighted-day bootstrap would differ.
    rows = [{"day": d, "trial_id": 10 * d + j, "ref": "hello world " * (j + 1), "hyp": "hello"}
            for d in range(11) for j in range(d % 3 + 1)]
    left = {s: [dict(r, hyp=r["ref"] if (r["trial_id"] + s) % 3 == 0 else "") for r in rows] for s in [42, 43]}
    right = {s: rows for s in left}
    def counts(by_seed):
        return {s: {d: bench.session_counts([r for r in rs if r["day"] == d], False) for d in range(11)}
                for s, rs in by_seed.items()}
    a, b = counts(left), counts(right)
    actual = bench.paired_sessions(a, b, range(11), 350)
    expected = paired_stats(left, right, 350)
    for metric in ["wer", "cer"]:
        assert actual[metric]["sign_flip_patterns"] == 2048
        for k, value in expected[metric].items():
            if k != "sign_flip_p":
                assert actual[metric][k] == pytest.approx(value)
        # Enumerate swaps of paired session edit totals, holding the common corpus denominator fixed.
        diffs = [sum(a[s][d][1][metric][0] - b[s][d][1][metric][0] for s in left) for d in range(11)]
        permuted = [sum(x * sign for x, sign in zip(diffs, signs))
                    for signs in bench.itertools.product((-1, 1), repeat=11)]
        p = np.mean(np.abs(permuted) >= abs(sum(diffs)))
        assert actual[metric]["sign_flip_p"] == p
    b[43][4][0][0] = (40, "changed reference")
    with pytest.raises(ValueError, match="Trial IDs or references"):
        bench.paired_sessions(a, b, range(11), 350)


def test_interrupted_random_budget_resumes_and_syncs_in_order(setup_run, monkeypatch, capsys):
    argv, path = setup_run
    argv += ["--frozen-aligner-ckpt", str(path), "--budgets", "1", "--selection-mode", "random",
             "--seeds", "43", "--policies", "la3", "--rclone-dest", "mock:results"]
    args = bench.parser().parse_args(argv)
    copies = []

    def fake_copy(cmd, *, input, text, check, timeout):
        assert timeout == 300
        assert cmd == ["rclone", "copy", str(args.out), "mock:results", "--files-from", "-"]
        names = input.splitlines()
        assert text and check and all((args.out / n).is_file() for n in names)
        copies.append(names)

    monkeypatch.setattr(bench.subprocess, "run", fake_copy)
    original = bench.fit_day
    aligned = []
    extract = bench.align.extract_split_alignments

    def track_calibration(model, split, ids, *a, **kw):
        if split.group.name == "/train":
            aligned.append(tuple(ids))
        return extract(model, split, ids, *a, **kw)

    monkeypatch.setattr(bench.align, "extract_split_alignments", track_calibration)
    with monkeypatch.context() as patch:
        def interrupt(model, tokenizer, split, ids, iv, arm, seed, day, *rest):
            if arm == bench.PREFIX and day == 3:
                raise InterruptedError("simulated interruption")
            return original(model, tokenizer, split, ids, iv, arm, seed, day, *rest)
        patch.setattr(bench, "fit_day", interrupt)
        with pytest.raises(InterruptedError):
            bench.run(args)
    assert "CAUSAL_FUTURE_RECAL_DONE" not in capsys.readouterr().out
    assert len(list(args.out.glob("progress_*.json"))) == 2
    assert copies[0][0] == "run.json" and copies[1] == ["progress_zero_shot_k0_s43.json"]
    assert not (args.out / "summary.json").exists()
    aligned.clear()
    def resume_fit(model, tokenizer, split, ids, iv, arm, seed, day, *rest):
        assert arm == bench.PREFIX
        return original(model, tokenizer, split, ids, iv, arm, seed, day, *rest)
    monkeypatch.setattr(bench, "fit_day", resume_fit)
    result = bench.run(bench.parser().parse_args(argv + ["--resume"]))
    expected = {d: fd.select_budget(pool, "1", 43, d, "random") for d, pool in [(2, [3, 2]), (3, [7, 9])]}
    assert aligned == [tuple(expected[d]) for d in (2, 3)]
    for s in result["sessions"]:
        if s["arm"] != bench.ZERO:
            assert s["calibration_ids"] == expected[s["day"]]
    assert copies[-2] == ["progress_fettuccine_finetune_prefix_k1_s43.json"]
    assert copies[-1] == ["per_day_metrics.csv", "summary.json"]


@pytest.mark.parametrize("dataset,limit", [("brandman_2024_text", 33), ("willett_2023_text", 15)])
def test_both_checkpoints_reject_nonhistorical_manifest(setup_run, dataset, limit):
    argv, aligner_path = setup_run
    args = bench.parser().parse_args(argv + ["--frozen-aligner-ckpt", str(aligner_path)])
    with h5py.File(args.cache, "r+") as f:
        f.attrs["dataset"] = dataset
        train = fd.CacheSplit(f, "train")
        for path in (args.checkpoint_dir / "BEST.pt", aligner_path):
            ckpt, _ = fd.load_checkpoint(path)
            ckpt["manifest"].update(past=[limit + 1], future=[limit + 2])
            if path == aligner_path:
                ckpt["run"]["dataset"] = dataset
            fd.save_checkpoint(path, ckpt)
        with pytest.raises(ValueError, match=f"historical cutoff {limit}"):
            bench.FrozenAligner(aligner_path, ckpt["manifest"], train, torch.device("cpu"))
    run_file = args.checkpoint_dir / "run.json"
    info = json.loads(run_file.read_text())
    fd.write_json(run_file, dict(info, dataset=dataset, manifest=ckpt["manifest"]))
    with pytest.raises(ValueError, match=f"historical cutoff {limit}"):
        bench.run(args)


@pytest.mark.parametrize("key", ["word_end_margin_ms", "final_flush_pad_ms", "lambda_ctc",
                                 "silence_ctc_weight", "stop_mode", "lookahead_bins"])
def test_required_training_metadata(setup_run, key):
    argv, _ = setup_run
    args = bench.parser().parse_args(argv + ["--arms", bench.ZERO])
    path = args.checkpoint_dir / "run.json"
    info = json.loads(path.read_text())
    (info if key in info else info["settings"]).pop(key)
    fd.write_json(path, info)
    with pytest.raises(ValueError, match=key):
        bench.run(args)


@pytest.mark.parametrize("key,value", [("model_kind", "fettuccine_whisper"), ("alignments_scope", "all_days"),
                                       ("alignments_sha256", "f4c4b15b8510" + "0" * 52)])
def test_whisper_rejects_wrong_alignment_provenance(setup_run, key, value):
    argv, _ = setup_run
    args = bench.parser().parse_args(argv + ["--arms", bench.ZERO])
    path = args.checkpoint_dir / "run.json"
    fd.write_json(path, {**json.loads(path.read_text()), key: value})
    with pytest.raises(ValueError, match="past_only_from_scratch|alignments_sha256"):
        bench.run(args)


@pytest.mark.parametrize("dirname", ["stage1_ctc", "BEST_core"])
def test_aligner_checks_resolved_checkpoint_path(setup_run, dirname):
    argv, path = setup_run
    directory = path.parent / dirname
    directory.mkdir()
    moved = path.rename(directory / "BEST.pt")
    path.symlink_to(moved)
    args = bench.parser().parse_args(argv)
    with h5py.File(args.cache) as f, pytest.raises(ValueError, match="Refusing"):
        bench.FrozenAligner(path, fd.load_checkpoint(moved)[0]["manifest"], fd.CacheSplit(f, "train"),
                            torch.device("cpu"))


def test_t12_rejects_mic_offset(setup_run):
    argv, _ = setup_run
    args = bench.parser().parse_args(argv + ["--arms", bench.ZERO, "--mic-lead-ms", "50"])
    path = args.checkpoint_dir / "run.json"
    fd.write_json(path, dict(json.loads(path.read_text()), dataset="willett_2023_text"))
    with pytest.raises(ValueError, match="mic-lead-ms.*T12"):
        bench.run(args)


@pytest.mark.parametrize("setup_run", ["asymmetric_t12"], indirect=True)
def test_asymmetric_pool_daily_aligner_isolation_and_shared_scoring(setup_run, monkeypatch):
    argv, path = setup_run
    args = bench.parser().parse_args(argv + ["--frozen-aligner-ckpt", str(path), "--policies", "la3",
                                             "--budgets", "1", "2", "--seeds", "43", "44", "--eval-cohort", "all_future"])
    with h5py.File(args.cache) as f:
        train = fd.CacheSplit(f, "train")
        spike_ids = {train.spikes(i).numpy().tobytes(): i for i in range(len(train.days))}
    historical = fd.load_checkpoint(path)[0]["model"]
    batches = {}
    original = ctc.train_batch

    def inspect_batch(model, optimizer, xs, targets):
        if optimizer not in batches:
            assert all(torch.equal(v, historical[k]) for k, v in model.decoder.state_dict().items())
            batches[optimizer] = []
        batches[optimizer].append(([spike_ids[x.numpy().tobytes()] for x in xs], optimizer.param_groups[0]["lr"]))
        return original(model, optimizer, xs, targets)

    monkeypatch.setattr(ctc, "train_batch", inspect_batch)
    score = bench.stream.evaluate_chunk_size
    seen = []

    def inspect_score(model, kind, tokenizer, scoring, ids, intervals, *args, **kwargs):
        seen.append((ids[0], id(intervals)))
        return score(model, kind, tokenizer, scoring, ids, intervals, *args, **kwargs)

    monkeypatch.setattr(bench.stream, "evaluate_chunk_size", inspect_score)
    summary = bench.run(args)
    # Two full-pool fits for evaluation timings, followed by independent fits per prefix budget/seed/day.
    expected = [[3, 2], [7], [3], [7], [3], [7], [3, 2], [3, 2]]
    assert len(batches) == len(expected)
    for calls, ids in zip(batches.values(), expected, strict=True):
        for epoch, rate in enumerate((1e-3, 1e-4)):
            chunk = calls[epoch * len(ids):(epoch + 1) * len(ids)]
            assert sorted(i for batch, _ in chunk for i in batch) == sorted(ids)
            assert all(lr == pytest.approx(rate) for _, lr in chunk)
    assert len(seen) == 2 + 2 * 2 * 3  # zero-shot scored once per day despite two seeds
    for first in args.out.glob("*zero_shot_k0_s43*.jsonl"):
        assert first.read_bytes() == first.with_name(first.name.replace("_s43", "_s44")).read_bytes()
    for day, pool in ((2, [3, 2]), (3, [7])):
        record = json.loads((args.out / f"scoring_intervals_day{day}.json").read_text())
        assert (record["fit_ids"], record["scoring_ids"]) == (pool, [day])
        assert max(record["fit_blocks"]) < record["first_scoring_block"] and record["scoring_split"] == "val"
        assert len(record["intervals"][str(day)]) == 3
        assert len({identity for d, identity in seen if d == day}) == 1
        quality = summary["scoring_alignment_quality"][str(day)]
        assert quality == record["quality"]
        assert quality["eval_aligner_steps"] == 2 * len(pool)
        for key in ("eval_aligner_frozen_per", "eval_aligner_recal_per", "median_first_onset_ms",
                    "median_word_dur_ms", "exact_word_interval_frac"):
            assert quality[key] is not None
        for row in summary["per_day"]:
            if row["day"] == day:
                assert all(row[k] == v for k, v in quality.items())
                if row["arm"] == bench.PREFIX:
                    assert row["cal_aligner_steps"] == 2 * int(row["budget"])
                    assert row["cal_exact_word_interval_frac"] == 1
                    assert min(row["cal_aligner_frozen_per"], row["cal_aligner_recal_per"]) >= 0
    with (args.out / "per_day_metrics.csv").open() as f:
        assert all(r["eval_aligner_frozen_per"] and r["eval_aligner_recal_per"] for r in csv.DictReader(f))
    assert summary["primary_cohort"] == "all_future"
    assert summary["common_budget_days"] == [2]
    for row in summary["pooled"]:
        assert row["day_ids"] == ([2] if row["day_scope"] == "common_budgets" or row["budget"] == "2" else [2, 3])
    for row in summary["paired"]:
        assert row["exact_signflip_min_p"] == 2 / 2 ** len(row["day_ids"])
        if row["day_scope"] == "common_budgets":
            assert row["day_ids"] == [2]


def test_frozen_mode_mic_override_and_training_options(setup_run, monkeypatch):
    argv, path = setup_run
    args = bench.parser().parse_args(argv + ["--frozen-aligner-ckpt", str(path), "--aligner-recal-epochs", "0",
                                             "--policies", "la3", "--mic-lead-ms", "12.5"])
    run_path = args.checkpoint_dir / "run.json"
    info = json.loads(run_path.read_text())
    info["settings"].update(final_flush_pad_ms=0, prespeech_crop_prob=0.72)
    fd.write_json(run_path, info)
    monkeypatch.setattr(ctc, "train_batch", lambda *a: pytest.fail("fit when frozen"))
    result = bench.run(args)
    assert result["provenance"]["training"]["prespeech_crop_prob"] == 0.72
    for row in result["per_day"]:
        assert row["eval_aligner_frozen_per"] == row["eval_aligner_recal_per"]
        assert row["eval_aligner_steps"] == 0
        if row["chunk_ms"]:
            assert row["mic_lead_ms_used"] == 12.5
    assert all(s["fit"]["jitter_steps"] > 0 for s in result["sessions"] if "fit" in s)


def test_drive_timeout_preserves_local_result_and_withholds_marker(setup_run, monkeypatch):
    argv, _ = setup_run
    args = bench.parser().parse_args(argv + ["--arms", bench.ZERO, "--policies", "la3", "--rclone-dest", "mock:"])
    attempts, backoff = [], []

    def timeout(command, **kwargs):
        assert kwargs["timeout"] == 300
        attempts.append(kwargs["input"].splitlines())
        raise bench.subprocess.TimeoutExpired(command, 300)

    monkeypatch.setattr(bench.subprocess, "run", timeout)
    monkeypatch.setattr(bench.time, "sleep", backoff.append)
    with pytest.warns(UserWarning, match="Drive sync failed"):
        result = bench.run(args)
    assert json.loads((args.out / "summary.json").read_text()) == result
    assert len(attempts) == 6 and backoff == [1, 2, 1, 2]
    assert all(not name.startswith("progress_") for batch in attempts for name in batch)


def test_signflip_uses_corpus_weights_with_unequal_day_lengths():
    # Session edit differences +10, -1, +2 over 100, 1, 2 words. Flipping day rates would give p=1.
    left, right = {}, {}
    for day, (n, e_left, e_right) in enumerate(((100, 10, 0), (1, 0, 1), (2, 2, 0))):
        for counts, errors in ((left, e_left), (right, e_right)):
            row = dict(trial_id=day, ref=" ".join(["a"] * n), hyp=" ".join(["a"] * (n - errors)))
            counts[day] = bench.session_counts([row], False)
    stat = bench.paired_sessions({42: left}, {42: right}, [0, 1, 2], 100)["wer"]
    assert stat["pooled_delta"] == pytest.approx(11 / 103)
    assert stat["sign_flip_p"] == 0.5
    assert stat["exact_signflip_min_p"] == 0.25


@pytest.mark.parametrize("setup_run", ["v2c_t15", "v2c_t12"], indirect=True)
@pytest.mark.parametrize("carry", [False, True])
def test_rotation_trajectory_freezes_backbone_and_persists_native_maps(setup_run, carry, monkeypatch):
    argv, _ = setup_run
    args = bench.parser().parse_args(argv + [
        "--arms", bench.ORTHO, bench.SHIFT_ORTHO, "--budgets", "1", "all", "--policies", "la3",
        "--causal-overflow-trim", "--overflow-nsp-thresh", "0.50", "--beam-size", "2",
        "--save-day-adapters", *(["--carry-state"] if carry else [])])
    previous, backbone = {}, {}
    fit = bench.fit_day
    evaluate = bench.stream.evaluate_chunk_size
    stream_calls = []

    def observe_fit(model, tokenizer, split, ids, iv, arm, seed, day, *rest):
        assert iv is None and model.unet_causal_mode == "block" and model.neural_capacity == 64
        assert model.prefix_sink_bins == 4 and model.whisper.model.encoder.layers[0].self_attn.q_proj.a.out_features == 4
        n_blocks = model.in_channels // 128
        assert model.condition == f"{'shift_scale_' if arm == bench.SHIFT_ORTHO else ''}ortho{n_blocks}x128"
        assert model.pre_adapter.skew_raw.shape == (n_blocks, 128, 128)
        if n_blocks == 2:
            assert model.pre_adapter.order[:64].tolist() == list(range(32, 96))
        frozen = {k: v for k, v in model.named_parameters() if not k.startswith("pre_adapter.")}
        if not backbone:
            backbone.update({k: v.detach().clone() for k, v in frozen.items()})
        assert all(not v.requires_grad and torch.equal(v, backbone[k]) for k, v in frozen.items())
        assert all(v.requires_grad for v in model.pre_adapter.parameters())
        start = {k: v.detach().clone() for k, v in model.pre_adapter.named_parameters()}
        key = (arm, len(ids))
        if carry and day == 3:
            assert all(torch.equal(v, previous[key][k]) for k, v in start.items())
        else:
            assert all(torch.count_nonzero(v) == 0 for v in start.values())
        diag = fit(model, tokenizer, split, ids, iv, arm, seed, day, *rest)
        assert diag["steps"] > 0 and diag["lr"] == .001
        assert not torch.equal(start["skew_raw"], model.pre_adapter.skew_raw)
        assert all(torch.equal(v, backbone[k]) and v.grad is None for k, v in frozen.items())
        previous[key] = {k: v.detach().clone() for k, v in model.pre_adapter.named_parameters()}
        return diag

    def observe_stream(*a, **kw):
        stream_calls.append(kw)
        assert not torch.is_grad_enabled()
        assert (kw["beam_size"], kw["beam_len_pen"], kw["overflow_nsp_thresh"]) == (2, .2, .50)
        assert (kw["overflow_max_enc_bins"], kw["overflow_lead_quanta"], kw["causal_overflow_trim"]) == (64, 6, True)
        return evaluate(*a, **kw)

    monkeypatch.setattr(bench, "fit_day", observe_fit)
    monkeypatch.setattr(bench.stream, "evaluate_chunk_size", observe_stream)
    result = bench.run(args)
    assert len(result["sessions"]) == len(stream_calls) == 8
    for session in result["sessions"]:
        record = torch.load(args.out / session["adapter_file"], weights_only=True)
        assert record["condition"] == session["condition"] and record["day"] == session["day"]
        if session["day"] == 3:
            for name, v in previous[session["arm"], len(session["calibration_ids"])].items():
                assert torch.equal(record["pre_adapter"][name], v)
    args.resume = True
    assert bench.run(args) == result and len(stream_calls) == 8
    (args.out / result["sessions"][0]["adapter_file"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Corrupt completed"):
        bench.run(args)


@pytest.mark.parametrize("setup_run", ["v2b_t15", "v2d_t12", "convft_t15"], indirect=True)
def test_architecture_variants_replay_at_checkpoint_capacity(setup_run, monkeypatch):
    argv, _ = setup_run
    args = bench.parser().parse_args(argv + ["--arms", bench.ORTHO, "--budgets", "1",
                                             "--policies", "la3", "--causal-overflow-trim"])
    info = fd.read_run_info(args.checkpoint_dir)
    model, _ = cw.load_causal_model(args.checkpoint_dir)
    cw.restore(model, fd.load_checkpoint(args.checkpoint_dir / "BEST.pt")[0]["model"])
    assert model.widths == tuple(info["config"]["adapter_widths"])
    assert model.unet_causal_mode == info["config"]["unet_causal_mode"]
    if model.unet_causal_mode == "frame_ln":
        assert isinstance(model.adapter.down[0][1], cw.FrameLayerNorm)
        assert model.mode_embedding is not None and model.phoneme_ctc_head is not None and model.day_input is not None
    original = bench.train_cli.train_causal_batch

    def check_capacity(m, opt, examples, *a, **kw):
        assert all(len(e["spikes"]) <= m.neural_capacity for e in examples)
        return original(m, opt, examples, *a, **kw)

    monkeypatch.setattr(bench.train_cli, "train_causal_batch", check_capacity)
    result = bench.run(args)
    assert result["provenance"]["neural_capacity"] == 64 and len(result["sessions"]) == 2


@pytest.mark.parametrize("setup_run", ["v2d_t12"], indirect=True)
def test_chronic_overflow_keeps_long_frame_ln_trial(setup_run, monkeypatch):
    argv, _ = setup_run
    args = bench.parser().parse_args(argv + ["--causal-overflow-trim"])
    model, tokenizer = cw.load_causal_model(args.checkpoint_dir, max_source_positions=2560)
    assert model.neural_capacity == 2556
    raw = torch.randn(1600, model.in_channels)
    split = SimpleNamespace(group=SimpleNamespace(name="/val"), days=[2], offsets=[0, len(raw)],
                            spikes=lambda i: raw, reference=lambda i: "Hello")
    captured = []
    evaluate = bench.stream.evaluate_chunk_size
    def stream(*a, **kw):
        captured.append(kw["overflow_max_enc_bins"])
        return evaluate(*a, **kw)
    monkeypatch.setattr(bench.stream, "evaluate_chunk_size", stream)
    settings = dict(final_pad_bins=0, final_flush_pad_ms=0., word_end_margin_ms=0.)
    rows = defaultdict(list)
    bench.score_trials(args, model, tokenizer, split, [0], [], 2, {}, [32000], ["la3"], settings,
                       torch.device("cpu"), None, None, rows, defaultdict(list))
    result, = rows[32000, "la3"]
    assert captured == [2556]
    assert result["dropped_quanta"] == result["overflow_unencoded_bins"] == 0


def test_chronic_overflow_uses_legacy_default_without_capacity(monkeypatch):
    args = bench.parser().parse_args(["--cache", "c", "--checkpoint-dir", "d", "--out", "o",
                                      "--val-only", "--causal-overflow-trim"])
    def full(*a, capacity, **kw):
        assert capacity is None
        return []
    def stream(*a, overflow_max_enc_bins, **kw):
        assert overflow_max_enc_bins == 1488
        return {}, {}, {"la3": []}, {}
    monkeypatch.setattr(bench.train_cli, "predict_full_val", full)
    monkeypatch.setattr(bench.stream, "evaluate_chunk_size", stream)
    settings = dict(final_pad_bins=0, final_flush_pad_ms=0., word_end_margin_ms=0.)
    bench.score_trials(args, object(), None, SimpleNamespace(group=SimpleNamespace(name="/val")), [0], [], 2,
                       {}, [320], ["la3"], settings, torch.device("cpu"), None, None, defaultdict(list),
                       defaultdict(list))


@pytest.mark.parametrize("setup_run", ["v2d_t12"], indirect=True)
@pytest.mark.parametrize("kind", ["causal", "fettuccine"])
def test_streaming_encodes_each_prefix_with_its_own_day(setup_run, monkeypatch, kind):
    argv, _ = setup_run
    directory = bench.parser().parse_args(argv).checkpoint_dir
    if kind == "causal":
        model, tokenizer = cw.load_causal_model(directory)
    else:
        info = fd.read_run_info(directory)
        info["architecture"] = dict(adapter_widths=[16, 12, 12, 12], day_ids=[0, 1], day_input_mode="ortho")
        fd.write_json(directory / "run.json", info)
        model, tokenizer = fd.load_model(directory)
    model.configure("zero_shot", adapt_augment="off")
    model.eval()
    assert model.day_input is not None
    # A known day and an unseen day, tagged in the input to check alignment after regrouping.
    days, lengths = [1, 9], [64, 48]
    split = SimpleNamespace(days=days, offsets=[0, 64, 112], reference=lambda i: "Hello",
                            spikes=lambda i: torch.full((lengths[i], model.in_channels), float(days[i])))
    calls = []
    encode = model.encode
    def checked(xs, *, day_ids, **kw):
        assert day_ids == [int(x[0, 0]) for x in xs]
        calls.append(day_ids)
        return encode(xs, day_ids=day_ids, **kw)
    monkeypatch.setattr(model, "encode", checked)
    options = dict(batch_size=2, max_tokens=2, device=torch.device("cpu"), allow_empty_start=True)
    intervals = {i: [(320, 940)] for i in (0, 1)}
    bench.stream.calibrate_onset_on_train_split(model, kind, tokenizer, split, [0, 1], intervals, 320, **options)
    assert calls == [[1, 9], [1, 9], [1]]
    calls.clear()
    bench.stream.evaluate_chunk_size(model, kind, tokenizer, split, [0, 1], intervals, 320,
                                     policy_names=["append_only"], **options)
    assert calls == [[9, 1], [9, 1], [1], [9], [1]]


def test_repeat_filter_and_expanded_block_pairing(setup_run, monkeypatch):
    argv, _ = setup_run
    args = bench.parser().parse_args(argv + ["--arms", bench.ZERO, bench.ORTHO, "--budgets", "0", "1", "all",
                                             "--eval-later-blocks", "--policies", "la3"])
    with h5py.File(args.cache, "r+") as f:
        for i, ref in enumerate(("Old text", "old TEXT!", "shared words", "cal prompt",
                                 "Brand new text", "Shared words!", "other example", "daily prompt",
                                 "Last novel", "held out")):
            f["train/sentence"][i] = ref
        f["val/sentence"][2] = "  OLD text!"
        f["val/sentence"][3] = "Daily Prompt."
    real_predict = bench.train_cli.predict_full_val

    def predict(*args, **kwargs):
        rows = real_predict(*args, **kwargs)
        for r in rows:
            r["hyp"] = "" if bench.stream.normalize(r["ref"]) == "brand new text" else r["ref"]
        return rows

    monkeypatch.setattr(bench.train_cli, "predict_full_val", predict)
    summary = bench.run(args)
    by_arm = {(s["arm"], s["budget"], s["day"]): s for s in summary["sessions"]}
    assert by_arm[bench.ORTHO, "1", 2]["calibration_ids"] == [3]
    assert by_arm[bench.ORTHO, "1", 2]["later_train_ids"] == [2, 4, 5]
    assert by_arm[bench.ORTHO, "all", 2]["later_train_ids"] == [4, 5]
    assert by_arm[bench.ZERO, "0", 2]["later_train_ids"] == [2, 3, 4, 5]
    rows = bench.read_jsonl(args.out / "rows_ortho_k1_s42_chunk0_offline.jsonl")
    day = {(r["scoring_split"], r["trial_id"]): r for r in rows if r["day"] == 2}
    assert {k for k, r in day.items() if r["novel_text"]} == {("train", 2), ("train", 4)}
    assert day["train", 2]["novel_text"] and not day["val", 2]["novel_text"]
    assert not next(r for r in rows if r["day"] == 3 and r["scoring_split"] == "val")["novel_text"]
    m = next(m for m in summary["per_day"] if (m["arm"], m["budget"], m["day"], m["chunk_ms"], m["scoring_scope"])
             == (bench.ORTHO, "1", 2, 0, "val_plus_later_train"))
    assert m["novel_text_trials"] == 2 and m["novel_text_words"] == 5
    assert m["novel_text_only_wer"] == pytest.approx(3 / 5)
    assert m["all_eval_wer"] == m["wer"] == pytest.approx(3 / 9)
    assert all(m["novel_text_only_wer"] is None for m in summary["pooled"] if m["scoring_scope"] == "val")
    paired = next(m for m in summary["paired_expanded"] if m["arm"] == bench.ORTHO and m["budget"] == "all"
                  and m["baseline_arm"] == bench.ZERO and not m["chunk_ms"])
    assert paired["trials"] == 6  # two val trials plus four train trials on identical support


@pytest.mark.parametrize("accept", [True, False])
def test_zero_label_fit_uses_current_teacher_and_confidence_filter(setup_run, monkeypatch, accept):
    argv, _ = setup_run
    args = bench.parser().parse_args(argv + ["--arms", bench.UNSUP, "--budgets", "0", "--carry-state",
                                             "--policies", "la3", "--save-day-adapters",
                                             "--no-exclude-calibration-repeats"])
    reference = fd.CacheSplit.reference
    greedy = cw.CausalFettuccineWhisper.greedy
    teacher = []

    def no_train_ref(self, i):
        assert self.group.name == "/val", "Pseudo-label adaptation accessed a training transcript"
        return reference(self, i)

    def decode(model, trials, *a, **kw):
        if not getattr(model, "testing_teacher", False):
            return greedy(model, trials, *a, **kw)
        assert not model.training and not torch.is_grad_enabled()
        real = greedy(model, trials, *a, **kw)
        assert len(real) == len(trials)
        teacher.append(model.pre_adapter.skew_raw.detach().clone())
        # Alternate high and low confidence while keeping all decoded words and EOS identical.
        position = len(teacher) % 2
        return [cw.CausalDecode(tokens=[0, 1], mean_logprob=-.02 if accept and position else -1.,
                                complete=True) for _ in trials]

    pseudo = bench.pseudo_labels
    def observe(model, *a, **kw):
        model.testing_teacher = True
        try:
            return pseudo(model, *a, **kw)
        finally:
            model.testing_teacher = False

    read_dataset = h5py.Dataset.__getitem__
    def guard_dataset(dataset, key, *a, **kw):
        assert dataset.name != "/train/sentence", "Label-free replay read the train label dataset"
        return read_dataset(dataset, key, *a, **kw)
    monkeypatch.setattr(h5py.Dataset, "__getitem__", guard_dataset)
    monkeypatch.setattr(fd.CacheSplit, "reference", no_train_ref)
    monkeypatch.setattr(cw.CausalFettuccineWhisper, "greedy", decode)
    monkeypatch.setattr(bench, "pseudo_labels", observe)
    result = bench.run(args)
    assert len(teacher) == 4 and not teacher[0].count_nonzero()
    for session in result["sessions"]:
        assert session["budget"] == "0" and session["calibration_ids"] == []
        assert len(session["unlabeled_ids"]) == 2 and len(session["pseudo_labeled_ids"]) == int(accept)
        assert session["fit"]["steps"] == (2 if accept else 0)
    assert bool(teacher[2].count_nonzero()) == accept
    assert all("novel_text_only_wer" not in m for m in result["pooled"])


@pytest.mark.parametrize("with_aligner", [False, True])
def test_conversational_replay_uses_calibrated_model_and_measured_exposure(setup_run, monkeypatch, with_aligner):
    argv, path = setup_run
    args = bench.parser().parse_args(argv + ["--arms", bench.ORTHO, "--budgets", "1", "--policies", "la3",
                                             "--eval-conversational", "--quiet-tail-quanta", "8",
                                             "--pure-silence-sec", ".96"] +
                                     (["--frozen-aligner-ckpt", str(path)] if with_aligner else []))
    replay = bench.conv.replay
    calls = []
    if with_aligner:
        def annotated(args, aligner, split, pools):
            for day in pools:
                fd.write_json(args.out / f"scoring_intervals_day{day}.json", {})
            return {d: ({i: [(800, 880)] for i in ids}, {}) for d, (_, ids) in pools.items()}
        monkeypatch.setattr(bench, "scoring_alignments", annotated)

    def check(raw, decoder, options, mode, arm, *a, **kw):
        assert decoder.model.pre_adapter.skew_raw.count_nonzero()
        assert not decoder.model.training and not torch.is_grad_enabled()
        assert options.quiet_tail_quanta == 8 and mode == "ctc_gated_decoder" and arm == "rolling_controller"
        calls.append(len(raw))
        return replay(raw, decoder, options, mode, arm, *a, **kw)
    monkeypatch.setattr(bench.conv, "replay", check)
    summary = bench.run(args)
    assert len(calls) == 4
    by_suite = {r["suite"]: r for r in summary["conversational"]}
    assert {r["silence_source"] for r in by_suite.values()} == ({"recorded"} if with_aligner else {"synthetic_zero"})
    silence = by_suite["pure_silence"]
    assert silence["fwpm_sec"] == pytest.approx(1.92)
    raw = bench.read_jsonl(args.out / "conversational_ortho_k1_s42.jsonl")
    false_words = sum(r["committed_false_words"] for r in raw if r["suite"] == "pure_silence")
    assert silence["committed_fwpm"] == pytest.approx(false_words * 60 / 1.92)
    turns = by_suite["uncued_single"]
    assert turns["expected_turns"] == 2 and turns["delivered_turns"] + turns["missed_turns"] - turns["extra_turns"] == 2
    assert turns["delivered_turn_wer"] == pytest.approx(turns["delivered_turn_edits"] / 6)
    args.resume = True
    assert bench.run(args) == summary and len(calls) == 4


def test_cli_defaults_and_validation_lock(setup_run):
    argv, _ = setup_run
    args = bench.parser().parse_args(argv)
    assert bench.arm_lr(args, bench.SHIFT_ORTHO) == bench.arm_lr(args, bench.UNSUP) == 1e-3
    assert bench.arm_lr(args, bench.FULL) == bench.arm_lr(args, bench.PREFIX) == 1e-4
    args.lr = .003
    assert all(bench.arm_lr(args, arm) == .003 for arm in bench.ARMS)
    for flags, msg in [(["--allow-test", "--split", "test"], "validation-only"),
                       (["--eval-later-blocks", "--selection-mode", "random"], "chronological prefix")]:
        with pytest.raises(ValueError, match=msg):
            bench.run(bench.parser().parse_args([a for a in argv if a != "--val-only"] + flags))


def test_pseudo_labels_reject_truncation_wait_empty_and_nonfinite():
    from types import SimpleNamespace
    predictions = [
        cw.CausalDecode([1], -.01, True),
        cw.CausalDecode([1], -.01, False),
        cw.CausalDecode([1], -.01, True, waited=True),
        cw.CausalDecode([], -.01, True),
        cw.CausalDecode([1], float("nan"), True),
        cw.CausalDecode([1], -.9, True),
    ]
    model = SimpleNamespace(eval=lambda: None, neural_capacity=16, greedy=lambda *a, **kw: predictions)
    tokenizer = SimpleNamespace(prefix_tokens=[8], decode=lambda ids, **kw: "hello" if ids else "")
    opts = SimpleNamespace(micro_batch_size=6, max_tokens=4, pseudo_min_confidence=.85)
    labels = bench.pseudo_labels(model, tokenizer, lambda i: torch.zeros(15, 256), list(range(6)),
                                 opts, {"final_pad_bins": 4}, torch.device("cpu"))
    assert labels == {0: "hello"}


def test_t12_all_future_bounds_and_missing_days():
    manifest = dict(past=list(range(16)), dates={str(i): str(i) for i in range(25)})
    assert bench.cohort_days(manifest, "willett_2023_text", "all_future")["all_future"] == list(range(16, 24))
    del manifest["dates"]["20"]
    with pytest.raises(ValueError, match="16 through 23"):
        bench.cohort_days(manifest, "willett_2023_text", "all_future")


@pytest.mark.parametrize("setup_run", ["v2c_t15"], indirect=True)
def test_replay_respects_neural_capacity_with_overflow_trim_disabled(setup_run, monkeypatch):
    argv, _ = setup_run
    args = bench.parser().parse_args(argv + ["--arms", bench.ZERO, "--policies", "la3"])
    encode = cw.CausalFettuccineWhisper.encode
    observed = []

    def bounded(model, trials, **kw):
        sizes = [len(x) for x in trials]
        observed.extend(sizes)
        assert max(sizes) <= model.neural_capacity
        if kw.get("strict_quantum"):
            assert all(size % model.chunk_bins == 0 for size in sizes)
        return encode(model, trials, **kw)

    monkeypatch.setattr(cw.CausalFettuccineWhisper, "encode", bounded)
    summary = bench.run(args)
    assert len(summary["sessions"]) == 2 and max(observed) == 64
