"""CPU regressions for the frozen SIRLOIN diagnostic, including its file-based CLI."""
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import WhisperConfig, WhisperForConditionalGeneration, WhisperTokenizerFast

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import diag_sirloin_v3 as diag


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


REQUIRED = ["--cache", "missing", "--checkpoint-dir", "missing", "--alignments", "missing", "--out", "missing"]


@pytest.mark.parametrize("flags", [[], ["--allow-test"], ["--val-only", "--allow-test"],
                                   ["--val-only", "--split", "test"], ["--val-only", "--split", "train"]])
def test_val_only_cli_lock(flags):
    with pytest.raises(SystemExit):
        diag.parser().parse_args(REQUIRED + flags)


@pytest.mark.parametrize("bad", [dict(val_only=False), dict(allow_test=True), dict(split="test")])
def test_val_only_python_lock_before_opening_files(bad):
    args = diag.parser().parse_args(REQUIRED + ["--val-only"])
    vars(args).update(bad)
    with pytest.raises(ValueError, match="val-only"):
        diag.run(args)


class Letters:
    def decode(self, ids, **kwargs):
        return "".join(chr(95+i) for i in ids)


def test_ctc_prefix_and_terminal_against_exhaustive_paths():
    frames = torch.tensor([[.9995, .0001, .0003, .0001], [.1, .2, .3, .4],
                           [.998, .0001, .0001, .0018], [.2, .1, .4, .3]], dtype=torch.float64)
    scorer = diag.UnnormPrefixBeamScorer(Letters(), frames.log(), .35)
    paths = [(), (2,), (3,), (2, 2), (2, 3)]
    all_probs = []
    for seq in itertools.product(range(4), repeat=4):
        collapsed = tuple(k for k, _ in itertools.groupby(seq) if k)
        all_probs.append((collapsed, math.prod(frames[i, t].item() for i, t in enumerate(seq))))
    for terminal in (False, True):
        expected = []
        for path in paths:
            p = sum(v for seq, v in all_probs if (seq == path if terminal else seq[:len(path)] == path))
            expected.append(.35 * math.log(p))
        assert scorer.score(paths, terminal=terminal) == pytest.approx(expected, abs=1e-6)
    # A feasible repeated letter depends entirely on previously discarded high-blank bins.
    blank = torch.tensor([[0., -90., -50.]]).repeat(3, 1)
    fresh = diag.UnnormPrefixBeamScorer(Letters(), blank)
    assert fresh.score([(2, 2)], terminal=True) == pytest.approx([-60.])
    assert fresh.score([(2, 2, 2)], terminal=True) == [-math.inf]


def test_fast_legacy_matches_production_including_forced_blank():
    generator = torch.Generator().manual_seed(21)
    logits = torch.randn(25, 28, generator=generator)
    logits[::3, 0] = 20.
    lp = logits.log_softmax(-1)
    legacy = diag.cw.PrefixBeamScorer(Letters(), lp, .2, None, 0.)
    fast = diag.UnnormPrefixBeamScorer(Letters(), lp, .2, legacy=True)
    paths = [(), (2,), (2, 2), (2, 3, 2), (4, 4)]
    for terminal in (False, True):
        assert fast.score(paths, terminal=terminal) == pytest.approx(legacy.score(paths, terminal=terminal), abs=2e-5)


def test_running_center_strict_zero_future_influence_and_prior():
    x = torch.randn(83, 7, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    for n0 in (32, 64, 128):
        y = diag.causal_running_center(x, n0)
        for i in (0, 1, 15, 16, 31, 64, 81):
            z = x.clone()
            z[i+1:] += 1e8
            assert (y[:i+1] - diag.causal_running_center(z, n0)[:i+1]).abs().max().item() == 0.
            torch.testing.assert_close(y[i], x[i] - x[:i+1].sum(0)/(n0+i+1))


@pytest.mark.parametrize("length", (1, 15, 16, 17, 33))
def test_fresh_composite_selects_exact_unpadded_phase_and_preserves_shape(length):
    x = torch.arange(2*length*3).reshape(2, length, 3)
    composite = torch.full_like(x, -1)
    for s in range(16):
        padded = torch.nn.functional.pad(x, (0, 0, s, 0))
        artifact = (torch.arange(length + s) % 16).view(1, -1, 1)
        shifted = (padded * 16 + artifact)[:, s:]
        diag.copy_fresh_phase(composite, shifted, s)
    assert composite.shape == x.shape
    assert torch.equal(composite, x * 16)


def test_oracle_excludes_capped_live_paths_and_scores_terminals():
    def short(paths):
        return [(-3. if not p else -2., [(2, -.01), (3, -.1), (4, -.2)]) for p in paths]
    best, finished = diag.beam_search(short, diag.Setting(8, .2, 0., "legacy"), None, 2)
    assert len(best.path) == 2
    assert all(len(c.path) < 2 for c in finished)
    assert len({c.path for c in finished}) == len(finished) == 4
    assert sorted([c.rank for c in finished], reverse=True) == [c.rank for c in finished]


def test_fold_split_is_within_day_and_precedes_length_sorting():
    split = SimpleNamespace(days=[1, 1, 1, 0, 0, 1, 41, 0, 41])
    assert diag.within_day_folds(split) == list("ABAABBAAB")


@pytest.fixture
def diagnostic_files(tmp_path):
    # All inputs are local. Deliberately omit /test entirely.
    days = [37, 39, 41, 41, 43]
    dates = {37: [2025, 1, 1], 39: [2025, 1, 2], 41: [2025, 1, 3], 43: [2025, 1, 4]}
    sentences = ["a cat", "a", "cat", "a", "cat"]
    lengths = np.array([19, 22, 20, 24, 21])
    n = len(days)
    cache = tmp_path / "cache.h5"
    sidecar = {}
    rng = np.random.default_rng(701)
    with h5py.File(cache, "w") as f:
        f.attrs["dataset"] = "brandman_2024_text"
        for name in ("train", "val"):
            g = f.create_group(name)
            g["day_idx"] = days
            g["day"] = [json.dumps(dates[d]) for d in days]
            g["block"] = [3 if name == "val" else 1] * n
            g["spikes"] = rng.normal(size=(lengths.sum(), 128)).astype("f")
            g["offsets"] = np.r_[0, lengths.cumsum()]
            g["sentence"] = sentences
            for field, value in dict(trial_ids=np.arange(n), days=days, n_bins=lengths, sentences=sentences,
                                     word_intervals_offsets=np.zeros(n+1, dtype=int),
                                     word_intervals_ms=np.empty((0, 2), dtype=int),
                                     word_intervals_valid=[False]*n).items():
                sidecar[f"{name}/{field}"] = value
        manifest = diag.fd.manifest(diag.fd.CacheSplit(f, "train"), diag.fd.CacheSplit(f, "val"), all_days=True)
    alignment = tmp_path / "align.npz"
    np.savez(alignment, **sidecar)
    align_sha = hashlib.sha256(alignment.read_bytes()).hexdigest()
    alignment.with_suffix(".json").write_text(json.dumps(dict(
        scope="past_only_from_scratch", init="none", pretrain_max_day=max(days),
        npz_sha256=align_sha, ctc_checkpoint_sha256="1"*64, manifest=manifest)))

    directory = tmp_path / "student"
    backbone_dir = directory / "backbone"
    backbone_dir.mkdir(parents=True)
    vocab = {t: i for i, t in enumerate(("a", "cat", "b", "c", "d", "e", "f", "g",
                                         "<|endoftext|>", "<|startoftranscript|>", "<|notimestamps|>"))}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = WhisperTokenizerFast(tokenizer_object=backend, bos_token="<|startoftranscript|>",
                                    eos_token="<|endoftext|>", pad_token="<|endoftext|>", unk_token="<|endoftext|>")
    tokenizer.save_pretrained(backbone_dir)
    with torch.random.fork_rng():
        torch.manual_seed(5)
        cfg = WhisperConfig(vocab_size=len(vocab), num_mel_bins=16, d_model=16, encoder_layers=1, decoder_layers=1,
                            encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32, decoder_ffn_dim=32,
                            eos_token_id=8, pad_token_id=8, decoder_start_token_id=9, bos_token_id=9,
                            max_source_positions=64, max_target_positions=16)
        backbone = WhisperForConditionalGeneration(cfg)
        backbone.generation_config.suppress_tokens = []
        backbone.generation_config.begin_suppress_tokens = []
        backbone.save_pretrained(backbone_dir)
        config = dict(prefix_sink_bins=4, unet_causal_mode="frame_ln", aux_phoneme_ctc_weight=.1,
                      dual_mask_bidir_prob=.05, day_input_mode="shift_scale_ortho", lora_targets="attn_cross_kv")
        model = diag.cw.CausalFettuccineWhisper(backbone, (16, 8, 8, 8), in_channels=128,
                                               day_ids=manifest["past"], **config)
        student = diag.cw.learned_state(model)
    state = {k: v + .1 if k.endswith("bias") else v for k, v in student.items() if k.startswith("day_input.")}
    teacher = tmp_path / "teacher.pt"
    torch.save(dict(model=state, manifest=manifest), teacher)
    config["teacher_sha256"] = hashlib.sha256(teacher.read_bytes()).hexdigest()
    torch.save(dict(model=student, config=config, manifest=manifest), directory / "BEST.pt")
    info = dict(model_kind="causal_fettuccine_whisper", dataset="brandman_2024_text", in_channels=128,
                lookahead_bins=0, widths=[16, 8, 8, 8], config=config, manifest=manifest, alignments_sha256=align_sha)
    (directory / "run.json").write_text(json.dumps(info))
    return diag.parser().parse_args(["--val-only", "--cache", str(cache), "--checkpoint-dir", str(directory),
                                     "--alignments", str(alignment), "--teacher-ckpt", str(teacher),
                                     "--out", str(tmp_path/"report"), "--device", "cpu", "--batch-size", "4",
                                     "--max-tokens", "4", "--nbest-char-ctc-weight", ".1", "--phoneme-ctc-weight", ".2"])


def test_day_graft_isolated_exactly_selected_maps(diagnostic_files):
    args = diagnostic_files
    model, _ = diag.cw.load_causal_model(args.checkpoint_dir)
    state = diag.fd.load_checkpoint(args.teacher_ckpt)[0]["model"]
    graft = diag.graft_day_maps(model, state, {39, 41, 43})
    assert graft.whisper is model.whisper
    for name, param in model.day_input.named_parameters():
        other = graft.day_input.get_parameter(name)
        assert param.data_ptr() != other.data_ptr()
        assert torch.equal(other, state["day_input."+name] if ".37." not in name else param)
        if name.endswith("bias") and ".37." not in name:
            assert not torch.equal(other, param)
    with pytest.raises(ValueError, match="missing teacher map"):
        diag.graft_day_maps(model, {}, {41})


def test_all_suites_cpu_from_local_checkpoint_and_cache(diagnostic_files, monkeypatch):
    args = diagnostic_files
    # Avoid requiring external CMU dictionaries in a unit test. The actual
    # phoneme head, CTC DP, terminal rerank and edit metrics run normally.
    monkeypatch.setattr(diag.fd, "phoneme_ctc_encoder", lambda: lambda text: [2]*len(text.split())+[1])
    report = diag.run(args)
    assert json.loads((args.out / "summary.json").read_text()) == report
    rows = [json.loads(line) for line in (args.out / "trials.jsonl").read_text().splitlines()]
    assert [r["fold"] for r in rows] == ["A", "A", "A", "B", "A"]
    assert report["trials"] == 5
    assert report["lookahead_bins"] == 0 and report["final_flush_pad_ms"] == 480
    grid = report["d1_decode"]["settings"]
    assert set(g.key for g in diag.GRID).issubset(grid) and len(grid) == 120
    cv = report["d1_decode"]["cross_validation"]
    assert cv["val-A_to_val-B"]["held_out"]["trials"] == 1
    assert cv["val-B_to_val-A"]["held_out"]["trials"] == 4
    assert cv["pooled_held_out"]["trials"] == 5
    for row in rows:
        assert row["decode"][diag.BASE.key]["hyp"] == row["arms"]["baseline_causal"]["b3"]
        nbest = row["decode"]["b8_lp0.2_ctc0_legacy"]
        assert len(nbest["nbest"]) == 8
        assert nbest["oracle_edits"] == min(diag.word_errors(row["ref"], h)[0] for h in nbest["nbest"])
        other = row["arms"]["teacher_day_input_graft_39_41_43"]
        expected = row["arms"]["teacher_day_input_graft_all" if row["day"] in diag.GRAFT_DAYS else "baseline_causal"]
        assert other["nll_sum"] == pytest.approx(expected["nll_sum"], abs=1e-5)
    arms = report["d2_bidir_day41"]
    assert len(arms) == 7
    for arm in arms.values():
        for beam in ("b1", "b3"):
            day = arm[beam]["day_41"]
            assert day["trials"] == 2 and day["words"] == 2 and day["teacher_forced_nll"] > 0
            assert day["phoneme_ctc_per"] >= 0 and day["char_ctc_cer"] >= 0
    phase = report["d3_phase_stretch"]
    assert phase["arms"]["stretch_1.25"]["b1"]["val"]["trials"] == 4
    assert phase["arms"]["stretch_0.67"]["b1"]["val"]["trials"] == 1
    for beam in ("b1", "b3"):
        assert phase["arms"]["fresh_composite"][beam]["short_word_days"]["trials"] == 4
        stats = phase["across_16_shifts"]["val"][beam]
        assert 0 <= stats["word_flip_rate"] <= 1 and stats["mean_within_trial_nll_variance"] > 0


def test_paired_counts_insertions_and_out_of_fold_selection():
    base = diag.BASE.key
    oracle = diag.Setting(8, .2, 0., "legacy").key
    metrics = dict(nll_sum=1., target_tokens=2, char_ctc_edits=1, char_ctc_units=2,
                   phoneme_ctc_edits=1, phoneme_ctc_units=4)
    rows = []
    for fold, control, contender in (("A", "blue", "red"), ("B", "red", "blue blue")):
        rows.append(dict(ref="red", fold=fold, arms={"baseline_causal": dict(**metrics, b3=control)},
                         decode={base: {"hyp": control}, "contender": {"hyp": contender},
                                 oracle: dict(hyp="blue", nbest=["blue", "red"], oracle_edits=0)}))
    report = diag.decode_report(rows)
    cv = report["cross_validation"]
    assert cv["val-A_to_val-B"]["setting"] == "contender"
    assert cv["val-B_to_val-A"]["setting"] == base
    assert cv["pooled_held_out"]["wer"] == 1.5
    paired = report["settings"]["contender"]["val"]["mcnemar"]
    assert paired == dict(baseline_wrong_arm_right=1, baseline_right_arm_wrong=1, exact_p=1.,
                          baseline_insertions=0, arm_insertions=1)
    assert report["top8_oracle"]["wer"] == 0.


def test_all_shifts_flip_counts_reference_words_and_within_trial_nll_variance():
    arms = {}
    for s in range(16):
        arms[f"phase_{s}" if s else "baseline_causal"] = dict(
            b1="a cat" if s % 2 else "big cat", b3="big cat", nll_sum=2. if s % 2 else 6., target_tokens=2)
    report = diag.phase_report([dict(day=41, fold="A", ref="big cat", arms=arms)])
    assert report["val"]["b1"]["word_flip_rate"] == .5
    assert report["day_41"]["b3"]["ref_words_ever_changed_correctness"] == 0
    assert report["short_word_days"]["b1"]["mean_within_trial_nll_variance"] == 1.


@torch.inference_mode()
def test_nll_ctc_and_shared_decoder_prefixes_match_direct_model(diagnostic_files):
    args = diagnostic_files
    model, tok = diag.cw.load_causal_model(args.checkpoint_dir, max_source_positions=2560)
    diag.cw.restore(model, diag.fd.load_checkpoint(args.checkpoint_dir / "BEST.pt")[0]["model"])
    model.configure("zero_shot", adapt_augment="off")
    model.eval()
    with h5py.File(args.cache, "r") as f:
        val = diag.fd.CacheSplit(f, "val")
        ids = [1, 2]
        xs = diag.flush([val.spikes(i) for i in ids], model.neural_capacity)
        refs = [val.reference(i) for i in ids]
        enc = diag.vector_encode(model, xs, [int(val.days[i]) for i in ids])
    phones = lambda text: [4] * len(text.split()) + [1]
    rows = diag.evidence(model, tok, enc, refs, phones)
    for j, (metrics, _, _) in enumerate(rows):
        n = len(xs[j])
        h = enc.last_hidden_state[j:j+1, :n+4]
        one = type(enc)(last_hidden_state=h)
        seq = tok(refs[j], add_special_tokens=False).input_ids + [tok.eos_token_id]
        ids = torch.tensor([tok.prefix_tokens + seq[:-1]])
        actual = model.whisper(encoder_outputs=one, decoder_input_ids=ids, use_cache=False).logits[0, -len(seq):]
        ce = -actual.log_softmax(-1).gather(1, torch.tensor(seq)[:, None]).sum().item()
        assert metrics["nll_sum"] == pytest.approx(ce, abs=2e-5)
        for prefix, source, head, target in (
            ("char", h[0, 4:], model.ctc_head, diag.cw.encode_ctc_text(refs[j])),
            ("phoneme", enc.adapter_out[j, :n], model.phoneme_ctc_head, phones(refs[j])),
        ):
            prediction = [k for k, _ in itertools.groupby(head(source).argmax(-1).tolist()) if k]
            assert metrics[prefix+"_ctc_edits"] == diag.editdistance.eval(target, prediction)
            assert metrics[prefix+"_ctc_units"] == len(target)

        shortlist = diag.DecoderShortlist(model, tok, h, max_beam=8)
        for path, (eos, candidates) in zip([(0, 1), (2, 3)], shortlist([(0, 1), (2, 3)]), strict=True):
            token_ids = torch.tensor([tok.prefix_tokens + list(path)])
            lp = model.whisper(encoder_outputs=one, decoder_input_ids=token_ids, use_cache=False).logits[0, -1].log_softmax(-1)
            assert eos == pytest.approx(lp[tok.eos_token_id].item(), abs=2e-5)
            assert all(v == pytest.approx(lp[t].item(), abs=2e-5) for t, v in candidates)


def test_d1_alone_preencodes_each_trial_once(diagnostic_files, monkeypatch):
    args = diagnostic_files
    args.suites = "d1_decode"
    args.teacher_ckpt = None
    calls = []
    original = diag.vector_encode

    def counted(model, xs, days, **kwargs):
        calls.extend((day, len(x)) for day, x in zip(days, xs, strict=True))
        return original(model, xs, days, **kwargs)

    monkeypatch.setattr(diag, "vector_encode", counted)
    monkeypatch.setattr(diag.fd, "phoneme_ctc_encoder", lambda: lambda text: [2, 1])
    report = diag.run(args)
    assert sorted(calls) == sorted(zip([37, 39, 41, 41, 43], [43, 46, 44, 48, 45], strict=True))
    assert report["teacher_sha256"] is None and "d2_bidir_day41" not in report
    assert report["d1_decode"]["baseline_disagreements_with_native_beam3"] == 0
