"""CPU regressions for candidate generation, exact sequence scoring, selection and restart."""
from collections import Counter
import json
from pathlib import Path
import shutil
import sys

import pytest
import torch
from torch.nn import functional as F

pytest.importorskip("transformers")
from tokenizers import AddedToken
from transformers.modeling_outputs import BaseModelOutput

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import eval_causal_streaming as replay
import train_sirloin_mwer as cli
from bit_experiments import causal_fettuccine_whisper as cw
from bit_experiments import coreml_ane_v2d as ane
from bit_experiments import fettuccine_data as fd
from bit_experiments import fettuccine_whisper as fw
from test_causal_fettuccine_train import make_tiny_whisper
from test_paper1_training_speedups import _make_variable_length_cache_and_alignments


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture
def fixture(tmp_path):
    torch.manual_seed(123)
    cache, align = _make_variable_length_cache_and_alignments(tmp_path, in_channels=128, n_train=4, all_days=True)
    parent = tmp_path / "parent"
    backbone_dir = parent / "backbone"
    backbone, tok = make_tiny_whisper(backbone_dir)
    # Register the tiny whole-word fixture tokens explicitly across HF 4/5 tokenizers.
    tok.add_tokens([AddedToken(s, normalized=False) for s in
                    ("Hello", " world", " today", "Good", " morning", " now", "hello", "good")])
    # Like real Whisper, every lexical ID must lie below EOS.
    tok.add_special_tokens(dict(eos_token="<|eos|>", pad_token="<|eos|>"))
    for cfg in (backbone.config, backbone.generation_config):
        cfg.eos_token_id = cfg.pad_token_id = tok.eos_token_id
    backbone.save_pretrained(backbone_dir)
    tok.save_pretrained(backbone_dir)
    meta = json.loads(align.with_suffix(".json").read_text())
    config = dict(adapter_widths=[16, 8, 8, 8], unet_causal_mode="frame_ln", prefix_sink_bins=4,
                  unfreeze_encoder_ln=True, lora_rank=2, lora_targets="attn_cross_kv",
                  day_input_mode="shift_scale_ortho")
    info = dict(config=config, manifest=meta["manifest"], dataset="brandman_2024_text", in_channels=128,
                model_kind="causal_fettuccine_whisper", chunk_bins=16, lookahead_bins=0, stop_mode="nocaptions",
                wait_token_id=3, max_source_positions=132, causal_unet=True, alignments_sha256=meta["npz_sha256"],
                settings=dict(final_flush_pad_ms=80.))
    fd.write_json(parent / "run.json", info)
    model, _ = cw.load_causal_model(parent)
    with torch.no_grad():
        for n, p in cw.learned_parameters(model):
            if n.endswith(".b.weight"):
                p.normal_(0., .01)
    fd.save_checkpoint(parent / "BEST.pt", dict(model=cw.learned_state(model), config=config, manifest=meta["manifest"]))
    options = ["--cache", str(cache), "--alignments", str(align), "--init-from-ckpt", str(parent / "BEST.pt"),
               "--out", str(tmp_path / "mwer"), "--all-days", "--val-only", "--device", "cpu",
               "--epochs", "2", "--eval-every", "1", "--max-tokens", "5", "--batch-size", "2"]
    return parent, options


def test_mwer_moves_probability_from_wrong_to_reference():
    scores = torch.tensor([-4., -1.], requires_grad=True)
    p = cli.Pool([[5, 0], [8, 0]], [0, 2], ref_words=3)
    mwer, _, active = cli.discriminative_loss(scores, [p], .8, 2., .5)
    expected = ((scores / .8).softmax(0) * torch.tensor([-1., 1.]) / 3).sum()
    torch.testing.assert_close(mwer, expected)
    mwer.backward()
    assert scores.grad[0] < 0 < scores.grad[1] and active == 1.
    assert (-scores.grad + scores).softmax(0)[0] > scores.softmax(0)[0]


def test_simpo_uses_hardest_length_normalized_wrong_ignoring_other_correct_paths():
    p = cli.Pool([[4, 5, 0], [7, 0], [7, 8, 9, 0], [11, 0]], [0, 2, 1, 0], 2)
    scores = torch.tensor([-4., -2., -3., -.01], requires_grad=True)
    _, loss, _ = cli.discriminative_loss(scores, [p], 1., 2., .5)
    torch.testing.assert_close(loss, -F.logsigmoid(2. * (scores[0] / 3 - scores[2] / 4) - .5))
    loss.backward()
    assert scores.grad[0] < 0 < scores.grad[2] and scores.grad[[1, 3]].eq(0).all()


@pytest.mark.parametrize("all_zero", [True, False])
def test_no_confusions_contribute_differentiable_zero(all_zero):
    p = cli.Pool([[1, 0], [2, 0]], [0, 0], 0)
    q = cli.Pool([[3, 0], [5, 0]], [0, 0 if all_zero else 1], 0)
    scores = torch.zeros(4, requires_grad=True)
    mwer, simpo, fraction = cli.discriminative_loss(scores, [p, q], 1., 2., .5)
    (mwer + simpo).backward()
    assert fraction == (0. if all_zero else .5) and torch.isfinite(scores.grad).all()
    assert scores.grad[:2].eq(0).all()
    if all_zero:
        assert scores.grad.eq(0).all() and mwer == simpo == 0


@pytest.mark.parametrize("flags", [[], ["--allow-test"], ["--val-only", "--split", "test"],
                                    ["--val-only", "--kd-hidden-weight", ".1"],
                                    ["--val-only", "--kd-dec-hidden-weight", ".1"]])
def test_lock_and_no_hidden_distillation_options(flags):
    with pytest.raises(SystemExit):
        cli.parser().parse_args(["--cache", "unused", "--out", "unused", "--alignments", "unused",
                                 "--init-from-ckpt", "unused", *flags])


def test_dedup_and_exact_batched_scores_with_ragged_padding(fixture):
    parent, _ = fixture
    model, tokenizer = cw.load_causal_model(parent)
    model.eval()
    eos = tokenizer.eos_token_id
    y = [4, 5, eos]
    pool = cli.candidate_pool(tokenizer, "Hello world", y, [[7, eos], y, [7, eos], [eos], [4, eos]])
    assert pool.tokens == [y, [7, eos], [eos], [4, eos]]
    assert pool.edits == [0, 2, 2, 1] and pool.ref_words == 2
    pool2 = cli.candidate_pool(tokenizer, "Good", [7, eos], [[4, eos]])
    enc = model.encode([torch.randn(27, 128), torch.randn(59, 128)], day_ids=[0, 1])
    prompt = tokenizer.prefix_tokens
    scores, nll, ref_logits = cli.score_pools(model, enc, prompt, [pool, pool2], True)
    slow, reference_nll = [], []
    for i, p in enumerate([pool, pool2]):
        for j, target in enumerate(p.tokens):
            cropped = BaseModelOutput(last_hidden_state=enc.last_hidden_state[i:i+1, :enc.valid_lengths_cpu[i]])
            ids = torch.tensor([prompt + target[:-1]])
            logits = model.whisper(encoder_outputs=cropped, decoder_input_ids=ids, use_cache=False).logits
            step = F.cross_entropy(logits[0, len(prompt)-1:], torch.tensor(target), reduction="none")
            slow.append(-step.sum())
            if j == 0:
                reference_nll.extend(step)
    torch.testing.assert_close(scores, torch.stack(slow))
    torch.testing.assert_close(nll, torch.stack(reference_nll))
    assert ref_logits.shape == (5, model.whisper.config.vocab_size)
    scores.sum().backward()
    assert model.whisper.model.encoder.layers[0].self_attn.v_proj.b.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("temperature", [0., .8])
def test_hf_rollout_is_batched_masked_cached_and_finished(fixture, monkeypatch, temperature):
    parent, _ = fixture
    model, tok = cw.load_causal_model(parent)
    model.eval()
    xs = [torch.randn(17, 128), torch.randn(43, 128)]
    enc = model.encode(xs, day_ids=[0, 1])
    seen = []
    orig = cli.GenerationMixin.generate

    def spy(net, **kw):
        opts = kw["generation_config"]
        seen.append((opts.num_beams, opts.num_return_sequences, opts.use_cache, opts.return_dict_in_generate))
        assert not torch.is_grad_enabled()
        assert kw["attention_mask"].sum(-1).tolist() == enc.valid_lengths_cpu
        return orig(net, **kw)

    monkeypatch.setattr(cli.GenerationMixin, "generate", spy)
    torch.manual_seed(145)
    batch = cli.generate_candidates(model, enc, tok.prefix_tokens, 4, 6, temperature)
    assert enc.last_hidden_state.shape[0] == 2 and seen == [(4, 4, True, False)]
    assert all(len(ys) == 4 for ys in batch)
    assert all(y[-1] == tok.eos_token_id and tok.eos_token_id not in y[:-1] for ys in batch for y in ys)
    enc.last_hidden_state = enc.last_hidden_state.clone()
    enc.last_hidden_state[0, enc.valid_lengths_cpu[0]:] = 1234.
    torch.manual_seed(145)
    assert cli.generate_candidates(model, enc, tok.prefix_tokens, 4, 6, temperature) == batch


def test_frequency_rates_and_within_day_folds():
    rows = [dict(trial_id=2, day=41, ref="x cat", hyp="insert x bad"),
            dict(trial_id=3, day=13, ref="cat", hyp="cat"),
            dict(trial_id=0, day=41, ref="new cat", hyp="cat")]
    metrics = cli.summarize_decodes(rows, Counter(cat=5, x=1))
    assert metrics["unseen_0"] == dict(edits=1, words=1, wer=1.)
    assert metrics["rare_lt5"] == dict(edits=1, words=2, wer=.5)
    assert metrics["overall"]["wer"] == 3/5
    assert metrics["val-A"]["wer"] == 1/3 and metrics["val-B"]["wer"] == 1.
    assert metrics["day_41"]["wer"] == 3/4
    assert cli.summarize_decodes([], Counter())["day_41"]["wer"] is None


def test_ce_boost_is_per_rare_word_and_never_on_eos(fixture):
    parent, _ = fixture
    tokenizer = fd.load_tokenizer(parent / "backbone")
    target = fd.tokenize(["Hello world"], tokenizer)[0]
    assert cli.ce_token_weights(tokenizer, target, Counter(hello=5, world=4), 2.) == [1., 3., 1.]


@pytest.mark.parametrize("scope", cli.SCOPES)
def test_all_train_scopes_are_loadable_and_day_freeze_is_explicit(fixture, scope):
    parent, options = fixture
    args = cli.parser().parse_args([*options, "--train-scope", scope, "--epochs", "1", "--eval-every", "1"])
    summary = cli.run(args)
    model, _ = cw.load_causal_model(args.out)
    before = fd.load_checkpoint(parent / "BEST.pt")[0]["model"]
    best = fd.load_checkpoint(args.out / "BEST.pt")[0]["model"]
    cw.restore(model, best)
    cli.configure_optimizer(model, args)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    changed = {n for n in before if not torch.equal(before[n], best[n])}
    assert summary["trainable_params"] > 0 and changed and changed <= trainable
    assert not any(n.startswith("day_input.") for n in trainable)
    assert all(n.endswith((".a.weight", ".b.weight")) for n in trainable if ".decoder." in n)
    assert any(n.startswith("adapter.") for n in trainable) == (scope == "adapter_and_lora")
    if scope == "decoder_cross_only":
        assert all(".decoder." in n and ".encoder_attn." in n for n in trainable)
    if scope == "full_lora_expanded":
        assert any("fc1.b" in n for n in best.keys() - before.keys())
        assert any(".encoder_attn.q_proj.b" in n for n in best.keys() - before.keys())
    args.lr_day = 1.e-7
    opt = cli.configure_optimizer(model, args)
    assert opt.param_groups[-1]["lr"] == args.lr_day
    assert all(p.requires_grad for p in model.day_input.parameters())


def test_two_epochs_ema_resume_replay_and_output_only_teacher(fixture, tmp_path, monkeypatch):
    parent, options = fixture
    source = parent / "backbone"
    # A different-width offline teacher with the same tokenizer exercises output-only distillation.
    teacher_dir = tmp_path / "teacher"
    bb, tok = make_tiny_whisper(teacher_dir / "backbone")
    tok = fd.load_tokenizer(source)
    tok.save_pretrained(teacher_dir / "backbone")
    bb.config.d_model, bb.config.eos_token_id, bb.config.pad_token_id = 24, tok.eos_token_id, tok.pad_token_id
    bb = type(bb)(bb.config)
    bb.save_pretrained(teacher_dir / "backbone")
    teacher = fw.FettuccineWhisper(bb, widths=[16, 8, 8, 8], in_channels=128)
    manifest = json.loads((parent / "run.json").read_text())["manifest"]
    fd.save_checkpoint(teacher_dir / "BEST.pt", dict(model=fd.learned_state(teacher), in_channels=128,
                                                     architecture=dict(widths=[16, 8, 8, 8]), manifest=manifest))
    options += ["--teacher-ckpt", str(teacher_dir / "BEST.pt"), "--rare-word-boost", "1.",
                "--ilme-reg-weight", ".1", "--ema-decay", ".6"]
    seen = []
    original_encode = cw.CausalFettuccineWhisper.encode

    def spy(self, trials, **kw):
        seen.append((torch.is_grad_enabled(), self.training, self.augment.training, self.whisper.model.encoder.training,
                     self.training_lookahead_bins, self.lookahead_bins, self.day_input.training,
                     self.augment.white_noise_sd, self.day_input.identity_dropout))
        return original_encode(self, trials, **kw)

    monkeypatch.setattr(cw.CausalFettuccineWhisper, "encode", spy)
    args = cli.parser().parse_args(options)
    result = cli.run(args)
    grad = [r for r in seen if r[0]]
    rollouts = [r for r in seen if r[2]]
    assert len(grad) == len(rollouts) == 4  # exactly one clean encode and one proposal encode per batch
    assert all(not r[1] and not r[2] and not r[3] for r in grad)
    assert all(not r[0] and r[3] and r[6] and r[7:] == (.65, .15) for r in rollouts)
    assert all(r[4:6] == (0, 0) for r in seen)
    state = fd.load_checkpoint(args.out / "LAST.pt")[0]
    for row in state["history"]:
        assert 0. < row["active_confusion_frac"] <= 1. and 1. < row["candidates_per_trial"] <= 5.
        assert 0 <= row["active_uncapped_confusion_frac"] <= row["active_confusion_frac"]
        assert 0 <= row["rollout_at_token_limit_frac"] <= 1
        assert min(row[k] for k in ("ctc_loss", "ce_loss", "kd_logit_loss", "ilme_loss")) > 0.
        assert row["val"]["teacher_forced_nll"] > 0.
        assert row["val"]["beam_3"]["val-A"]["trials"] == row["val"]["beam_1"]["val-B"]["trials"] == 2
    assert any(not torch.equal(v, state["ema_state"][k]) for k, v in state["model"].items())
    assert result == json.loads((args.out / "summary.json").read_text())
    assert [json.loads(line) for line in (args.out / "log.jsonl").read_text().splitlines()] == state["history"]
    # Reproduce the uninterrupted trajectory after an epoch-boundary restart.
    restarted = cli.parser().parse_args([*options, "--out", str(tmp_path / "restart"), "--epochs", "1"])
    cli.run(restarted)
    first = fd.load_checkpoint(restarted.out / "LAST.pt")[0]
    first_best = fd.load_checkpoint(restarted.out / "BEST.pt")[0]["model"]
    assert all(torch.equal(v, first_best[k]) for k, v in first["ema_state"].items())
    restarted.epochs, restarted.resume = 2, True
    assert cli.run(restarted) == result
    resumed = fd.load_checkpoint(restarted.out / "LAST.pt")[0]
    assert state["history"] == resumed["history"]
    assert all(torch.equal(v, resumed["model"][k]) for k, v in state["model"].items())
    assert all(torch.equal(v, resumed["ema_state"][k]) for k, v in state["ema_state"].items())
    model, tok = cw.load_causal_model(restarted.out)
    best = fd.load_checkpoint(restarted.out / "BEST.pt")[0]
    assert best["config"] == fd.read_run_info(restarted.out)["config"]
    assert best["manifest"] == manifest
    cw.restore(model, best["model"])
    model.configure("zero_shot", "off")
    model.eval()
    enc = model.encode([torch.randn(32, 128)], day_ids=[0])
    assert len(model.streaming_greedy(enc, tok.prefix_tokens, [[]], 3).tokens) == 1
    funcs = ane.build_functions(model, "baseline_rank3", "matmul4d", pass2_bins=32, prefill_len=2, cache_size=8)
    assert "causal_step" in funcs
    report = replay.run(replay.parser().parse_args([
        "--cache", str(args.cache), "--alignments", str(args.alignments), "--checkpoint-dir", str(restarted.out),
        "--out", str(tmp_path / "replay"), "--val-only", "--all-days", "--device", "cpu", "--policies", "la3",
        "--max-trials", "2", "--max-tokens", "4", "--chunk-ms", "320", "--batch-size", "2",
    ]))
    assert "la3" in report["chunks"]["320"]["policies"]
    assert cli.run(restarted) == result
    restarted.simpo_beta = 9.
    with pytest.raises(ValueError, match="identity mismatch"):
        cli.run(restarted)


def test_frozen_causal_teacher_matches_parent_on_clean_flushed_view(fixture):
    parent, options = fixture
    args = cli.parser().parse_args([*options, "--teacher-ckpt", str(parent / "BEST.pt"),
                                    "--epochs", "1", "--batch-size", "4"])
    cli.run(args)
    row = json.loads((args.out / "log.jsonl").read_text())
    assert row["steps"] == 1 and abs(row["kd_logit_loss"]) < 1.e-6


def test_rollout_perturbs_only_proposals_even_without_model_dropout(fixture, monkeypatch):
    _, options = fixture
    args = cli.parser().parse_args([*options, "--epochs", "1", "--batch-size", "3",
                                    "--rollout-dropout-mode", "eval", "--word-warp-prob", "1"])
    observed = []
    original = cw.CausalFettuccineWhisper.encode

    def inspect(self, xs, **kwargs):
        if self.augment.training or torch.is_grad_enabled():
            observed.append((self.augment.training, self.adapter.training, self.whisper.model.encoder.training,
                             self.day_input.training, kwargs["day_ids"], [x.clone() for x in xs]))
        return original(self, xs, **kwargs)

    monkeypatch.setattr(cw.CausalFettuccineWhisper, "encode", inspect)
    cli.run(args)
    assert len(observed) == 4
    for proposal, scoring in zip(observed[::2], observed[1::2], strict=True):
        assert proposal[:4] == (True, False, False, False)
        assert scoring[:4] == (False, False, False, False)
        assert proposal[4] == scoring[4]
        assert all(not torch.equal(x, y) for x, y in zip(proposal[5], scoring[5], strict=True))


def test_background_regularizer_uses_only_aligned_preonset_neural_frames(fixture):
    parent, _ = fixture
    model, tok = cw.load_causal_model(parent)
    model.eval()
    sink = model.prefix_sink_bins
    h = torch.randn(2, 16, model.whisper.config.d_model, requires_grad=True)
    targets = fd.tokenize(["Hello world", "Good"], tok)
    loss = cli.background_prior_loss(model, BaseModelOutput(last_hidden_state=h), targets, tok.prefix_tokens, [3, 0])
    loss.backward()
    assert loss > 0 and h.grad[0, sink:sink + 3].abs().sum() > 0
    assert not h.grad[1].any() and not h.grad[0, :sink].any() and not h.grad[0, sink + 3:].any()
    zero = cli.background_prior_loss(model, BaseModelOutput(last_hidden_state=h), targets, tok.prefix_tokens, [0, 0])
    assert zero == 0 and torch.autograd.grad(zero, h)[0].eq(0).all()


def test_manifest_and_alignment_guards(fixture):
    parent, options = fixture
    args = cli.parser().parse_args(options)
    state = fd.load_checkpoint(parent / "BEST.pt")[0]
    state["manifest"]["train_index_sha256"] = "0" * 64
    fd.save_checkpoint(parent / "altered.pt", state)
    args.init_from_ckpt = parent / "altered.pt"
    with pytest.raises(ValueError, match="verified historical days"):
        cli.run(args)
    args.init_from_ckpt = parent / "BEST.pt"
    with args.alignments.open("ab") as f:
        f.write(b"invalidates verified alignment digest")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        cli.run(args)
    assert not args.out.exists()


def test_local_rclone_fresh_directory_restores_ema_and_best(fixture, tmp_path):
    binary = shutil.which("rclone")
    if not binary:
        pytest.skip("Local rclone binary unavailable")
    _, options = fixture
    remote = tmp_path / "local-remote"
    remote.mkdir()
    args = cli.parser().parse_args([*options, "--epochs", "1", "--rclone-bin", binary, "--rclone-dest", str(remote)])
    initial = cli.run(args)
    assert (remote / "summary.json").read_bytes() == (args.out / "summary.json").read_bytes()
    assert (remote / "BEST.pt").read_bytes() == (args.out / "BEST.pt").read_bytes()
    saved = fd.load_checkpoint(remote / "LAST.pt")[0]
    args.out = tmp_path / "fresh"
    args.resume = True
    assert cli.run(args) == initial
    restored = fd.load_checkpoint(args.out / "LAST.pt")[0]
    assert all(torch.equal(v, restored["ema_state"][k]) for k, v in saved["ema_state"].items())
    args.epochs = 2
    extended = cli.run(args)
    assert extended["epochs"] == 2 and extended == json.loads((remote / "summary.json").read_text())
