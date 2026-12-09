"""Offline CPU regressions for the frozen endpoint evaluator and validation protocol."""
import hashlib
import itertools
import json
import math
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import WhisperConfig, WhisperForConditionalGeneration, WhisperTokenizerFast
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import BaseModelOutput

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_ood_rerank_ilme_mbr as ood


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("frozen")
    cache = folder / "cache.h5"
    rng = np.random.default_rng(23)
    days = [0, 0, 34, 34, 41, 41]
    lengths = np.array([20, 41, 40, 28, 17, 35])
    train_refs = ["RED, sun!", "red dog", "blue", "blue red", "red", "dog"]
    val_refs = ["red", "unseen", "red sun", "blue", "dog", "dog blue"]
    with h5py.File(cache, "w") as f:
        f.attrs["dataset"] = "brandman_2024_text"
        for split, refs in (("train", train_refs), ("val", val_refs)):
            g = f.create_group(split)
            g["day_idx"] = days
            g["day"] = [json.dumps([2024, 1, days.index(d)+1]) for d in days]
            g["block"] = [1 if split == "train" else 2]*len(refs)
            g["sentence"] = refs
            g["offsets"] = np.r_[0, lengths.cumsum()]
            g["spikes"] = rng.normal(size=(lengths.sum(), 128)).astype("f")
        manifest = ood.fd.manifest(ood.fd.CacheSplit(f, "train"), ood.fd.CacheSplit(f, "val"), all_days=True)

    ckpt = folder / "student"
    backbone_dir = ckpt / "backbone"
    backbone_dir.mkdir(parents=True)
    vocab = {w: i for i, w in enumerate(("red", "sun", "dog", "blue", "a", "b", "c", "d", "<|endoftext|>",
                                         "<|startoftranscript|>", "<|notimestamps|>"))}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = WhisperTokenizerFast(tokenizer_object=backend, bos_token="<|startoftranscript|>",
                                    eos_token="<|endoftext|>", pad_token="<|endoftext|>", unk_token="<|endoftext|>")
    tokenizer.save_pretrained(backbone_dir)
    options = dict(prefix_sink_bins=4, unet_causal_mode="frame_ln", dual_mask_bidir_prob=.05, aux_phoneme_ctc_weight=.1,
                   lora_targets="attn_cross_kv", day_input_mode="shift_scale_ortho")
    with torch.random.fork_rng():
        torch.manual_seed(63)
        cfg = WhisperConfig(vocab_size=len(vocab), num_mel_bins=16, d_model=16, encoder_layers=1, decoder_layers=2,
                            encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32,
                            decoder_ffn_dim=32, eos_token_id=8, pad_token_id=8, bos_token_id=9,
                            decoder_start_token_id=9, max_source_positions=84, max_target_positions=16)
        net = WhisperForConditionalGeneration(cfg)
        net.generation_config.suppress_tokens = [7]
        net.generation_config.begin_suppress_tokens = [6, 8]
        net.save_pretrained(backbone_dir)
        model = ood.cw.CausalFettuccineWhisper(net, (16, 8, 8, 8), in_channels=128, day_ids=manifest["past"],
                                               max_source_positions=84, **options)
        torch.save(dict(manifest=manifest, config=options, model=ood.cw.learned_state(model)), ckpt/"BEST.pt")
    (ckpt/"run.json").write_text(json.dumps(dict(model_kind="causal_fettuccine_whisper", config=options,
                                                manifest=manifest, in_channels=128, dataset="brandman_2024_text",
                                                lookahead_bins=0, max_source_positions=84, widths=[16, 8, 8, 8])))
    return ckpt, cache


@pytest.fixture
def frozen(files):
    ckpt, _ = files
    model, tok = ood.cw.load_causal_model(ckpt)
    ood.cw.restore(model, ood.fd.load_checkpoint(ckpt/"BEST.pt")[0]["model"])
    model.configure("zero_shot", adapt_augment="off")
    return model.eval(), tok


def cli(ckpt="missing", cache="missing", out="missing"):
    return ["--cache", str(cache), "--checkpoint-dir", str(ckpt), "--out", str(out),
            "--device", "cpu", "--batch-size", "3", "--max-tokens", "4"]


@pytest.mark.parametrize("flags", [[], ["--allow-test"], ["--val-only", "--allow-test"],
                                   ["--val-only", "--split", "test"], ["--val-only", "--split", "train"]])
def test_cli_lock(flags):
    with pytest.raises(SystemExit):
        ood.parser().parse_args(cli()+flags)


@pytest.mark.parametrize("bad", [dict(val_only=False), dict(split="test"), dict(allow_test=True)])
def test_python_lock_precedes_io(bad):
    args = ood.parser().parse_args(["--val-only", *cli()])
    vars(args).update(bad)
    with pytest.raises(ValueError, match="val-only"):
        ood.run(args)


@torch.inference_mode()
def test_exact_teacher_forcing_cross_cache_reuse_and_incremental_branching(frozen):
    model, tok = frozen
    h = torch.randn(1, 13, 16)
    eos, prompt = int(model.whisper.config.eos_token_id), tok.prefix_tokens
    paths = [(), (4,), (0, 1, 4), (2, 4), (1, 1)]
    kv_calls = []
    hooks = [getattr(layer.encoder_attn, projection).register_forward_hook(lambda *args: kv_calls.append(1))
             for layer in model.whisper.model.decoder.layers for projection in ("k_proj", "v_proj")]
    try:
        view = ood.ProjectedDecoder(model, h)
        expected_kv = 2*len(model.whisper.model.decoder.layers)
        scores = view.sequence_scores(paths, prompt)
        self_cache = DynamicCache()
        view.next_logprobs(torch.tensor([prompt]), self_cache)
        self_cache.reorder_cache(torch.tensor([0, 0]))
        view.next_logprobs(torch.tensor([[1], [4]]), self_cache)
        self_cache.reorder_cache(torch.tensor([1, 0, 1]))
        branched = view.next_logprobs(torch.tensor([[0], [1], [2]]), self_cache)
        assert len(kv_calls) == expected_kv
    finally:
        for hook in hooks:
            hook.remove()

    def direct(path):
        ids = torch.tensor([prompt+list(path)])
        logits = model.whisper(encoder_outputs=BaseModelOutput(last_hidden_state=h),
                               decoder_input_ids=ids, use_cache=False).logits[0, :, :eos+1].float().clone()
        logits[:, [7]] = -torch.inf
        logits[len(prompt)-1, [6]] = -torch.inf
        return logits.log_softmax(-1)

    for path, actual in zip(paths, scores, strict=True):
        targets = list(path)+[eos]
        lp = direct(path)[len(prompt)-1:]
        assert actual == pytest.approx(sum(lp[i, t].item() for i, t in enumerate(targets)), abs=4e-6)
    for actual, path in zip(branched, [(4, 0), (1, 1), (4, 2)], strict=True):
        torch.testing.assert_close(actual, direct(path)[-1], atol=1e-6, rtol=1e-6)


def test_subtraction_length_including_eos_and_temperature_change_ranks():
    nbest = [dict(tokens=(), neural=-1., bg=-.25), dict(tokens=(4, 1), neural=-1.3, bg=-3.)]
    np.testing.assert_allclose(ood.ilme_scores(nbest, .2, .2), [-.95 + .2, -.7 + .6])
    assert ood.ilme_scores(nbest, 0., 0.).argmax() == 0
    assert ood.ilme_scores(nbest, .2, 0.).argmax() == 1
    assert ood.ilme_scores(nbest, 0., .2).argmax() == 1
    # Sign-invariance: positive bonus still rewards longer hypotheses even if neural - lambda*bg > 0.
    pos = [dict(tokens=(), neural=1., bg=0.), dict(tokens=(4, 1), neural=.9, bg=0.)]
    assert ood.ilme_scores(pos, 0., .2).argmax() == 1
    texts = ["big cat sat", "dog", "big dog", "big cat"]
    scores = np.log([.5, .2, .17, .13])
    dist = ood.edit_matrix(texts)
    for tau in ood.TEMPS:
        p = np.exp((scores-scores.max())/tau)
        risk = [sum(w*ood.word_errors(h, x)[0] for x, w in zip(texts, p, strict=True))/p.sum() for h in texts]
        assert ood.mbr_index(dist, scores-10000., tau) == min(range(len(risk)), key=lambda i: (risk[i], -scores[i]))
    assert ood.mbr_index(dist, scores, .5) == 0
    assert ood.mbr_index(dist, scores, 2.5) != 0


def test_contrastive_search_plausibility_renorm_and_lambda0_sanity():
    # Token 2 is plausible (within log(0.05) of top neural token) and rare in bg -> wins at lambda=0.3.
    # Token 0 is implausible (far below alpha) -> pruned despite huge bg penalty.
    class Table:
        def __init__(self, background):
            self.hidden = torch.zeros(1, 1, 1)
            self.whisper = SimpleNamespace(config=SimpleNamespace(eos_token_id=4, max_target_positions=4),
                                           generation_config=SimpleNamespace(suppress_tokens=[3], begin_suppress_tokens=[1]))
            self.bg = background
            self.steps = 0

        def next_logprobs(self, ids, cache, *, step1=False):
            self.steps += 1
            rows = []
            for token in ids[:, -1].tolist():
                if self.bg:
                    values = [-25., 0., -8. if self.steps == 1 else -1., -math.inf, -10. if token == 2 else 0.]
                else:
                    values = [-10., -0.5, -1.5, -math.inf, 0.2] if self.steps == 1 else [-10., -2., -2., -math.inf, 1.5]
                if step1:
                    values[1] = -math.inf
                rows.append(values)
            return torch.tensor(rows).log_softmax(-1)

    n, b = Table(False), Table(True)
    actual = ood.contrastive_beams(n, b, [9], 3, ((1, .3), (2, .3), (1, 0.)), alpha=.05)
    # Token 0 must NEVER win (implausible despite bg=-25). Token 2 wins at lambda=0.3; EOS () wins at lambda=0.
    assert actual[1, .3][0] == (2,)
    assert actual[1, 0.][0] == ()
    assert all(rank <= 0. for _, rank in actual.values())


@torch.inference_mode()
def test_incremental_contrast_equals_full_prefix_tree_on_real_whisper(frozen):
    model, tok = frozen
    states = [torch.randn(1, length, 16) for length in (7, 13)]
    views = [ood.ProjectedDecoder(model, h) for h in states]
    setting = (5, .2)
    actual = ood.contrastive_beams(*views, tok.prefix_tokens, 4, [setting], alpha=ood.CONTRAST_ALPHA)[setting]
    eos = int(model.whisper.config.eos_token_id)
    log_alpha = math.log(ood.CONTRAST_ALPHA)
    live = [((), 0.)]
    finished = []
    for step in range(1, 5):
        ids = torch.tensor([tok.prefix_tokens+list(p) for p, _ in live])
        lps = []
        for h in states:
            logits = model.whisper(encoder_outputs=BaseModelOutput(last_hidden_state=h.expand(len(live), -1, -1)),
                                   decoder_input_ids=ids, use_cache=False).logits[:, -1, :eos+1].float().clone()
            logits[:, [7]] = -torch.inf
            if step == 1:
                logits[:, [6]] = -torch.inf
            lps.append(logits.log_softmax(-1))
        max_lp = lps[0].max(dim=-1, keepdim=True).values
        plausible = lps[0] >= (max_lp + log_alpha)
        plausible[:, eos] = True
        score = torch.where(plausible, lps[0] - .2*lps[1], torch.full_like(lps[0], -torch.inf)).log_softmax(-1)
        children = []
        for i, (path, total) in enumerate(live):
            if math.isfinite(score[i, eos].item()):
                finished.append((path, (total+score[i, eos].item())/step**.2))
            children.extend((path+(j,), total+score[i, j].item()) for j in range(eos)
                            if math.isfinite(score[i, j].item()))
        live = sorted(children, key=lambda x: -x[1])[:5]
    expected = max(finished, key=lambda x: x[1])
    assert actual[0] == expected[0]
    assert actual[1] == pytest.approx(expected[1], abs=2e-6)


@pytest.mark.parametrize("shift", ood.PHASES)
@torch.inference_mode()
def test_phase_matches_shifted_adapter_before_encoder_and_is_causal(frozen, shift):
    model, _ = frozen
    x = torch.randn(27, 128, dtype=torch.float32)
    vector = lambda xs: ood.vector_encode(model, xs, [0]*len(xs), bidirectional=False)
    enc = ood.encode_phase(model, [x], [0], shift)
    # Independent adapter-input hook captures the exact day-mapped, preprocessed signal.
    inputs = []
    hook = model.adapter.register_forward_pre_hook(lambda _, args: inputs.append(args[0].clone()))
    vector([x])
    hook.remove()
    original = model.adapter
    padded = torch.nn.functional.pad(inputs[0], (0, 0, shift, 0))
    out = original(padded, lengths=torch.tensor([len(x)+shift, 1+shift]))[:, shift:]
    torch.testing.assert_close(enc.adapter_out, out[:1], rtol=0., atol=0.)
    with patch.object(model.adapter, "forward", lambda *a, **kw: out):
        expected = vector([x])
    torch.testing.assert_close(enc.last_hidden_state, expected.last_hidden_state)
    changed = x.clone()
    changed[15:] += 20.
    future = ood.encode_phase(model, [changed], [0], shift)
    torch.testing.assert_close(future.last_hidden_state[:, :4+15], enc.last_hidden_state[:, :4+15],
                               rtol=0., atol=2e-6)


def test_phase_scoring_marginalizes_distinct_paths_and_averages_logs():
    pool = [dict(text="a", tokens=(1,), logp=np.log([.3, .02, .5, .1])),
            dict(text="a", tokens=(2,), logp=np.log([.1, .08, .1, .2])),
            dict(text="b", tokens=(), logp=np.log([.3, .3, .3, .3]))]
    texts, scores = ood.phase_ensemble(pool)
    assert texts == ["a", "b"]
    np.testing.assert_allclose(scores, [np.log([.4, .1, .6, .3]).mean(), math.log(.3)])
    assert scores.argmax() == 1  # Arithmetic probability averaging would select "a".


@torch.inference_mode()
def test_novel_phase_paths_get_exact_teacher_forced_scores_in_every_view(frozen):
    model, tok = frozen
    generator = torch.Generator().manual_seed(81)
    hidden = [torch.randn(1, n, 16, generator=generator) for n in (11, 12, 13, 14)]
    bg = torch.randn(1, 7, 16, generator=generator)
    top = [(1,), (2, 3), ()]
    pools = [[(1,), ()], [(2, 3), (0,)], [(4, 4)], [(4, 4), (0,), ()]]
    row = ood.score_trial(model, tok, hidden, pools, top, ood.ProjectedDecoder(model, bg), 3)
    result = {c["tokens"]: c for c in row["phase_pool"]}
    assert set(result) == set(itertools.chain.from_iterable(pools))
    assert result[4, 4]["from_phases"] == [8, 12]

    def direct(h, path):
        eos = int(model.whisper.config.eos_token_id)
        ids = torch.tensor([tok.prefix_tokens + list(path)])
        logits = model.whisper(encoder_outputs=BaseModelOutput(last_hidden_state=h), decoder_input_ids=ids,
                               use_cache=False).logits[0, len(tok.prefix_tokens)-1:, :eos+1].float().clone()
        logits[:, [7]] = -torch.inf
        logits[0, [6]] = -torch.inf
        lp = logits.log_softmax(-1)
        return sum(lp[i, t].item() for i, t in enumerate((*path, eos)))

    for p, entry in result.items():
        assert entry["logp"] == pytest.approx([direct(h, p) for h in hidden], abs=3e-6)
    for p, c in zip(top, row["nbest"], strict=True):
        assert c["tokens"] == p
        assert (c["neural"], c["bg"]) == pytest.approx([direct(hidden[0], p), direct(bg, p)], abs=3e-6)


@pytest.mark.parametrize(("length", "expected_flush"), [(20, 24), (28, 24), (39, 2), (40, 0), (41, None)])
def test_echo_capacity_edges(length, expected_flush):
    x = torch.arange(length*2).reshape(length, 2)
    doubled = ood.echo_input(x, 80)
    if expected_flush is None:
        assert doubled is None
    else:
        assert torch.equal(doubled[:length], x) and torch.equal(doubled[length:2*length], x)
        assert len(doubled) == 2*length+expected_flush and doubled[2*length:].count_nonzero() == 0


def test_frequency_strata_paired_counts_and_insertions():
    row = dict(day=41, ref="new red red cat bank", predictions={ood.BASE: "new red blue cat wrong"})
    groups = ood.breakdown([row], ["oops new red red bank"], Counter(red=1, cat=5, bank=100, oops=4))
    assert groups["overall"]["word_edits"] == 2
    assert groups["overall"]["mcnemar"] == dict(baseline_wrong_arm_right=2, baseline_right_arm_wrong=1,
                                               baseline_insertions=0, arm_insertions=1, exact_p=1.)
    assert groups["overall"] == groups["day_41"] == groups["days_39_44"]
    assert groups["days_0_33"]["wer"] is None
    assert groups["unseen_0"]["words"] == 1
    assert groups["rare_1_4"]["words"] == 2 and groups["rare_1_4"]["insertions"] == 1
    assert groups["rare_lt5"]["words"] == 3 and groups["rare_lt5"]["reference_word_error_rate"] == 0.
    assert groups["common_ge100"]["baseline_word_edits"] == 1


def selection_rows():
    # Fold A prefers the raw AR winner "red". The large prior penalty for
    # "blue" makes it win under ILME on fold B.
    rows = []
    for i, (fold, ref) in enumerate([("A", "red"), ("B", "blue")]*2):
        paths = [dict(text="red", tokens=(0,), neural=-1., bg=-1.), dict(text="blue", tokens=(1,), neural=-1.1, bg=-6.)]
        pred = {k: "red" for k in (ood.BASE, ood.BIDIR, ood.B8, *(ood.contrast_key(*s) for s in ood.CONTRAST),
                                    *ood.ECHO_KEYS)}
        rows.append(dict(trial=i, day=41, fold=fold, ref=ref, predictions=pred, nbest=paths, echo_fit=True,
                         echo_flush_bins=24, phase_pool=[dict(text=c["text"], tokens=c["tokens"],
                                                              logp=[c["neural"]]*4) for c in paths]))
    return rows


def test_fold_specific_ilme_then_mbr_and_no_heldout_label_leakage():
    rows = selection_rows()
    result = ood.report(rows, Counter(red=3, blue=1))
    a, b = (result["cross_validation"][k] for k in ("val-A_to_val-B", "val-B_to_val-A"))
    assert a["ilme"]["setting"] == "ilme_lambda0_beta0"
    assert b["ilme"]["setting"] == "ilme_lambda0.05_beta0"
    assert a["ilme_mbr"]["setting"].startswith(a["ilme"]["setting"]+"_mbr_")
    assert b["ilme_mbr"]["setting"].startswith(b["ilme"]["setting"]+"_mbr_")
    assert result["pooled_held_out"]["ilme_mbr"]["overall"]["wer"] == 1.
    assert result["beam8_oracle"]["word_edits"] == 0
    for row in rows:
        assert row["held_out"]["ilme"]["hyp"] == ("blue" if row["fold"] == "A" else "red")
    changed = selection_rows()
    for row in changed:
        if row["fold"] == "B":
            row["ref"] = "red"
    after = ood.report(changed, Counter())["cross_validation"]["val-A_to_val-B"]
    assert {k: d["setting"] for k, d in a.items()} == {k: d["setting"] for k, d in after.items()}
    with pytest.raises(ValueError, match="Both within-day"):
        ood.report([changed[0]], Counter())


def test_mbr_temperature_is_selected_on_the_opposite_fold():
    rows = selection_rows()
    texts = ["big cat sat", "dog", "big dog", "big cat"]
    scores = np.log([.50, .20, .17, .13])
    dist = ood.edit_matrix(texts)
    for r in rows:
        r["ref"] = texts[ood.mbr_index(dist, scores, .5 if r["fold"] == "A" else 2.5)]
        r["nbest"] = [dict(text=t, tokens=(i,), neural=s, bg=-2.) for i, (t, s) in enumerate(zip(texts, scores))]
    result = ood.report(rows, Counter())
    table = result["cross_validation"]
    assert table["val-A_to_val-B"]["raw_mbr"]["setting"] == "raw_mbr_tau0.5"
    assert table["val-B_to_val-A"]["raw_mbr"]["setting"] != "raw_mbr_tau0.5"
    for name in ("val-A_to_val-B", "val-B_to_val-A"):
        assert table[name]["raw_mbr"]["tuning"]["wer"] == 0.
        assert table[name]["raw_mbr"]["held_out"]["overall"]["wer"] > 0.


@torch.inference_mode()
def test_all_arms_real_encoder_cache_and_report(files, tmp_path, monkeypatch):
    ckpt, cache = files
    # Poison /test so any attempted access fails before it can read labels or features.
    opened = []
    get = h5py.Group.__getitem__

    def locked(group, name):
        assert "test" not in str(name).split("/")
        return get(group, name)

    construct = ood.fd.CacheSplit
    monkeypatch.setattr(h5py.Group, "__getitem__", locked)

    def checked_split(f, split):
        opened.append(split)
        return construct(f, split)

    monkeypatch.setattr(ood.fd, "CacheSplit", checked_split)
    encode = ood.vector_encode
    backgrounds = []
    echo_encodings = {}
    observed_echo_views = []

    def inspect_encoder(model, xs, days, *, bidirectional=False):
        result = encode(model, xs, days, bidirectional=bidirectional)
        if len(xs) == 1 and torch.count_nonzero(xs[0]) == 0:
            backgrounds.append((len(xs[0]), days, bidirectional))
        for i, x in enumerate(xs):
            for t in (17, 20, 28, 35, 40):
                if len(x) >= 2*t and torch.equal(x[:t], x[t:2*t]):
                    assert not bidirectional
                    echo_encodings[t] = ood.valid_hidden(result, i, model.prefix_sink_bins+t).clone()
        return result

    native = ood.native_beam

    def inspect_beam(model, tokenizer, enc, width, limit, **kwargs):
        if not hasattr(enc, "valid_lengths_cpu"):
            for t, state in echo_encodings.items():
                if torch.equal(enc.last_hidden_state, state):
                    observed_echo_views.append((t, width))
        return native(model, tokenizer, enc, width, limit, **kwargs)

    monkeypatch.setattr(ood, "vector_encode", inspect_encoder)
    monkeypatch.setattr(ood, "native_beam", inspect_beam)
    args = ood.parser().parse_args(["--val-only", *cli(ckpt, cache, tmp_path)])
    result = ood.run(args)
    rows = [json.loads(s) for s in (tmp_path/"trials.jsonl").read_text().splitlines()]
    assert result == json.loads((tmp_path/"summary.json").read_text())
    assert opened == ["train", "val"] and backgrounds == [(64, [0], False)]
    assert sorted(observed_echo_views) == sorted(itertools.product((17, 20, 28, 35, 40), ood.ECHO_BEAMS))
    assert [r["trial"] for r in rows] == list(range(6)) and [r["fold"] for r in rows] == ["A", "B"]*3
    assert result["checkpoint_sha256"] == hashlib.sha256((ckpt/"BEST.pt").read_bytes()).hexdigest()
    assert (result["train_word_tokens"], result["train_word_types"]) == (9, 4)
    assert (result["echo_fit_trials"], result["echo_fallback_trials"], result["echo_short_flush_trials"]) == (5, 1, 2)
    assert rows[1]["predictions"]["echo_b3"] == rows[1]["predictions"][ood.BASE]
    assert len(rows) == 6
    for r in rows:
        assert len(r["nbest"]) == 8 and len(r["contrast_scores"]) == len(ood.CONTRAST)
        assert all(len(c["tokens"]) < args.max_tokens for c in r["nbest"])
        pool = r["phase_pool"]
        assert len({tuple(c["tokens"]) for c in pool}) == len(pool)
        assert all(len(c["logp"]) == 4 and np.isfinite(c["logp"]).all() for c in pool)
        assert all(sum(s in c["from_phases"] for c in pool) == 5 for s in ood.PHASES)
    for family in ("ilme", "ilme_mbr", "raw_mbr", "contrast", "phase_average", "phase_mbr", "echo", "best_causal"):
        stats = result["pooled_held_out"][family]
        assert set(stats) == {"overall", *ood.DAY_GROUPS, *ood.FREQUENCIES}
        assert stats["overall"]["trials"] == 6 and stats["day_41"]["trials"] == 2
    for key in ood.ECHO_KEYS:
        assert result["echo_comparisons"][key]["fit_only"][ood.BIDIR]["trials"] == 5
