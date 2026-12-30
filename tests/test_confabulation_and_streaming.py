"""Synthetic T15 evaluation, including a real tiny Aero decoder and BIT's neural encoder."""
import csv
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_confabulation_stress as stress
import eval_streaming_bdiff as streaming
import stage2_eval_common as common
from bit_experiments import confabulation_metrics as cm
from bit_experiments.streaming_bdiff import Draft, Policy, Stage2Stream, aggregate, stream_trial, trial_metrics


@pytest.mark.parametrize("degree", [0, 15, 30, 45, 60])
def test_anatomical_geodesic(degree):
    r = cm.anatomical_rotation(degree, 21)
    assert np.linalg.norm(r.T @ r - np.eye(512)) < 1e-5
    same_area = np.tile(np.arange(256) // 64, 2)
    assert not np.any(r[same_area[:, None] != same_area[None, :]])
    angles = []
    for i in range(4):
        idx = np.where(same_area == i)[0]
        block = r[np.ix_(idx, idx)]
        assert np.linalg.det(block) == pytest.approx(1)
        block_angles = np.angle(np.linalg.eigvals(block))
        assert np.linalg.norm(block_angles) == pytest.approx(np.deg2rad(degree) / 2)
        angles.extend(block_angles)
    assert np.rad2deg(np.linalg.norm(angles)) == pytest.approx(degree)
    if degree == 30:
        h = cm.anatomical_rotation(15, 21)
        assert np.allclose(r, h @ h)


def test_paired_degradation():
    x = np.ones((200, 512), np.float32)
    y = cm.perturb(x, "noise:0.5", 10, 4)
    assert (y - x).std() == pytest.approx(.5, abs=.005)
    assert np.allclose(cm.perturb(x, "noise:1", 10, 4), 2*y - x, atol=1e-6)
    assert not np.array_equal(y, cm.perturb(x, "noise:0.5", 10, 3))
    z = cm.perturb(x, "chdrop:0.4", 10, 4)
    assert np.all(z[:, :256] == z[:, 256:])
    assert np.sum(z[0] == 0) == 2 * round(.4 * 256)
    assert np.all(z == z[0])
    assert np.all(x == 1)
    for spec in ["chdrop:1.1", "rot4x:-1", "noise:nan", "noise:inf", "junk:1"]:
        with pytest.raises(ValueError):
            cm.perturb(x, spec, 0, 0)


def test_clinical_errors_and_fluency():
    costs = {"pat": 1., "bat": .9, "hospital": 2., "market": 2.1, "the market": 1., "": .4}
    symbols = {"pat": ["P","AE","T"], "bat": ["B","AE","T"], "hospital": ["HH","AA","S","P","IH","T","AH","L"],
               "market": ["M","AA","R","K","AH","T"]}
    def score(r, h, delta=0):
        return cm.score_trial(0, r, h, {"pat"}, {"pat"}, costs.__getitem__, symbols.get, delta)
    miss = score("Pat!", "bat")
    assert miss["errors"][0]["phonetic"] == pytest.approx(2/3)
    assert miss["errors"][0]["orthographic"] == pytest.approx(2/3)
    assert miss["near_misses"] == 1 and not miss["fluent_trial"]
    case = score("hospital", "market", .1)
    assert case["errors"][0]["groundedness"] == "ungrounded"
    assert case["fluent_errors"] == case["fluent_trial"] == 1
    assert score("hospital", "market")["fluent_trial"] == 0
    insert = score("market", "the market")
    assert insert["errors"][0]["kind"] == "insert" and insert["errors"][0]["hyp"] == "the"
    assert insert["novel_hits"] == insert["fluent_trial"] == 1
    assert score("hospital", "")["errors"] == []
    exact = score("pat", "PAT!")
    assert exact["word_edits"] == exact["fluent_errors"] == 0 and exact["exact"] == 1
    homophone = cm.score_trial(1, "two", "too", set(), set(), lambda s: 1, lambda s: ("T", "UW"))
    assert homophone["errors"][0]["groundedness"] == "near_miss"


def test_tertiles_and_paired_resampling():
    refs = ["pat", "new word", "very new long word"]
    def arm(hyps):
        return [cm.score_trial(i, r, h, {"pat"}, {"pat"}, lambda s: len(s.split()), None)
                for i, (r, h) in enumerate(zip(refs, hyps))]
    a, b = arm(refs), arm(["bat", "new", ""])
    summary = cm.summarize_trials(b)
    assert summary["overall"]["wer"] == pytest.approx(6/7)
    assert summary["overall"]["unseen_wer"] == pytest.approx(5/6)
    assert summary["overall"]["novel_word_recall"] == pytest.approx(1/6)
    assert [r["ref_surprisal_tertile"] for r in b] == ["low", "mid", "high"]
    assert summary["reference_surprisal_tertiles"]["high"]["wer"] == 1
    ci = cm.paired_bootstrap(a, b, seed=7)
    assert ci == cm.paired_bootstrap(a, list(reversed(b)), seed=7)
    assert ci["wer"] == {"delta": pytest.approx(6/7), "ci95": [0.5, 1.0], "valid_resamples": 10000}
    assert ci["unseen_wer"]["valid_resamples"] < 10000
    with pytest.raises(ValueError, match="paired"):
        cm.paired_bootstrap(a, b[:-1])


class ToyStream:
    def encode(self, raw, day):
        return len(raw)

    def decode(self, length, previous, locked, budget, threshold):
        proposal = {16: (1, 2), 32: (3, 2, 4), 33: (3, 2, 5)}[length]
        ids = previous.ids[:locked] + proposal[locked:budget]
        return Draft(ids, tuple(-.1 for _ in ids), True)

    def text(self, ids):
        return " ".join(["", "bad", "day", "good", "off", "today"][i] for i in ids)


def test_revision_gain_latency_locks_and_partial_chunk():
    raw = np.zeros((33, 512), dtype=np.float32)
    runs = stream_trial(ToyStream(), raw, 0, 320,
                        {"diff": Policy(window=1), "ar": Policy(lag=1), "ar0": Policy(lag=0)}, max_tokens=5)
    first = runs["first_draft_without_revision"]
    assert first.events == runs["ar0"].events
    assert [e["time_ms"] for e in first.events] == [320, 640, 660]
    assert runs["diff"].words.values == ("bad", "day", "today")
    assert runs["ar"].words.values == ("good", "day", "today")
    metrics = trial_metrics(0, "good day off", first, runs["ar"])
    assert (metrics["rescues"], metrics["regressions"]) == (1, 1)
    assert metrics["first_word_edits"] - metrics["word_edits"] == metrics["rescues"] - metrics["regressions"]
    result = aggregate([metrics])
    assert result["mean_word_emission_latency_ms"] == 540
    assert result["mean_ttfw_ms"] == 320 and result["net_revision_gain_pp"] == 0
    assert result["word_revision_rate"] == result["token_revision_rate"] == 2/5
    assert result["final_wer"] == pytest.approx(1/3)
    for policy in runs.values():
        for earlier, later in zip(policy.events, policy.events[1:]):
            n = earlier["committed_tokens"]
            assert later["ids"][:n] == earlier["ids"][:n]


def test_revision_insertions_deletions_and_partial_word():
    a, b = Policy(), Policy()
    a.events = [{"text":"far too hot"}]
    b.events = [{"text":"too hot today now"}]
    m = trial_metrics(1, "too hot today", a, b)
    assert (m["rescues"], m["regressions"]) == (2, 1)
    assert aggregate([m])["net_revision_gain_pp"] == pytest.approx(100/3)
    assert aggregate([m])["mean_ttfw_ms"] is None
    class Pieces(ToyStream):
        def decode(self, *args):
            return Draft((1,), (), False)
        def text(self, ids):
            return "hospi"
    first = stream_trial(Pieces(), np.zeros((17, 512)), 0, 320, {})["first_draft_without_revision"]
    assert first.words.first_ms == 340


@pytest.mark.parametrize("script,required", [(stress, ["--pred-csv", "missing.csv"]),
                                              (streaming, ["--diffusion-run", "d", "--ar-run", "a"])])
def test_split_guard_before_any_io(script, required, monkeypatch, tmp_path):
    def checked(args, **kw):
        assert args.split == "val" or args.allow_test
        raise RuntimeError("reached cache")
    monkeypatch.setattr(script, "read_cache", checked)
    base = ["--out", str(tmp_path), *required]
    for flags in (["--split", "test"], ["--split", "test", "--val-only"],
                  ["--allow-test", "--val-only"], ["--allow-t"]):
        with pytest.raises(SystemExit):
            script.main(base + flags)
    for flags in ([], ["--val-only"], ["--allow-test", "--split", "test"]):
        with pytest.raises(RuntimeError, match="reached cache"):
            script.main(base + flags)


def test_csv_end_to_end_and_reference_guard(tmp_path, monkeypatch):
    cache = tmp_path / "cache.h5"
    with h5py.File(cache, "w") as f:
        f.attrs["dataset"] = "brandman_2024_text"
        for name, strings in (("train", ["pat"]), ("val", ["pat", "hospital", "new word"])):
            f.create_dataset(f"{name}/sentence", data=strings, dtype=h5py.string_dtype())
    src = tmp_path / "csv"
    src.mkdir()
    for arm, hyps in (("a", ["bat", "market", ""]), ("b", ["pat", "hospital", "new word"])):
        for level in ("clean", "noise:0.5"):
            with (src / f"{level}_{arm}.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["trial", "reference", "decoded"])
                writer.writerows(zip(range(3), ["pat", "hospital", "new word"], hyps))
    monkeypatch.setattr(cm, "bit_g2p", lambda: None)
    args = ["--cache", str(cache), "--out", str(tmp_path / "result"), "--pred-csv", str(src / "{pert}_a.csv"),
            "--compare-csv", str(src / "{pert}_b.csv"), "--perturbations", "clean,noise:0.5", "--n-boot", "50",
            "--nll-scorer", "builtins:len"]
    stress.main(args)
    report = json.loads((tmp_path / "result/summary.json").read_text())
    for level, entry in report["levels"].items():
        assert entry["a"]["overall"]["wer"] == 1 and entry["paired_bootstrap"]["wer"]["delta"] == -1
        assert entry["a"]["overall"]["fluent_confabulation_trial_rate"] == pytest.approx(1/3)
        assert entry["paired_bootstrap_by_tertile"]["high"]["wer"]["ci95"] == [-1., -1.]
        assert (tmp_path / "result/decodes" / f"{level}_greedy.csv").read_text().startswith("trial_id,ref,hyp")
    with pytest.raises(ValueError, match="reference mismatch"):
        common.verified_csv(src / "clean_a.csv", "val", ["wrong"])
    with pytest.raises(ValueError, match="disagrees"):
        common.verified_csv(tmp_path / "test_predictions.csv", "val", [])


@pytest.mark.parametrize("diffusion", [True, False])
def test_real_bit_prefix_causality_and_decode(diffusion, tmp_path):
    pytest.importorskip("peft")
    from test_aero_diffusion import D, EOS, V, write_aero_snapshot
    from bit_experiments import stage1, stage2
    from nbest_decode import model_class
    snap = tmp_path / "tiny"
    write_aero_snapshot(snap)
    cfg = stage1.bit_sentence_config()
    cfg["model"]["projector"]["embed_size"] = D // 2
    kw = dict(cfg.method.model_kwargs, llm_path=str(snap))
    name = "BCI_AudioLLM"
    if diffusion:
        name = "BCI_DiffusionLLM"
        kw["diffusion_sampler"] = dict(block_size=32, small_block_size=8, threshold=.9, mask_id=95)
    with stage1.in_bit_dir():
        model = model_class(name)(cfg.model, **kw, **cfg.method.dataset_kwargs, features="all")
    stage2.fix_padding(model)
    ck = common.Checkpoint.__new__(common.Checkpoint)
    ck.device, ck.dtype, ck.model = torch.device("cpu"), torch.float32, model.eval()
    ck.prompt, ck.split = torch.tensor([[1, 2, 3]]), torch.tensor([2])
    ck.diffusion, ck.smoothing, ck.eos = diffusion, None, EOS
    ck.tok = SimpleNamespace(vocab_size=V, decode=lambda ids, **kw: " ".join(map(str, ids)))
    decoder = Stage2Stream(ck)
    encode = decoder.encode
    captured = []
    def observed(raw, day):
        state = encode(raw, day)
        captured.append(state.clone())
        return state
    decoder.encode = observed
    raw = np.random.default_rng(5).normal(size=(37, 512)).astype("f")
    changed = raw.copy()
    changed[16:] *= -7
    def run(x):
        return stream_trial(decoder, x, 0, 320, {"live": Policy(window=4) if diffusion else Policy(lag=1)},
                            tokens_per_chunk=3, max_tokens=5)["live"]
    a, b = run(raw), run(changed)
    assert a.events[0] == b.events[0] and len(a.events[0]["ids"]) > 0
    assert torch.equal(captured[0], captured[3])
    assert not torch.equal(captured[1], captured[4])
    with torch.inference_mode():
        ref = model.generate(**ck.inputs(raw[:16], 0), do_sample=False, max_new_tokens=3, eos_token_id=EOS,
                             pad_token_id=V)[0].tolist()
    assert list(a.events[0]["ids"]) == (ref[:ref.index(EOS)] if EOS in ref else ref)
    if diffusion:
        # Keep high-confidence slots even when a mask elsewhere in the same block is re-filled.
        old = Draft((4, 5, 6), (0., math.log(.1), 0.))
        held = decoder.decode(captured[1], old, 0, 3, .5)
        assert held.ids[0] == 4
        if len(held.ids) == 3:
            assert held.ids[2] == 6
        assert ck.model.commit_logprobs is None


def test_csv_stage2_namespaced_sidecar_and_silent_mismatch(tmp_path):
    path = tmp_path / "neutral.csv"
    path.write_text("trial_id,ref,hyp\n0,pat,bat\n")
    sidecar = path.with_suffix(".meta.json")
    sidecar.write_text(json.dumps({"split": "brandman_2024_text:val"}))
    assert common.verified_csv(path, "val", ["pat"]).hyps == ("bat",)
    sidecar.write_text(json.dumps({"split": "brandman_2024_text:test"}))
    with pytest.raises(ValueError, match="disagrees"):
        common.verified_csv(path, "val", ["pat"])


def test_both_checkpoint_clis_and_frozen_aero_nll(tmp_path, monkeypatch):
    """Round trip tiny trained-format checkpoints and a two-group cache (no test key)."""
    pytest.importorskip("peft")
    from nbest_decode import model_class
    from test_aero_diffusion import write_aero_snapshot
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2AudioForConditionalGeneration
    from bit_experiments import stage1, stage2, t12_data

    def tiny_tokenizer(words, path=None):
        vocab = {w: i for i, w in enumerate(sorted(set(words))[:78])}
        vocab["[UNK]"], vocab["<|endoftext|>"], vocab["<|im_end|>"] = 79, 80, 81
        tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        fast = PreTrainedTokenizerFast(
            tokenizer_object=tok, unk_token="[UNK]", eos_token="<|im_end|>",
            bos_token="<|endoftext|>", pad_token="<|endoftext|>",
        )
        fast.add_special_tokens({"additional_special_tokens": ["<|im_end|>", "<|endoftext|>"]})
        if path is not None:
            fast.save_pretrained(path)
        return fast

    snap = tmp_path / "hf/Aero-1-Audio"
    write_aero_snapshot(snap)
    tok = tiny_tokenizer(["hot", "cold", "cue", "read"], snap)
    frozen = stress.aero_nll(SimpleNamespace(hf_root=snap.parent, device="cpu"))
    base = Qwen2AudioForConditionalGeneration.from_pretrained(snap).language_model.eval()
    for text in ("", "hot", "hot cold"):
        ids = torch.tensor([[tok.bos_token_id, *tok.encode(text), tok.eos_token_id]])
        with torch.no_grad():
            expected = base(input_ids=ids, labels=ids).loss.item()
        assert frozen(text) == pytest.approx(expected, abs=1e-5)

    for name in ("diff", "ar"):
        cfg = stage1.bit_sentence_config()
        cfg["model"]["projector"].update(embed_size=32, inter_size=24)
        encoder = cfg["model"]["encoder"]["encoder"]
        encoder["transformer"].update(hidden_size=16, inter_size=24, n_heads=2, n_layers=1, dropout=0.)
        cfg["data"]["prompt"] = "cue#read"
        cfg["model"]["model_class"] = "BCI_DiffusionLLM" if name == "diff" else "BCI_AudioLLM"
        kw = cfg["method"]["model_kwargs"]
        kw["llm_path"] = str(snap)
        if name == "diff":
            kw["diffusion_sampler"] = dict(block_size=32, small_block_size=8, threshold=.9, mask_id=95,
                                           fast_step=True, sync_free=True)
        with stage1.in_bit_dir():
            model = model_class(cfg.model.model_class)(cfg.model, **kw, **cfg.method.dataset_kwargs, features="all")
        stage2.fix_padding(model)
        dest = tmp_path / "weights" / name / "BEST"
        dest.mkdir(parents=True)
        stage2.slim_checkpoint(model, dest)
        common.write_json(tmp_path / "meta" / name / "run.json", dict(config=cfg, args={"seed": 42}))
    row = dict(block=0, block_idx=0, day_idx=0, day=("d",), sentence="cold",
               spikes=np.ones((17, 512), dtype="f"))
    cache = tmp_path / "cache.h5"
    t12_data.save_cache({"train": [dict(row, sentence="hot")], "val": [row], "test": [row]},
                        cache, dataset="brandman_2024_text")
    with h5py.File(cache, "a") as f:
        del f["test"]  # validation paths must work without a test group
    args = list(map(str, ["--device", "cpu", "--dtype", "fp32", "--results-root", tmp_path/"meta",
                          "--ckpt-root", tmp_path/"weights", "--hf-root", snap.parent, "--cache", cache,
                          "--max-tokens", "2", "--val-only"]))
    monkeypatch.setattr(cm, "bit_g2p", lambda: None)
    stress.main([*args, "--run", "diff", "--compare-run", "ar", "--out", str(tmp_path/"stress"),
                 "--perturbations", "clean,noise:0.5,rot4x:30,chdrop:0.4", "--n-boot", "10"])
    report = json.loads((tmp_path/"stress/summary.json").read_text())
    assert len(report["levels"]) == 4 and report["nll_scorer"].startswith("Aero-1-Audio")
    assert all(x["b"]["overall"]["n"] == 1 for x in report["levels"].values())
    streaming.main([*args, "--diffusion-run", "diff", "--ar-run", "ar", "--out", str(tmp_path/"stream"),
                    "--chunk-ms", "320", "--remask-thresh", "0.5"])
    report = json.loads((tmp_path/"stream/summary.json").read_text())
    expected_policies = {"window_4", "window_8", "window_16", "lag_0", "lag_1", "lag_2"}
    assert set(report["diffusion"]["320"]) == expected_policies
    assert set(report["ar"]["320"]) == expected_policies
    record = json.loads((tmp_path/"stream/ar/chunk_320.jsonl").read_text())
    assert record["first_draft_events"] == record["policies"]["lag_0"]["events"]
    assert record["policies"]["lag_1"]["events"][-1]["time_ms"] == 340
