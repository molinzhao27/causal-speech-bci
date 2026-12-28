"""Validation-only causal search, checkpoint and chronological input regressions."""

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import build_lora_soup as soup
import eval_days39_44_unsup_adapt as adapt
import eval_wer2_causal as causal
from test_causal_fettuccine_train import make_tiny_whisper
from test_causal_fettuccine_whisper import TINY_WIDTHS, _make_tiny_backbone

from bit_experiments import causal_fettuccine_whisper as cw
from bit_experiments import whisper_ensemble as we


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("depth,tap", [(12, 6), (24, 12)])
def test_head_parity(depth, tap):
    model = cw.CausalFettuccineWhisper(
        _make_tiny_backbone(encoder_layers=depth),
        TINY_WIDTHS,
        in_channels=16,
        max_source_positions=68,
        prefix_sink_bins=4,
        unet_causal_mode="frame_ln",
        inter_ctc_layer=tap,
    )
    model.configure("zero_shot", "off")
    model.eval()
    enc = model.encode([torch.randn(33, 16), torch.randn(16, 16)], apply_jitter=False)
    heads = we.sirloin_ctc(model, enc, row=1)
    assert torch.equal(heads[f"L{depth}"], model.ctc_head(enc.last_hidden_state[1, 4:20]).float().log_softmax(-1))
    assert torch.equal(heads[f"L{tap}"], model.inter_ctc_head(enc.inter_hidden[1, :16]).float().log_softmax(-1))


def row(i=0):
    return dict(
        split="train",
        trial=i,
        day=0,
        bins=32,
        texts=["one", "two"],
        paths=[[1], [2]],
        beam={"C32": [0, 1], "R32": [1, 0]},
        lp={"C": [-1.0, -2.0], "R": [-2.0, -1.0], "bg": [-1.0, -1.0], "bgR": [-1.0, -1.0]},
        ctc={"L6": [-1.0, -2.0], "L12": [-2.0, -1.0]},
    )


@pytest.mark.parametrize("name", ["F", "T", "X0", "ET", "EM", "ER", "E"])
@pytest.mark.parametrize("key", ["beam", "lp"])
def test_injected_offline_rejected(name, key):
    r = row()
    r[key][name + ("32" if key == "beam" else "")] = [1, 0]
    with pytest.raises(ValueError):
        causal.validate_row(r, ("C", "R"))
    with pytest.raises(ValueError):
        causal.step_weights(("C", name))


def test_archive_projection_excludes_abandoned_paths_and_scores():
    r = row()
    r["beam"].update(C32=[1], R32=[1], F8=[0], T32=[0], X032=[0], E=[0], EM=[0])
    r["lp"].update(F=[1000.0, 20.0], T=[1.0, 1.0], X0=[200.0, 1.0])
    r["span"] = {"indices": [0, 1]}
    r["ctc"]["aux"] = [100.0, 1.0]
    projected = causal.strip_archived(r, ("C", "R"))
    assert projected["texts"] == ["two"] and projected["beam"] == {"C32": [0], "R32": [0]}
    assert set(projected["lp"]) == {"C", "R", "bg", "bgR"}
    assert "span" not in projected and "aux" not in projected["ctc"]
    _, d = causal.rank_data([projected], ("C",), {})
    assert d.path0.tolist() == [-2.0]
    assert causal.BOUNDS["C"] == (-0.75, 1.0)


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"causal": False},
        {"causal": "true"},
        {"models": [{"causal": False}]},
        {"models": [{"causal": True}, {}]},
        {"causal": True, "bidirectional": True},
        {"causal": True, "adapt_days39_44": {"mode": "offline"}},
    ],
)
def test_reject_ctc(bad):
    with pytest.raises(ValueError):
        causal.check_ctc(dict(val_only=True, **bad))
    causal.check_ctc(dict(val_only=True, models=[{"causal": True}]))


def test_train_only_fit_and_active_votes():
    rows = [row(i) for i in range(30)]
    meta = dict(calibration=list(range(30)), cal_labels={str(i): "one " + chr(97 + i % 26) for i in range(30)})
    fit = causal.fit_ranker(rows, meta, ("C",), {})
    assert set(fit["oof_edits"]) == {"False", "True"}
    assert "R" not in fit["names"] and "bgR" not in fit["names"]
    assert not causal.teacher_agreement(rows[0], ("C",))
    assert causal.teacher_agreement(rows[0], ("C", "R"))["two"] == 1.0
    assert causal.step_weights(("C", "R", "M")) == dict(C=6 / 13, R=3 / 13, M=4 / 13)
    assert causal.step_weights(("C", "R"), "C=1,R=1") == dict(C=0.5, R=0.5)
    with pytest.raises(ValueError):
        causal.step_weights(("C", "R"), "C=1,F=1")
    rows[0]["split"] = "val"
    with pytest.raises(ValueError):
        causal.fit_ranker(rows, meta, ("C",), {})


def test_exact_fold_svd_and_skew():
    states = []
    for sign in (-1, 1):
        states.append(
            {
                "proj.a.weight": sign * torch.tensor([[1.0, 2.0]], dtype=torch.double),
                "proj.b.weight": sign * torch.tensor([[2.0], [3.0]], dtype=torch.double),
                "day_input.maps.0.skew_raw": torch.tensor([[0.0, 5.0], [1.0, 9.0]]) + sign * 10.0,
                "bias": torch.tensor([2.0 + sign]),
                "count": torch.tensor(1),
            }
        )
    delta = soup.mean_delta(states, "proj")
    naive = torch.stack([s["proj.b.weight"] for s in states]).mean(0) @ torch.stack(
        [s["proj.a.weight"] for s in states]
    ).mean(0)
    assert not torch.equal(delta, naive)
    svd = soup.soup_state(states, mode="svd")
    torch.testing.assert_close(svd["proj.b.weight"] @ svd["proj.a.weight"], delta)
    assert torch.equal(svd["day_input.maps.0.skew_raw"], torch.tensor([[0.0, 2.0], [-2.0, 0.0]]))
    backbone = torch.nn.Module()
    backbone.proj = torch.nn.Linear(2, 2, bias=False, dtype=torch.double)
    before = backbone.proj.weight.detach().clone()
    folded = soup.soup_state(states, mode="fold", backbone=backbone)
    assert torch.equal(backbone.proj.weight, before + delta)
    assert not folded["proj.a.weight"].any() and not folded["proj.b.weight"].any()
    assert folded["bias"].item() == 2
    for value in (torch.tensor(2), torch.tensor(1.0), torch.tensor([1])):
        with pytest.raises(ValueError):
            soup.soup_state([states[0], dict(states[1], count=value)], mode="svd")


@pytest.mark.parametrize("mode", ["fold", "svd"])
def test_restored_soup_frame_jacobian(tmp_path, mode, monkeypatch):
    base = tmp_path / "source"
    make_tiny_whisper(base)
    manifest = dict(past=list(range(45)), future=[], train_index_sha256="train", val_index_sha256="val")
    monkeypatch.setattr(causal, "ALL45", causal.phase.fingerprint(manifest))
    info = dict(
        model_kind="causal_fettuccine_whisper",
        causal_unet=True,
        lookahead_bins=0,
        manifest=manifest,
        dataset="brandman_2024_text",
        n_train=8072,
        in_channels=512,
        max_source_positions=64,
        config=dict(
            unet_causal_mode="frame_ln_stationary",
            lora_rank=2,
            lora_targets="attn_cross_all",
            adapter_widths=TINY_WIDTHS,
            prefix_sink_bins=4,
        ),
        settings=dict(hf_model=str(base), init_from_ckpt_sha256="a" * 64),
    )
    paths = []
    for i in range(2):
        directory = tmp_path / str(i)
        directory.mkdir()
        (directory / "run.json").write_text(json.dumps(info))
        model, _ = cw.load_causal_model(directory)
        state = cw.learned_state(model)
        for k, v in state.items():
            if k.endswith(".b.weight"):
                v.normal_(std=0.02)
        paths.append(directory / "FINAL_EMA.pt")
        torch.save(dict(manifest=manifest, model=state), paths[-1])
    out = tmp_path / mode
    report = soup.build(paths, out, mode, verify=True)
    assert report["causality"]["future_grad_max"] == 0.0
    assert report["causality"]["observed_grad_min"] > 0
    assert report["causality"]["incremental_max_abs"] < 1e-5
    assert (out / "backbone").is_symlink() == (mode == "svd")
    info["settings"]["init_from_ckpt_sha256"] = "b" * 64
    (directory / "run.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="parent"):
        soup.build(paths, tmp_path / "different", mode)


@pytest.mark.parametrize("transform", [adapt.mm_causal_day, adapt.causal_day_hierarchical_adapt])
def test_day_memory_is_strictly_past(transform):
    trials = [torch.randn(600, 4) + 5 for _ in range(6)]
    # Turns 0 and 1 span a block boundary on the same recording day.
    days = [39, 39, 39, 40, 40, 40]

    def run(xs):
        return transform(xs, days, torch.zeros(4), torch.ones(4))

    out = run(trials)
    for i in (0, 3):
        assert torch.equal(out[i], trials[i])
        assert not torch.equal(out[i + 1], trials[i + 1])
    for cut in range(1, len(days)):
        changed = run(trials[:cut] + [torch.randn_like(x) * 100 for x in trials[cut:]])
        assert max((a - b).abs().max().item() for a, b in zip(changed[:cut], out[:cut])) == 0.0
    changed = run([x * 100 for x in trials[:3]] + trials[3:])
    assert all(torch.equal(a, b) for a, b in zip(out[3:], changed[3:]))


def test_archived_smoke(tmp_path):
    work = causal.phase.OUT / "_phase0_work"
    if not (work / "matched/shard-0.jsonl").exists():
        pytest.skip("Local archived calibration shards unavailable")
    causal.main(["--stage", "combine-archived", "--val-only", "--allow-missing-w8", "--out-dir", str(tmp_path)])
    ledger = json.loads((tmp_path / "reproducibility_ledger.jsonl").read_text())
    assert set(ledger["results"]) == {"C32", "C32+R32", "C32+R32+M32"}
    assert ledger["models"] == causal.ARCHIVED
    for result in ledger["results"].values():
        assert result["words"] == 4675
        assert not set(result["fit"]["names"]) & {"F", "T", "bgT", "span", "aux"}


def test_causal_beam_uses_only_active_encoders(monkeypatch):
    from test_causal_fettuccine_whisper import TINY_PROMPT
    from test_whisper_ensemble import tiny

    class Tokenizer:
        prefix_tokens = TINY_PROMPT

        @staticmethod
        def batch_decode(paths, **kwargs):
            return ["one" if p else "" for p in paths]

    experts = {}
    for k in ("C", "R"):
        model = tiny(True, inter=True)
        experts[k] = causal.phase.Expert(model, Tokenizer(), None, k, we.ProjectedDecoder.silence(model))
    monkeypatch.setattr(we, "ctc_targets", lambda texts, classes: [[1] for _ in texts])
    weights = causal.step_weights(experts)
    r = causal.generate_case(experts, weights, torch.randn(32, 16), 0, "val", 0)
    assert set(r["beam"]) == {"C32", "R32", "E_causal"}
    assert set(r["lp"]) == {"C", "bg", "R", "bgR"}
    experts["R"].model.lookahead_bins = 16
    with pytest.raises(ValueError, match="Noncausal"):
        causal.generate_case(experts, weights, torch.randn(32, 16), 0, "val", 0)


def test_synthetic_fresh_combine_verify_with_all_caches(tmp_path, monkeypatch):
    work = tmp_path / "_causal_work"
    work.mkdir()
    wave = tmp_path / "wave.json"
    wave.write_text("{}")
    trials = [dict(day=d, bins=32, text=["one"]) for d in (0, 39)]
    monkeypatch.setattr(
        causal.phase,
        "wave4",
        lambda _: dict(
            capacity=dict(packs=dict(w8=dict(tokenizerSHA256="fixture"))),
            ledger=dict(trials=trials),
        ),
    )
    monkeypatch.setattr(causal.phase, "NUM_VAL", 2)
    monkeypatch.setattr(causal, "check_cohort", lambda m, w: None)
    ids = list(range(15))
    meta = dict(
        calibration=ids,
        cal_labels={str(i): "one " + chr(97 + i) for i in ids},
        val_only=True,
        workers=1,
        split_sha256="fixture",
        seen_ids=[1],
    )
    causal.phase.write_json(work / "cohort.json", meta)
    info = dict(
        causal=True,
        models=dict(C="a" * 64, R="b" * 64),
        code=causal.code_hashes(),
        tokenizer=dict(C=causal.EN, R=causal.EN),
    )
    info["signature"] = causal.phase.fingerprint(info)
    causal.phase.write_json(work / "model-0.json", info)
    rows = [row(i) for i in ids] + [dict(row(i), split="val", day=t["day"]) for i, t in enumerate(trials)]
    with (work / "shard-0.jsonl").open("w") as f:
        for r in rows:
            r["beam"]["E_causal"] = [0, 1]
            r["signature"] = info["signature"]
            print(json.dumps(r), file=f)
    ctc = tmp_path / "ctc.json"
    causal.phase.write_json(
        ctc,
        dict(
            val_only=True,
            models=[dict(causal=True)],
            trials=[dict(split=r["split"], trial=r["trial"], texts=r["texts"], norm_sub=[-2.0, -1.0]) for r in rows],
        ),
    )
    lm = tmp_path / "spoken.json"
    causal.phase.write_json(
        lm,
        dict(
            model_key="spoken_qwen2b_w4e8",
            val_only=True,
            weight_bytes=1_900_000_000,
            text_scores={"one": -1.0, "two": -2.0},
        ),
    )
    directory = work / "crosslm"
    models = {}
    for key, name in list(causal.phase.CROSS_FAMILY_CATALOG.items())[:5]:
        path = directory / (key + ".json")
        causal.phase.write_json(
            path,
            dict(
                model_id=name,
                model_key=key,
                batch_parity_diff=0.0,
                text_scores={"one": -1.0, "two": -2.0, "unused": 900.0},
            ),
        )
        models[key] = dict(filename=path.name, sha256=causal.phase.file_sha256(path))
    w8 = tmp_path / "w8.jsonl"
    w8.write_text('{"key": "one", "lp": -1.0}\n{"key": "two", "lp": -2.0}\n', encoding="utf-8")
    causal.phase.write_json(
        tmp_path / "w8_check.json",
        dict(weight_sha256=causal.phase.W8_SHA, count=2, format="sentPeriod", checks={"max": 0.0}, tokenizer_sha256="fixture"),
    )
    causal.phase.write_json(directory / "manifest.json", dict(val_only=True, models=models))
    args = [
        "--val-only",
        "--wave4",
        str(wave),
        "--out-dir",
        str(tmp_path),
        "--w8-cache",
        str(w8),
        "--cross-family",
        "--cross-family-models",
        ",".join(models),
        "--spoken-qwen2b-w4e8",
        str(lm),
        "--extra-ctc-json",
        "gru=" + str(ctc),
    ]
    for stage in ("combine", "verify"):
        causal.main([*args, "--stage", stage])
    ledger = [json.loads(line) for line in (tmp_path / "reproducibility_ledger.jsonl").read_text().splitlines()]
    assert [r["stage"] for r in ledger] == ["combine", "verify"]
    assert ledger[0]["frozen_sha256"] == ledger[1]["frozen_sha256"]
    results = ledger[1]["results"]
    assert "ctc_gru" in results["C32+R32+E_causal"]["fit"]["names"]
    assert "family" not in results["spoken_qwen2b_w4e8"]["fit"]["names"]
    (tmp_path / "causal_frozen.json").write_text("{}")
    with pytest.raises(ValueError, match="Frozen"):
        causal.main([*args, "--stage", "verify"])


@pytest.mark.parametrize(
    "change",
    [
        dict(lookahead_bins=16),
        dict(causal_unet=False),
        dict(model_kind="teacher"),
        dict(unet_causal_mode="block"),
        dict(extra_day_ids=[45]),
        dict(n_train=8073),
    ],
)
def test_bad_run_metadata_rejected(change, monkeypatch):
    manifest = {"past": list(range(45))}
    monkeypatch.setattr(causal, "ALL45", causal.phase.fingerprint(manifest))
    info = dict(
        model_kind="causal_fettuccine_whisper",
        causal_unet=True,
        lookahead_bins=0,
        unet_causal_mode="frame_ln",
        dataset="brandman_2024_text",
        in_channels=512,
        n_train=8072,
        manifest=manifest,
    )
    causal.check_run(info)
    with pytest.raises(ValueError):
        causal.check_run(info | change)
