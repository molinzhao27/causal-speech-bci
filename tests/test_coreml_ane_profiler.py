"""CPU fixtures for the Core ML placement, parity and historical replay harness."""
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"scripts")]
import bench_coreml_v2d as bench
import build_v2d_small_arch_ckpt as stub
from bit_experiments import coreml_ane_profiler as prof, textmetrics as tm
from test_causal_fettuccine_whisper import _make_tiny_backbone


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def test_small_architecture_fixture_roundtrip(tmp_path, monkeypatch):
    # Avoid a network or billion-byte write in unit tests. The fixture builder
    # pins the already-downloaded public backbone and saves only learned tensors.
    from huggingface_hub import try_to_load_from_cache

    cached = try_to_load_from_cache(stub.HF_MODEL, "model.safetensors", revision=stub.REVISION)
    if not isinstance(cached, str) or not stub.BASE.joinpath("run.json").exists():
        pytest.skip("Real Small backbone and historical run metadata are required")
    monkeypatch.setattr(stub, "snapshot_download", lambda *a, **k: str(Path(cached).parent))
    out = tmp_path/"fixture"
    info = stub.build(out)
    actual_info = json.loads((out/"run.json").read_text())
    payload, _ = stub.fd.load_checkpoint(out/"BEST.pt")
    assert actual_info == info and payload["config"] == info["config"]
    assert not (out/"backbone").is_symlink() and not (out/"backbone/model.safetensors").is_symlink()
    assert info["is_architecture_stub"] is True and payload["is_architecture_stub"] is True
    assert payload["epoch"] == -1 and info["trained_epochs"] == 0
    assert info["manifest"]["past"] == list(range(34))
    assert info["parameter_counts"]["total"] == 258_197_477
    assert info["parameter_counts"]["deployed_including_ctc_heads"] == 253_575_141
    assert info["parameter_counts"]["deployed"] == 253_543_612
    model, _ = stub.cw.load_causal_model(out)
    stub.cw.restore(model, payload["model"])
    assert len(model.state_dict()) == info["roundtrip_state_tensors"]
    for key, param in stub.cw.learned_parameters(model):
        assert torch.equal(param, payload["model"][key])
        if key.endswith(".b.weight") or key.startswith("day_input."):
            assert torch.count_nonzero(param) > 0
    with pytest.raises(FileExistsError):
        stub.build(out)


def test_exact_causality_checks_every_frame_and_output():
    x = np.random.default_rng(1).normal(size=(192, 5)).astype("float32")
    cuts = (1, 15, 16, 48, 96, 160)
    result = prof.verify_causality_l0(lambda raw: {"hidden": raw.cumsum(0), "blank": raw[:, 0]},
                                      x, cuts)
    assert result["max_abs_diff"] == 0.0
    assert prof.verify_causality_l0(lambda raw: (torch.tensor(raw, requires_grad=True), raw[:, 0]),
                                   x, cuts)["max_abs_diff"] == 0.0
    with pytest.raises(AssertionError, match="blank"):
        prof.verify_causality_l0(lambda raw: {"hidden": raw, "blank": np.roll(raw[:, 0], -1)}, x, cuts)
    with pytest.raises(ValueError, match="past and a future"):
        prof.verify_causality_l0(lambda raw: raw, x, (len(x),))
    with pytest.raises(AssertionError, match="finite"):
        prof.verify_causality_l0(lambda raw: np.full_like(raw, np.nan), x)


def test_precision_metrics_and_quantized_leak_tolerance():
    x = np.zeros((48, 4), np.float32)
    leak = lambda raw: raw + np.roll(raw, -1, axis=0)*1e-8
    result = prof.verify_causality_l0(leak, x, [15, 31], atol=1e-6)
    assert 0 < result["max_abs_diff"] <= 1e-6
    with pytest.raises(AssertionError, match="max_abs_diff"):
        prof.verify_causality_l0(leak, x, [15, 31])
    with pytest.raises(ValueError, match="shape"):
        prof.verify_pytorch_parity(x, x.T)
    result = prof.verify_pytorch_parity({"hidden": np.array([1., 2.]), "zero": np.zeros(1)},
                                        {"hidden": np.array([2., 4.]), "zero": np.zeros(1)})
    assert result["hidden"]["cosine_similarity"] == pytest.approx(1.)
    assert result["hidden"]["max_abs_diff"] == 2. and result["zero"]["cosine_similarity"] == 1.


def test_corpus_wer_cer_share_repository_normalization():
    refs = ["Oh, CAN'T re- do 123 it?!", "A", "long-enough line of four words."]
    pt = ["oh can't re do it", "a", "long-enough line of four words"]
    ml = ["Oh, can't re- do IT.", "", "long-enough LINE of words"]
    rows = [dict(reference=r, pytorch=p, coreml=c) for r, p, c in zip(refs, pt, ml)]
    metric = prof.paired_text_metrics(rows)
    for k, hyps in (("pytorch", pt), ("coreml", ml)):
        assert metric[k]["wer"] == tm.wer(refs, hyps)
        assert metric[k]["cer"] == tm.cer(refs, hyps)
    assert metric["delta_pp"] == pytest.approx(100*(tm.wer(refs, ml)-tm.wer(refs, pt)))


def test_sizes_count_each_package_once_and_sidecars(tmp_path):
    packages = []
    for name in ("Encoder", "Decoder"):
        p = tmp_path/(name+".mlpackage")
        (p/"Data/weights").mkdir(parents=True)
        (p/"Data/weights/weight.bin").write_bytes(bytes(100))
        (p/"Data/model.mlmodel").write_bytes(bytes(20))
        packages.append(p)
    (tmp_path/"day_affines.bin").write_bytes(bytes(12))
    (tmp_path/"bundle_manifest.json").write_text("{}")
    for item in (tmp_path, [*packages, packages[0]]):
        result = prof.measure_package_sizes(item)
        assert result["combined_bundle_bytes"] == 254
        assert len(result["packages"]) == 2
        for package in result["packages"].values():
            assert package["model_mlmodel_mb"] == 20/1e6 and package["weights_mb"] == 100/1e6


def test_latency_warmups_and_state_reset():
    calls = []
    r = prof.benchmark_latency(lambda: calls.append("timed"), 2, 4, prepare=lambda: calls.append("reset"))
    assert calls == ["reset", "timed"]*6
    assert 0 <= r["min_ms"] <= r["p50_ms"] <= r["p90_ms"] <= r["p95_ms"] <= r["p99_ms"]
    assert r["rss_metric"] in ("process_rss", "process_peak_rss")
    with pytest.raises(ValueError):
        prof.benchmark_latency(lambda: None, iters=0)


@pytest.fixture(scope="module")
def tiny_packages(tmp_path_factory):
    if sys.platform != "darwin":
        pytest.skip("Core ML placement requires macOS")
    ct = pytest.importorskip("coremltools")
    from coremltools.converters.mil import Builder as mb

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 8))], opset_version=ct.target.iOS18)
    def layer(x):
        return mb.relu(x=x, name="positive")

    tmp = tmp_path_factory.mktemp("mlplan")
    single, multi = (tmp/n for n in ("one.mlpackage", "two.mlpackage"))
    converted = ct.convert(layer, minimum_deployment_target=ct.target.iOS18, skip_model_load=True,
                           compute_units=ct.ComputeUnit.CPU_ONLY)
    converted.save(str(single))
    desc = ct.utils.MultiFunctionDescriptor()
    for name in ("first", "second"):
        desc.add_function(str(single), "main", name)
    desc.default_function_name = "first"
    ct.utils.save_multifunction(desc, str(multi))
    return single, multi


def test_real_compute_plan_single_and_nondefault_multifunction(tiny_packages):
    single, multi = tiny_packages
    model_file = next(multi.rglob("model.mlmodel"))
    original = hashlib.sha256(model_file.read_bytes()).hexdigest()
    reports = [prof.profile_compute_plan(single, "CPU_ONLY")]
    grouped = prof.profile_compute_plans(multi, ["CPU_ONLY"], ["first", "second"])["CPU_ONLY"]
    reports.extend(grouped.values())
    assert set(grouped) == {"first", "second"}
    for report in reports:
        assert report["op_counts"]["CPU"] > 0
        assert report["cpu_cost_pct"] == pytest.approx(100.)
        assert report["op_pct"]["CPU"] == 100.
        ranking = report["top_non_ane_ops"]
        assert len(ranking) and ranking[0]["preferred_device"] == "CPU"
        assert all(row["output_name"] and row["supported_devices"] for row in ranking)
        costs = [row["estimated_cost"] for row in ranking if row["estimated_cost"] is not None]
        assert costs == sorted(costs, reverse=True)
    assert hashlib.sha256(model_file.read_bytes()).hexdigest() == original
    with pytest.raises(ValueError, match="Unknown function"):
        prof.profile_compute_plan(multi, "CPU_ONLY", "missing")


def test_standalone_cli_writes_plan_and_ledger(tiny_packages, tmp_path):
    enc, dec = tiny_packages
    args = bench.parser().parse_args(["--val-only", "--encoder", str(enc), "--decoder", str(dec),
               "--stages", "sizes,plans", "--plan-units", "CPU_ONLY", "--compute-units", "CPU_ONLY",
               "--out", str(tmp_path/"out")])
    result = bench.run(args)
    stored = json.loads((args.out/"report.json").read_text())
    assert stored == result
    assert {"first", "second"} <= result["plans"]["CPU_ONLY"].keys()
    assert len((args.out/"ledger_row.md").read_text().strip().split("|")) == 14
    with pytest.raises(SystemExit):
        bench.parser().parse_args(["--out", "unused"])


def test_historical_val_scope_on_real_cache():
    cache_path = ROOT/"data/processed/t15_b2t25_cache.h5"
    if not cache_path.exists() or not stub.BASE.joinpath("run.json").exists():
        pytest.skip("Historical validation cache not installed")
    manifest = json.loads((stub.BASE/"run.json").read_text())["manifest"]
    seen = []
    def decode(x, day, mode):
        seen.append((x.shape, day, mode))
        return "test"
    result = prof.eval_t15_val_wer(cache_path, manifest, decode, decode, val_only=True,
                                  max_trials=2, is_architecture_stub=True)
    assert len(seen) == 2*3*2
    assert result["n_trials"] == 2 and not result["trained_full_cohort"]
    assert all(k[0][1] == 512 and 0 <= k[1] < 34 for k in seen)
    assert all(r["delta_pp"] == 0 for r in result["modes"].values())
    with pytest.raises(ValueError, match="val_only"):
        prof.eval_t15_val_wer(cache_path, manifest, decode, decode, val_only=False)
    with h5py.File(cache_path) as store, pytest.raises(ValueError, match="manifest"):
        prof.historical_validation(store, dict(manifest, val_index_sha256="wrong"))


@pytest.fixture
def t15_val_cache(tmp_path):
    # Only validation exists. Four T15 training days have no validation trials.
    path = tmp_path / "validation.h5"
    historical = np.resize([*range(1, 28), 29, 30, 31], 535)
    tail = np.resize(np.arange(34, 45), 178)
    days = np.random.default_rng(45).permutation(np.r_[historical, tail])
    with h5py.File(path, "w") as cache:
        cache.attrs["dataset"] = "brandman_2024_text"
        val = cache.create_group("val")
        val["day_idx"] = days
        val["day"] = [json.dumps([2024, 1 + int(day) // 28, 1 + int(day) % 28]) for day in days]
        val["block"] = np.ones(len(days), dtype=int)
        val["offsets"] = np.arange(len(days) + 1)
        val.create_dataset("spikes", shape=(len(days), 512), dtype="<f4")
        val["sentence"] = ["go"] * len(days)
        digest = bench.fd.CacheSplit(cache, "val").signature()
    return path, digest


@pytest.mark.parametrize("n_days,limit,n,full", [(34, 0, 535, True), (45, 0, 713, True), (45, 535, 535, False)])
def test_checkpoint_validation_cohort(t15_val_cache, n_days, limit, n, full):
    path, digest = t15_val_cache
    days = list(range(n_days))
    manifest = dict(past=days, val_index_sha256=digest)
    bundle = dict(split="val", day_affines=dict(day_ids=days))

    def decode(x, day, mode):
        assert x.shape == (1, 512) and day in days
        return "go"

    result = prof.eval_t15_val_wer(path, manifest, decode, decode, val_only=True, modes=["greedy"],
                                   max_trials=limit, bundle_manifest=bundle)
    assert result["cohort_trials"] == (713 if n_days == 45 else 535)
    assert result["n_trials"] == n
    assert result["full_cohort"] is full and result["trained_full_cohort"] is full
    rows = result["modes"]["greedy"]["rows"]
    with h5py.File(path) as cache:
        ordered = np.flatnonzero(cache["val/day_idx"][:] < n_days)[:limit or None].tolist()
    assert [r["trial"] for r in rows] == ordered
    assert len({r["day"] for r in rows}) == (41 if n_days == 45 else 30)
    row = bench.ledger_row(dict(iteration=1, compute_units="CPU_ONLY", export_provenance_verified=True, wer=result))
    assert f"{n}/{result['cohort_trials']} val" in row


def test_validation_rejects_mismatched_export_days(t15_val_cache):
    path, digest = t15_val_cache
    days = list(range(45))
    with h5py.File(path, "r") as cache:
        for wrong_days in (days[:34], days[::-1], days[:-1] + [43]):
            with pytest.raises(ValueError, match="day IDs"):
                prof.historical_validation(cache, dict(past=days, val_index_sha256=digest),
                                           dict(split="val", day_affines=dict(day_ids=wrong_days)))


class TorchRuntime:
    """Independent full-prefix FP32 implementation of the package's stateful logits ABI."""
    def __init__(self, model):
        self.model = model

    def reset(self, day):
        self.raw = []
        self.day = day
        self.parents_seen = []

    def causal_step(self, chunk, ingest=True):
        self.raw.append(torch.tensor(chunk))
        raw = torch.cat(self.raw)
        self.enc = self.model.encode([raw], day_ids=[self.day])
        h = self.enc.last_hidden_state[:, -len(chunk):]
        return dict(encoder_hidden=h.numpy(), ctc_blank_prob=self.model.ctc_head(h).softmax(-1)[:, :, 0].numpy(),
                    chunk_cross_k=h[:, None].numpy(), chunk_cross_v=h[:, None].numpy())

    def pass2_bidir(self, spikes):
        self.enc = self.model.encode([torch.from_numpy(spikes)], bidirectional=True, day_ids=[self.day])
        return dict(encoder_hidden=self.enc.last_hidden_state.numpy())

    def logits(self, ids):
        return self.model.whisper(encoder_outputs=self.enc, decoder_input_ids=torch.tensor([ids])).logits[0, -1].numpy()

    def prefill(self, token_ids):
        self.slots = [list(token_ids) for _ in range(3)]
        return self.logits(self.slots[0])

    def decode_step_b1(self, token, position):
        assert len(self.slots[0]) == position
        self.slots[0].append(token)
        return self.logits(self.slots[0])

    def decode_step_b3(self, tokens, parent_indices, position):
        self.parents_seen.append(parent_indices)
        self.slots = [self.slots[i] + [t] for i, t in zip(parent_indices, tokens, strict=True)]
        assert all(len(slot) == position+1 for slot in self.slots)
        return np.stack([self.logits(ids) for ids in self.slots])


class Words:
    prefix_tokens = [102, 103, 104]

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(chr(ord("a")+i%26) for i in ids)


@torch.inference_mode()
def test_stateful_search_and_hysteresis_match_full_prefix_fp32():
    torch.manual_seed(52)
    ref = bench.cw.CausalFettuccineWhisper(_make_tiny_backbone(encoder_layers=1, decoder_layers=1),
          widths=(16, 8, 8, 8), in_channels=16, stop_mode="nocaptions", wait_token_id=105,
          unet_causal_mode="frame_ln", prefix_sink_bins=4, dual_mask_bidir_prob=.15,
          max_source_positions=64).eval()
    ref.configure("zero_shot", "off")
    runtime = TorchRuntime(ref)
    manifest = dict(prefill_len=4, pass2_max_bins=32)
    pt, ml = [bench.Replay(ref, Words(), manifest, flush_bins=24, max_tokens=6, runtime=r)
              for r in (None, runtime)]
    raw = np.random.default_rng(11).normal(size=(75, 16)).astype(np.float32)
    # 60 neural bins including a partial final quantum after the streaming cap.
    for mode, signal in (("greedy", raw), ("beam3", raw), ("pass2", raw), ("pass2", raw[:31])):
        assert pt.transcript(signal, 0, mode) == ml.transcript(signal, 0, mode)
        if mode == "beam3":
            assert runtime.parents_seen
    assert ml.revision_fallbacks == pt.revision_fallbacks == 1
    pt.reset(0)
    ml.reset(0)
    pt.append(raw[:16])
    ml.append(raw[:16])
    args = ([0, 0], pt.prompt, [[2, 3]]*2, [[4], [5, 6]], [105]*2)
    assert pt.decoder.score_tails_from_encoder(pt.encoded, *args) == pytest.approx(
        ml.decoder.score_tails_from_encoder(ml.encoded, *args), abs=1e-5)
    result = bench.parity_checks(pt, ml, raw[:32], 0)
    assert result["causality"]["max_abs_diff"] == 0.
    assert all(r["max_abs_diff"] < 1e-5 for r in result["numerical"].values())


@pytest.mark.skipif(sys.platform != "darwin", reason="CPU Core ML execution requires macOS")
@torch.inference_mode()
def test_six_function_runtime_cpu_end_to_end(tmp_path, monkeypatch):
    from bit_experiments.coreml_ane_v2d import export_bundle
    torch.manual_seed(37)
    model = bench.cw.CausalFettuccineWhisper(_make_tiny_backbone(encoder_layers=1, decoder_layers=1),
        widths=(16, 8, 8, 8), in_channels=128, stop_mode="nocaptions", wait_token_id=105,
        max_source_positions=64, prefix_sink_bins=4, dual_mask_bidir_prob=.15,
        unet_causal_mode="frame_ln", day_input_mode="shift_scale_ortho", day_ids=[2]).eval()
    model.configure("zero_shot", "off")
    m = dict(checkpoint_sha256="tiny", val_index_sha256="split", is_architecture_stub=True)
    export_bundle(model, tmp_path/"original", {}, m, arch_variant="baseline_rank3", attn_impl="matmul4d",
                  pass2_bins=32, prefill_len=8, cache_size=32)
    raw = torch.randn(31, 128)
    class Split:
        days = [2]
        def spikes(self, index):
            return raw
        def reference(self, index):
            return "short cue"
    monkeypatch.setattr(prof, "historical_validation", lambda *args: (Split(), [0]))
    manifest = dict(val_index_sha256="split")
    info = dict(settings={"final_flush_pad_ms": 40, "hf_model": "tiny"}, manifest=manifest, is_architecture_stub=True)
    monkeypatch.setattr(bench, "read_reference", lambda _: (model, Words(), info, "tiny"))
    data = tmp_path/"cache.h5"
    with h5py.File(data, "w"):
        pass
    args = bench.parser().parse_args(["--bundle", str(tmp_path/"original"), "--val-only",
            "--checkpoint", "tiny", "--data", str(data), "--out", str(tmp_path/"report"),
            "--stages", "sizes,parity,latency,wer", "--iters", "1", "--warmup", "0",
            "--compute-units", "CPU_ONLY", "--max-tokens", "4"])
    report = bench.run(args)
    assert report["parity"]["causality"]["passed"]
    assert all(row["cosine_similarity"]>.99 for row in report["parity"]["numerical"].values())
    assert set(report["wer"]["modes"]) == {"greedy", "beam3", "pass2"}
    assert report["wer"]["n_trials"] == 1 and not report["wer"]["full_gate_eligible"]
    assert all(report["latency"][k]["mean_ms"] > 0 for k in ("prefill", "decode_step_b1", "decode_step_b3",
               "causal_step", "full_chunk", "pass2_turn"))
    # Repeat numerical checks with just the bare packages. Seed and daily affine
    # sidecars are reconstructed from the FP32 reference into a temporary view.
    bare = tmp_path/"bare"
    bare.mkdir()
    args.encoder = bare/"e.mlpackage"
    args.decoder = bare/"d.mlpackage"
    args.encoder.symlink_to(args.bundle/"CausalV2dEncoder.mlpackage")
    args.decoder.symlink_to(args.bundle/"WhisperV2dDecoder.mlpackage")
    args.bundle = None
    args.stages = "parity"
    with bench.bundle_view(args, model) as (directory, recovered, _, verified):
        assert recovered["schema_version"] == 2 and not verified
        assert recovered["functions"]["decode_step_b3"]["inputs"]["parent_matrix"]["shape"] == [3, 3]
        with np.load(directory/"sink_states.npz") as sidecar:
            np.testing.assert_array_equal(sidecar["dec_embed_positions"],
                                          model.whisper.model.decoder.embed_positions.weight.numpy())
            np.testing.assert_array_equal(sidecar["enc_embed_positions"],
                                          model.whisper.model.encoder.embed_positions.weight.numpy())
            np.testing.assert_array_equal(sidecar["mode_embedding"], model.mode_embedding.weight.numpy())
    second = bench.run(args)
    assert second["parity"]["causality"]["passed"] and not second["export_provenance_verified"]
    assert all(row["cosine_similarity"]>.99 for row in second["parity"]["numerical"].values())
