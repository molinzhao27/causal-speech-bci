"""Validation protocol tests that do not require a physical phone."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "mobile" / "iphone_causal_bci" / "Verification"
sys.path.insert(0, str(KIT))
from compare_metal import compare, compare_probes
from stage_validation import stage


def test_metered_parent_uses_the_same_cache_geometry_as_live_metal():
    from build_metered_parent import cache_mode_source, dispatch_source

    mode = cache_mode_source()
    assert "case fp16" in mode and 'case q11 = "q11_0"' in mode
    assert 'case crossBlocks = "q8_cross_blocks"' in mode and "var blocksPerHead: Int" in mode
    for kind in ("Encoder", "Cross", "Self"):
        assert f"var packs{kind}: Bool" in mode
    assert "extension " not in mode
    wrapper = dispatch_source()
    assert "MetalCache" not in wrapper and "pagedSource" not in wrapper
    assert "direct.dispatchThreadgroups" in wrapper and "dispatches += 1" in wrapper


def report():
    return {
        "split": "val",
        "completed": True,
        "is_architecture_stub": False,
        "checkpoint_sha256": "abc",
        "val_index_sha256": "def",
        "d_model": 512,
        "n_layers": 6,
        "n_heads": 8,
        "max_tokens": 48,
        "device_model": "Apple",
        "os": "macOS",
        "policy": "example",
        "pacing_mode": "sweep",
        "final_flush_bins": 24,
        "quant": "w8",
        "arch_variant": "metal",
        "compute_units": "METAL",
        "initial_thermal_state": "nominal",
        "max_thermal_state": "nominal",
        "low_power_mode": False,
        "live_chunks_measured": 8,
        "chunks_over_320ms": 0,
        "process_peak_phys_footprint_mb": 100,
        "run_peak_phys_footprint_mb": 90,
        "modes": {"beam3": {"reference_words": 2, "word_edits": 1}},
        "latency_ms": {"full_chunk_b3": {"count": 7, "p50": 3, "p95": 6, "p99": 9}},
        "trials": [
            {
                "trial": 1,
                "day": 0,
                "mode": "beam3",
                "bins": 128,
                "reference": "private word",
                "text": "word",
                "reference_words": 2,
                "word_edits": 1,
                "ids": [100],
                "revision_fallback": False,
            }
        ],
    }


def test_aggregate_pairing_separates_speed_edits_and_tokens():
    before = report()
    after = deepcopy(before)
    after["trials"][0]["ids"] = [1, 2]
    after["latency_ms"]["full_chunk_b3"]["p50"] = 1.5
    pair = compare(before, after)
    assert pair["trials"]["beam3"] == {
        "count": 1,
        "identical_ids": 0,
        "identical_text": 1,
        "days": 1,
        "fewer_edits": 0,
        "same_edits": 1,
        "more_edits": 0,
        "word_edit_delta": 0,
        "wer_delta_pp": 0,
    }
    assert pair["latency_ratio_before_over_after"]["full_chunk_b3"]["p50"] == 2
    assert "private word" not in json.dumps(pair)


def test_paired_day_uncertainty_resamples_whole_days_and_pools_words():
    before = report()
    # Day 0 has two changes with opposite signs. A trial bootstrap would
    # yield a negative lower bound. A day bootstrap must keep them together.
    row = before["trials"][0]
    before["trials"] = [row, dict(row, trial=2), dict(row, day=1, trial=3, reference_words=6)]
    before["modes"]["beam3"].update(reference_words=10, word_edits=3)
    after = deepcopy(before)
    for row, count in zip(after["trials"], [0, 2, 2]):
        row["word_edits"] = count
    after["modes"]["beam3"]["word_edits"] = 4
    stats = compare(before, after)["trials"]["beam3"]
    assert stats["days"] == 2 and stats["fewer_edits"] == 1 and stats["more_edits"] == 2
    assert stats["word_edit_delta"] == 1 and stats["wer_delta_pp"] == 10.0
    assert stats["wer_delta_pp_95pct"] == pytest.approx([0, 100 / 6])
    assert stats["day_bootstrap_draws"] == 10_000 and stats["seed"] == 42
    assert compare(before, after)["trials"]["beam3"] == stats
    after["trials"].reverse()
    with pytest.raises(ValueError, match="settings"):
        compare(before, after)


def test_stub_pair_has_no_accuracy_interpretation():
    before = report()
    before["is_architecture_stub"] = True
    result = compare(before, deepcopy(before))
    assert "modes" not in result["before"]
    assert "wer_delta_pp" not in result["trials"]["beam3"]


def test_forced_context_metrics_require_matching_inputs_and_finite_scores(tmp_path):
    run = report()
    meta = {
        k: run[k]
        for k in (
            "split",
            "checkpoint_sha256",
            "val_index_sha256",
            "max_tokens",
            "is_architecture_stub",
            "quant",
            "arch_variant",
        )
    }
    meta.update(
        day=0,
        trial=1,
        prefix=[1],
        bins=152,
        tokens=[[1, 2, 3], [1, 2, 3]],
        parents=[[0, 0, 0], [2, 0, 2]],
        beam_ids={"1": [1], "3": [1]},
    )
    left, right = tmp_path / "old", tmp_path / "new"
    logits = np.tile(np.arange(4, dtype="<f4"), 7)
    for folder in [left, right]:
        folder.mkdir()
        (folder / "probe.json").write_text(json.dumps(meta))
        np.zeros(152, dtype="<f4").tofile(folder / "blank.f32")
        logits.tofile(folder / "logits.f32")

    def metrics():
        return compare_probes(left, right, run, run, 4)

    assert metrics()["logit_rmse"] == 0
    hidden = np.zeros((152, 512), dtype="<f4")
    hidden.tofile(left / "hidden.f32")
    with pytest.raises(ValueError, match="Unpaired hidden"):
        metrics()
    # Preserve the distinction between bitwise and arithmetic equality.
    hidden[0, 0] = -0.0
    hidden.tofile(right / "hidden.f32")
    assert metrics()["bit_identical_hidden"] == hidden.size - 1
    assert metrics()["hidden_rmse"] == 0
    hidden[0, 1] = 1.0
    hidden.tofile(right / "hidden.f32")
    assert metrics()["hidden_rmse"] == pytest.approx(hidden.size**-0.5)
    assert metrics()["max_hidden_abs"] == 1.0
    assert metrics()["min_endpoint_hidden_cosine"] == 0
    run["kernels"] = {"weight_sha256": "abc", "v2": {"kv_cache": "q8_0"}}
    with pytest.raises(ValueError, match="weights or KV"):
        metrics()
    for folder in (left, right):
        meta.update(kv_cache="q8_0", weight_sha256="abc", blank_id=0)
        (folder / "probe.json").write_text(json.dumps(meta))
        np.zeros(152, dtype="u1").tofile(folder / "blank_top.u8")
    run["kernels"]["v2"]["fp32_preprocess"] = True
    with pytest.raises(ValueError, match="preprocessing precision"):
        metrics()
    run["kernels"]["v2"]["fp32_preprocess"] = False
    assert metrics()["bit_identical_logits"] == 28
    assert metrics()["ctc_winner_frames"] == 152 and metrics()["ctc_blank_winner_disagreements"] == 0
    np.ones(152, dtype="u1").tofile(right / "blank_top.u8")
    assert metrics()["ctc_blank_winner_disagreements"] == 152
    np.full(152, 3, dtype="u1").tofile(right / "blank_top.u8")
    with pytest.raises(ValueError, match="classification"):
        metrics()
    np.zeros(152, dtype="u1").tofile(right / "blank_top.u8")
    for change in ({"kv_cache": "fp16"}, {"weight_sha256": "xyz"}):
        (right / "probe.json").write_text(json.dumps({**meta, **change}))
        with pytest.raises(ValueError, match="weights or KV"):
            metrics()
    (right / "probe.json").write_text(json.dumps(meta))
    logits[0] = 4.0
    logits.tofile(right / "logits.f32")
    blank = np.zeros(152, dtype="<f4")
    blank[0] = 0.5
    blank.tofile(right / "blank.f32")
    result = metrics()
    assert result["identical_argmax"] == 6 and result["logits_compared"] == 28
    assert result["max_logit_abs"] == 4 and result["logit_rmse"] == pytest.approx((16 / 28) ** 0.5)
    assert result["ctc_blank_frames"] == 152 and result["ctc_blank_disagreements_at_0_5"] == 1
    assert result["bit_identical_ctc_blanks"] == 151 and result["bit_identical_logits"] == 27
    assert result["ctc_nonblank_disagreements_at_0_35"] == 0
    assert result["ctc_blank_rmse"] == pytest.approx(0.5 / 152**0.5)
    blank[0] = 0.75
    blank.tofile(right / "blank.f32")
    assert metrics()["ctc_nonblank_disagreements_at_0_35"] == 1
    blank[0] = 1.5
    blank.tofile(right / "blank.f32")
    with pytest.raises(ValueError, match="CTC blank"):
        metrics()
    logits[0] = np.nan
    logits.tofile(right / "logits.f32")
    with pytest.raises(ValueError, match="Nonfinite"):
        metrics()
    meta["parents"][1][0] = 1
    (right / "probe.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="contexts"):
        metrics()
    meta["split"] = "other"
    (right / "probe.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="validation endpoints"):
        metrics()


def test_static_gate_distinguishes_linked_runtime_from_authored_apis(tmp_path):
    # A stand-in for the linker symbol and framework lists. No SDK needed.
    folder = tmp_path / "Verification"
    folder.mkdir()
    script = folder / "check_public_apis.sh"
    shutil.copyfile(KIT / script.name, script)
    for file in [
        "App/Session.swift",
        "Kernels/Runtime.swift",
        "Kernels/GPU.metal",
        "Verification/Test.swift",
    ]:
        source = tmp_path / file
        source.parent.mkdir(exist_ok=True)
        source.write_text("")
    fake = tmp_path / "xcrun"
    fake.write_text('#!/bin/bash\ncase "$1" in otool) echo "$LINKS" ;; nm) echo "$SYMS" ;; esac\n')
    fake.chmod(0o755)

    def scan(links="Metal.framework/Metal", symbols="_dlsym"):
        return subprocess.run(
            ["bash", str(script), "program"],
            env=dict(os.environ, PATH=str(tmp_path) + ":" + os.environ["PATH"], LINKS=links, SYMS=symbols),
            capture_output=True,
            check=False,
        ).returncode

    assert scan() == 0
    assert scan(links="/System/Library/PrivateFrameworks/Unknown.framework/Unknown") == 1
    assert scan(symbols="_IOReportCopyChannelsInGroup") == 1
    header = tmp_path / "Kernels/TurnSearch.metalh"
    header.write_text("void *p = dlsym(ptr, name);")
    assert scan() == 1
    header.write_text("")
    source.write_text("let lookup = dlsym(ptr, name)")
    assert scan() == 1


@pytest.mark.parametrize(
    "bad", ["split", "partial", "checkpoint", "trial", "duplicate", "policy", "device", "edits", "count"]
)
def test_unpaired_reports_rejected(bad):
    before = report()
    after = deepcopy(before)
    if bad == "split":
        after["split"] = "other"
    elif bad == "partial":
        after["completed"] = False
    elif bad == "checkpoint":
        after["checkpoint_sha256"] = "other"
    elif bad == "trial":
        after["trials"][0]["day"] += 1
    elif bad == "duplicate":
        after["trials"] *= 2
    elif bad == "policy":
        after["max_tokens"] = 3
    elif bad == "device":
        after["device_model"] = "other"
    elif bad == "edits":
        after["modes"]["beam3"]["word_edits"] += 1
    elif bad == "count":
        after["latency_ms"]["full_chunk_b3"]["count"] -= 1
    with pytest.raises(ValueError):
        compare(before, after)


def transfer_fixture(tmp_path, schema, variant):
    folder = tmp_path / "bundle"
    folder.mkdir()
    for name in ["CausalV2dEncoder.mlmodelc", "WhisperV2dDecoder.mlmodelc", "Spikes"]:
        (folder / name).mkdir()
    for name in ["day_affines.bin", "sink_states.npz", "tokenizer_meta.json", "metal_weights.bin"]:
        (folder / name).write_bytes(b"fixture")
    (folder / "Spikes/trial_4.bin").write_bytes(bytes(2 * 16 * 128))
    (folder / "Spikes/unselected.bin").write_bytes(b"unselected")
    digest = hashlib.sha256(b"fixture").hexdigest()
    info = {
        "split": "val",
        "val_index_sha256": "index",
        "arch_variant": variant,
        "schema_version": schema,
        "in_channels": 128,
        "day_affines": {"day_ids": [3]},
        "neural_capacity": 100,
        "chunk_bins": 16,
        "bin_ms": 20,
        "flush_bins": 24,
        "trials": [{"trial_id": 4, "bins": 16, "day": 3, "spikes_file": "Spikes/trial_4.bin"}],
        "metal": {
            "weight_sha256": digest,
            "weight_bytes": 7,
            "sidecar_sha256": {
                key: digest for key in ("day_affines.bin", "sink_states.npz", "tokenizer_meta.json")
            },
        },
    }
    for name in ["bundle_manifest.json", "iphone_benchmark_bundle.json"]:
        (folder / name).write_text(json.dumps(info))
    return folder


def test_studio_checks_the_actual_app_payload_and_both_staged_manifests(tmp_path):
    from verify_embedded_pack import verify

    source = transfer_fixture(tmp_path, 3, "metal")
    path = source / "bundle_manifest.json"
    model = json.loads(path.read_text())
    model.update(in_channels=512, is_architecture_stub=False, checkpoint_sha256="a" * 64)
    model["metal"]["lookahead_bins"] = 0
    (source / "Spikes/trial_4.bin").write_bytes(bytes(2 * 16 * 512))
    path.write_text(json.dumps(model))
    clips = {
        "split": "val",
        "participant": "T15",
        "val_index_sha256": "index",
        "file": "conversation_pack.bin",
        "sha256": hashlib.sha256(b"clips").hexdigest(),
    }
    (source / "conversation_pack.json").write_text(json.dumps(clips))
    (source / "conversation_pack.bin").write_bytes(b"clips")
    (source / "default.metallib").write_bytes(b"MTLBfixture")
    app = shutil.copytree(source, tmp_path / "Studio.app")
    verify(app, source, source)
    for name in (
        "metal_weights.bin", "bundle_manifest.json", "day_affines.bin", "sink_states.npz",
        "tokenizer_meta.json", "conversation_pack.bin", "conversation_pack.json", "default.metallib",
        "iphone_benchmark_bundle.json",
    ):
        payload = app / name
        original = payload.read_bytes()
        payload.unlink()
        with pytest.raises(ValueError, match="Missing"):
            verify(app, source, source)
        # A same-size change must fail even when the staged original is intact.
        if name != "iphone_benchmark_bundle.json":
            payload.write_bytes(b"!" + original[1:])
            with pytest.raises(ValueError, match="SHA-256|manifest|metallib"):
                verify(app, source, source)
        payload.write_bytes(original)
    (app / "Spikes/trial_4.bin").write_bytes(b"short")
    with pytest.raises(ValueError, match="validation signal"):
        verify(app, source, source)
    sample = app / "iphone_benchmark_bundle.json"
    sample.write_text(json.dumps(dict(model, val_index_sha256="stale")))
    with pytest.raises(ValueError, match="validation index"):
        verify(app, source, source)


def test_optional_lm_resources_are_complete_and_do_not_include_neighboring_files(tmp_path):
    from verify_embedded_pack import verify_qwen

    app, source = tmp_path / "Studio.app", tmp_path / "pack"
    verify_qwen(app, source)
    source.mkdir()
    data = {"schema": 1, "modelName": "Qwen/Qwen3.5-0.8B-Base", "weightBytes": 3}
    for name, key in [("weights.bin", "weightSHA256"), ("tokenizer.json", "tokenizerSHA256")]:
        payload = name[:3].encode()
        (source / ("qwen35_" + name)).write_bytes(payload)
        data[key] = hashlib.sha256(payload).hexdigest()
    (source / "qwen35_manifest.json").write_text(json.dumps(data))
    pack = shutil.copytree(source, app / "Qwen35")
    verify_qwen(app, source)
    with pytest.raises(ValueError, match="Unexpected embedded"):
        verify_qwen(app, tmp_path / "absent")
    extra = pack / "unrelated.txt"
    extra.write_text("private")
    with pytest.raises(ValueError, match="contents"):
        verify_qwen(app, source)
    extra.unlink()
    (pack / "qwen35_weights.bin").write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_qwen(app, source)


def test_turn_lookup_requires_validation_provenance_and_only_completes_live_text(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import turn_rescore_lookup as lookup

    def no_model_access(*args, **kwargs):
        raise AssertionError("All live strings are already cached")

    source = "pinned validation digest"
    model = "Qwen/Qwen3.5-0.8B-Base"
    fake = SimpleNamespace(NBEST=source, MODELS=(model, "other"), reference=no_model_access)
    monkeypatch.setitem(sys.modules, "qwen35_reference", fake)
    ref, capture, out = (tmp_path / name for name in ("ref", "capture", "lookup"))
    ref.mkdir()
    capture.mkdir()
    provenance = dict(split="val", source=source)
    rows = [dict(id="live-1-example", beam=8, texts=["a", "a", "b", ""]),
            dict(id="val-1", beam=8, texts=["offline only"]),
            dict(id="live-1-example", beam=16, texts=["different beam"])]
    (capture / "turn_validation.json").write_text(json.dumps(dict(provenance, cases=rows)))
    (ref / "candidates.json").write_text(json.dumps(dict(provenance, texts=["a", "b"], private="omit")))
    scores = dict(provenance, scores=[-2.5, -3.75], model=model, format="spokenPrompt")
    score_file = ref / "spokenPrompt.json"
    score_file.write_text(json.dumps(scores))
    argv = ["turn_rescore_lookup", "--capture", str(capture), "--reference", str(ref),
            "--beam", "8", "--out", str(out)]
    for flags in ([], ["--val"]):
        monkeypatch.setattr(sys, "argv", [*argv, *flags])
        with pytest.raises(SystemExit):
            lookup.main()
    assert not out.exists()
    monkeypatch.setattr(sys, "argv", [*argv, "--val-only"])
    lookup.main()
    assert json.loads((out / "candidates.json").read_text()) == dict(provenance, texts=["a", "b"])
    assert json.loads((out / "spokenPrompt.json").read_text()) == scores
    assert json.loads((out / "live_scores.json").read_text()) == dict(scores, texts=[], scores=[])
    for key, bad in [("source", "other"), ("split", "train"), ("model", "other"), ("format", "rawLower"),
                     ("scores", [0, float("nan")])]:
        score_file.write_text(json.dumps({**scores, key: bad}))
        with pytest.raises(ValueError):
            lookup.main()
    score_file.write_text(json.dumps(scores))
    monkeypatch.setattr(sys, "argv", [*argv[:-1], str(ref), "--val-only"])
    with pytest.raises(ValueError, match="separate output"):
        lookup.main()


def test_turn_parity_requires_validation_flag_and_pinned_inputs(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    import turn_rescore_parity as parity

    argv = ["turn_rescore_parity", "--capture", str(tmp_path), "--cache", str(tmp_path)]
    for flags in ([], ["--val"]):
        monkeypatch.setattr(sys, "argv", [*argv, *flags])
        with pytest.raises(SystemExit):
            parity.main()
    path = tmp_path / "soup3_nbest_b16_val.json"
    path.write_text("invalid")
    monkeypatch.setattr(sys, "argv", [*argv, "--val-only"])
    with pytest.raises(ValueError, match="Expected pinned"):
        parity.main()
    path.write_text('{"split":"val"}')
    assert parity.pinned(path, hashlib.sha256(path.read_bytes()).hexdigest()) == dict(split="val")


def test_turn_trace_separates_beam_rank_and_allowed_log_probs(tmp_path):
    pytest.importorskip("transformers")
    import turn_rescore_parity as parity

    # The first decision has most of its mass on a special token and a
    # begin-suppressed space. Both lexical parents must finish on step two.
    probe = parity.projected(dict(eos_id=5, suppress_tokens=[2], begin_suppress_tokens=[3]))
    base = tmp_path / "tiny"
    logits = np.asarray([[6, 5, 0, 12, 0, -30, 15, -60],
                         [-55, -50, -15, 1, -38, 30, 0, -50],
                         [-20, -24, -10, 2, -30, 35, 0, -50]], dtype="<f4")
    silence = np.asarray([[2, 3, 100, 70, 0, 4], [0, -4, 30, 4, -3, 5],
                          [0, -4, 30, 3, -3, 6]], dtype="<f4")
    logits.tofile(tmp_path / "tiny.beam.f32")
    silence.tofile(tmp_path / "tiny.bg.f32")
    (tmp_path / "tiny.prefixes.json").write_text(json.dumps([[6], [6, 0], [6, 1]]))
    case = dict(beam=2, tokens=[[0], [1]])
    neural, bg = parity.trace(probe, [6], base, case, 8)

    def lp(row, token, allowed):
        return float(row[token]) - np.logaddexp.reduce(row[allowed].astype(np.float64))

    for actual, matrix in ((neural, logits), (bg, silence)):
        expected = [lp(matrix[0], i, [0, 1, 4, 5]) + lp(matrix[1 + i], 5, [0, 1, 3, 4, 5])
                    for i in (0, 1)]
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)
    with pytest.raises(AssertionError, match="Ordered beam"):
        parity.trace(probe, [6], base, dict(case, tokens=[[1], [0]]), 8)
    logits[:2].tofile(tmp_path / "tiny.beam.f32")
    with pytest.raises(ValueError, match="Truncated"):
        parity.trace(probe, [6], base, case, 8)
    logits[:1].tofile(tmp_path / "tiny.beam.f32")
    with pytest.raises(AssertionError, match="Stopping bound"):
        parity.trace(probe, [6], base, case, 8)


@pytest.mark.parametrize("bad", ["split", "index", "size", "day", "duplicate", "path", "sidecar", "symlink"])
def test_staging_rejects_invalid_recording_or_pack(tmp_path, bad):
    folder = transfer_fixture(tmp_path, 3, "metal")
    path = folder / "iphone_benchmark_bundle.json"
    record = json.loads(path.read_text())
    row = record["trials"][0]
    if bad == "split":
        record["split"] = "other"
    elif bad == "index":
        record["val_index_sha256"] = "different"
    elif bad == "size":
        row["bins"] += 1
    elif bad == "day":
        row["day"] = 1
    elif bad == "duplicate":
        record["trials"] *= 2
    elif bad == "path":
        row["spikes_file"] = "Spikes/../day_affines.bin"
    elif bad == "sidecar":
        (folder / "day_affines.bin").write_text("wrong")
    elif bad == "symlink":
        p = folder / row["spikes_file"]
        p.rename(tmp_path / "copy")
        p.symlink_to(tmp_path / "copy")
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        stage(folder, folder, tmp_path / "payload")


@pytest.mark.skipif(sys.platform != "darwin", reason="The phone transfer script uses Apple's plutil")
@pytest.mark.parametrize(
    "schema,variant,expected",
    [
        (2, "ane_bc1s", {"CausalV2dEncoder.mlmodelc", "WhisperV2dDecoder.mlmodelc"}),
        (3, "ane_bc1s", {"CausalV2dEncoder.mlmodelc", "metal_weights.bin"}),
        (3, "metal", {"metal_weights.bin"}),
    ],
)
def test_phone_stages_only_required_models_before_any_device_io(tmp_path, schema, variant, expected):
    # Intercept the first devicectl invocation. No live device is accessed.
    folder = transfer_fixture(tmp_path, schema, variant)
    fake = tmp_path / "xcrun"
    fake.write_text("""#!/bin/bash
set -eu
[[ "$1 $2 $3 $4" == "devicectl device copy to" ]]
[[ "$*" == *"--domain-identifier org.bitexperiments.SirloinValidation"* ]]
while [[ $1 != --source ]]; do shift; done
[[ $(ls -1 "$2/Spikes") == trial_4.bin ]]
ls -1 "$2" > "$STAGING_LOG"
exit 71
""")
    fake.chmod(0o755)
    log = tmp_path / "staging"
    env = dict(
        os.environ,
        PATH=str(tmp_path) + ":" + os.environ["PATH"],
        STAGING_LOG=str(log),
        PYTHON=sys.executable,
        V2D_REPLAY_ONLY="1",
    )

    def transfer(*extra):
        return subprocess.run(
            [
                "bash",
                str(KIT / "run_on_iphone.sh"),
                "--val-only",
                str(folder),
                str(folder),
                str(tmp_path / "not-created.json"),
                *extra,
            ],
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )

    result = transfer()
    assert result.returncode == 71, result.stderr
    assert set(log.read_text().splitlines()) == expected | {
        "Spikes",
        "day_affines.bin",
        "sink_states.npz",
        "tokenizer_meta.json",
        "bundle_manifest.json",
        "iphone_benchmark_bundle.json",
    }
    log.unlink()
    env.update(V2D_CTC_MIN_FRAMES="1", V2D_CTC_GATE="off")
    assert transfer("CPU_AND_NE", "0", "beam3").returncode == 2 and not log.exists()
    env["V2D_CTC_GATE"] = "shadow"
    for frames in ("0", "33", "1.5"):
        env["V2D_CTC_MIN_FRAMES"] = frames
        assert transfer("CPU_AND_NE", "0", "beam3").returncode == 2 and not log.exists()
    for frames in ("1", "32"):
        env["V2D_CTC_MIN_FRAMES"] = frames
        result = transfer("CPU_AND_NE", "0", "beam3")
        if schema == 3 and variant == "metal":
            assert result.returncode == 71 and log.exists(), result.stderr
            log.unlink()
        else:
            assert result.returncode == 2 and not log.exists()
    env.pop("V2D_CTC_MIN_FRAMES")
    env.pop("V2D_CTC_GATE")
    env.update(V2D_BEAM_DRAFT="1", V2D_GPU_SEARCH="0")
    assert transfer("CPU_AND_NE", "0", "beam3").returncode == 2 and not log.exists()
    env["V2D_GPU_SEARCH"] = "1"
    for modes, steps in [("greedy", "1"), ("beam3", "17")]:
        assert transfer("CPU_AND_NE", "0", modes, steps).returncode == 2 and not log.exists()
    for steps in ("1", "2", "16"):
        result = transfer("CPU_AND_NE", "0", "beam3", steps)
        if schema == 3 and variant == "metal":
            assert result.returncode == 71 and log.exists(), result.stderr
            log.unlink()
        else:
            assert result.returncode == 2 and not log.exists()
    env.update(V2D_BEAM_DRAFT="0", V2D_GPU_SEARCH="0", V2D_REVISION_REUSE="1")
    for modes in ("beam3", "pass2", "greedy,beam3,pass2"):
        assert transfer("CPU_AND_NE", "0", modes).returncode == 2 and not log.exists()
    assert transfer("CPU_AND_NE", "0", "beam3,pass2").returncode == 2 and not log.exists()
    if schema == 3 and variant == "metal":
        manifest = folder / "bundle_manifest.json"
        info = json.loads(manifest.read_bytes())
        info["pass2_max_bins"] = 100
        info["metal"]["version"] = 2
        manifest.write_text(json.dumps(info))
        result = transfer("CPU_AND_NE", "0", "beam3,pass2")
        assert result.returncode == 71 and log.exists(), result.stderr
        log.unlink()
        env["V2D_REVISION_DRAFT"] = "1"
        assert transfer("CPU_AND_NE", "0", "beam3,pass2").returncode == 2 and not log.exists()
        env["V2D_GPU_SEARCH"] = "1"
        result = transfer("CPU_AND_NE", "0", "beam3,pass2")
        assert result.returncode == 71 and log.exists(), result.stderr
        log.unlink()
        env.update(V2D_CTC_MIN_FRAMES="1", V2D_CTC_GATE="gated")
        result = transfer("CPU_AND_NE", "0", "beam3,pass2")
        assert result.returncode == 71 and log.exists(), result.stderr
        log.unlink()
        env.update(V2D_REVISION_DRAFT="0", V2D_GPU_SEARCH="0", V2D_REVISION_REUSE="0")
        assert transfer("CPU_AND_NE", "0", "pass2").returncode == 2 and not log.exists()
        env.pop("V2D_CTC_MIN_FRAMES")
        env.pop("V2D_CTC_GATE")
    env["V2D_REVISION_REUSE"] = "0"
    assert transfer("CPU_AND_NE", "0", "beam3", "9").returncode == 2 and not log.exists()
    if schema == 3:
        (folder / "metal_weights.bin").write_bytes(b"broken")
    result = transfer("CPU_AND_NE", "0", "beam8", "3")
    assert result.returncode == 2 and not log.exists()


def test_pacing_is_duration_stratified_and_capped_before_looking_at_outputs():
    from metal_paced_subset import select

    rows = [
        {"trial_id": i, "day": i, "bins": i + 1, "spikes_file": f"Spikes/trial_{i}.bin"}
        for i in reversed(range(32))
    ]
    corpus = {
        "trials": rows,
        "val_index_sha256": "a" * 64,
        "split": "val",
        "chunk_bins": 16,
        "bin_ms": 20,
    }
    assert [r["trial_id"] for r in select(corpus)["trials"]] == list(range(2, 32, 4))
    assert [r["trial_id"] for r in select({**corpus, "trials": rows[::-1]})["trials"]] == list(
        range(2, 32, 4)
    )
    for change in [
        {"split": "train"},
        {"bin_ms": 10},
        {"val_index_sha256": ""},
        {"trials": rows + rows[:1]},
        {"trials": rows[1:] + [dict(rows[0], spikes_file="../other.bin")]},
    ]:
        with pytest.raises(ValueError):
            select({**corpus, **change})
    with pytest.raises(ValueError):
        select(corpus, 17)
    eligible = select(corpus, unpaced_pass2_limit=23)
    assert [r["trial_id"] for r in eligible["trials"]] == list(reversed(range(23)))
    with pytest.raises(ValueError, match="revision limit"):
        select(corpus, unpaced_pass2_limit=-1)


def test_paced_selection_stages_only_chosen_validation_rows(tmp_path):
    from metal_paced_subset import stage as stage_subset

    source, dest = transfer_fixture(tmp_path, 3, "metal"), tmp_path / "paced"
    path = source / "iphone_benchmark_bundle.json"
    cohort = json.loads(path.read_text())
    cohort["trials"].append(dict(cohort["trials"][0], trial_id=5, bins=2, spikes_file="Spikes/trial_5.bin"))
    path.write_text(json.dumps(cohort))
    result = stage_subset(path, dest, 1)
    assert result["trials"] == [cohort["trials"][0]]
    assert sorted(p.name for p in (dest / "Spikes").iterdir()) == ["trial_4.bin"]
    assert json.loads((dest / path.name).read_text()) == result
    with pytest.raises(FileExistsError):
        stage_subset(path, dest, 1)


@pytest.mark.parametrize("frontend", ["frame_ln", "frame_ln_stationary"])
def test_native_revision_reserves_sinks_before_rounding_the_frontend(frontend):
    import torch
    from make_metal_fixture import make_model
    from metal_parity import prepare, revision_reference

    with torch.inference_mode():
        model, _ = make_model("wrapped", 42, frontend, "single_gelu")
        encoder, *_ = prepare(model, "w8", "fp16")
        bins = model.max_source_positions - model.prefix_sink_bins
        assert bins % 16
        x = torch.randn(bins + 1, model.in_channels)
        hidden, direct, _, cross = revision_reference(model, encoder, x[:bins], 0)
        assert hidden.shape[1] == model.max_source_positions
        assert all(t.shape[2] == model.max_source_positions for t in cross)
        torch.testing.assert_close(hidden, direct, rtol=0, atol=2e-5)
        with pytest.raises(ValueError, match="position table"):
            revision_reference(model, encoder, x, 0)


def test_fitted_reference_requires_exact_payload_and_training_index(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import metal_parity

    provenance = {"train_index_sha256": "training", "val_index_sha256": "held-out", "checkpoint_sha256": "ck"}
    metadata = {
        "fitted_weights": True,
        "quant": "mixed_w4_w6",
        "weight_sha256": "payload",
        "kv_cache": "q8_0",
    }
    spec = {
        "arch_variant": "metal",
        "split": "val",
        "val_index_sha256": "held-out",
        "checkpoint_sha256": "ck",
        "quant": "mixed_w4_w6",
        "metal": {"weight_sha256": "payload"},
        "day_affines": {"dtype": "<f2"},
        "calibration": {"split": "train", "train_index_sha256": "training", "packed_bytes": 16384},
    }
    path = tmp_path / "bundle_manifest.json"
    calls = []

    def read(model, root, source):
        calls.append((model, root, source))
        return "decoded"

    reader = SimpleNamespace(packed_networks=read)
    monkeypatch.setitem(sys.modules, "bit_experiments.sirloin_quant_calib", reader)
    monkeypatch.setattr(metal_parity, "apply_boundaries", lambda *args: args)
    path.write_text(json.dumps(spec))
    result = metal_parity.fitted_reference("model", tmp_path, provenance, metadata)
    assert result == ("model", "decoded", "q8_0", False)
    for change in [
        {"weight_sha256": "other"},
        {"fitted_weights": False},
        {"fp32_preprocess": True},
        {"quant": "w4"},
    ]:
        with pytest.raises(ValueError, match="training-calibrated"):
            metal_parity.fitted_reference("model", tmp_path, provenance, {**metadata, **change})
    for change in [
        {"checkpoint_sha256": "other"},
        {"split": "train"},
        {"val_index_sha256": "other"},
        {"calibration": {**spec["calibration"], "train_index_sha256": "other"}},
        {"calibration": {**spec["calibration"], "split": "val"}},
        {"calibration": {}},
    ]:
        path.write_text(json.dumps({**spec, **change}))
        with pytest.raises(ValueError, match="training-calibrated"):
            metal_parity.fitted_reference("model", tmp_path, provenance, metadata)
    assert calls == [("model", tmp_path, provenance)]


def test_per_head_cache_preserves_scale_axes_and_rounding():
    import torch
    from metal_parity import cache_values

    # Amax=127 produces a scale of 1. Ties go to the nearest even code.
    values = torch.tensor([127, -127, 0, 1.5, 2.5, -1.5, -2.5, 0.5]).float()
    scale = torch.tensor([1, 0, 0.5, 1 / 256]).reshape(2, 2, 1)
    x = values * scale
    assert torch.equal(cache_values(x, False), x)
    expected = torch.tensor([127, -127, 0, 2, 2, -2, -2, 0]).float() * scale
    assert torch.equal(cache_values(x, True), expected)
    other = x.clone()
    other[1, 1] *= 17.5
    assert torch.equal(cache_values(other, True)[:1], expected[:1])
    assert torch.equal(cache_values(x * 1e-13, True), torch.zeros_like(x))
    # A much smaller second half needs its own scale. Neither half sees
    # a neighbouring head, bin or beam in the grouped cross format.
    head = torch.cat([x.repeat(1, 1, 4), x.repeat(1, 1, 4) / 128], dim=-1)
    paired = cache_values(head, True, "q8_cross_blocks")
    assert torch.equal(paired[..., :32], expected.repeat(1, 1, 4))
    assert torch.equal(paired[..., 32:], paired[..., :32] / 128)
    assert not torch.equal(paired, cache_values(head, True))
    assert torch.equal(head, cache_values(head, False, "q8_cross_blocks"))
    with pytest.raises(ValueError, match="width"):
        cache_values(x, True, "q8_cross_blocks")
    # Wider source and self KV retain one scale per head, with 11-bit codes.
    values[:2] = torch.tensor([1023, -1023])
    q11 = cache_values(values * scale, True, "q11_0")
    assert torch.equal(q11, torch.tensor([1023, -1023, 0, 2, 2, -2, -2, 0]) * scale)
    assert torch.equal(cache_values(values * 1e-13, True, "q11_0"), torch.zeros_like(values))


@pytest.mark.parametrize(
    "name,stack,packed",
    [
        ("frontend.adapter.down.2.4.weight", "enc", "down.2.1"),
        ("frontend.adapter.bottleneck.0.weight", "enc", "mid.0"),
        ("frontend.adapter.refine.0.0.weight", "enc", "refine.0.0"),
        ("layers.2.self_attn.k_proj.weight", "dec", "dec.2.qkv"),
        ("layers.4.self_attn.v_proj.weight", "enc", "enc.4.qkv"),
        ("layers.1.cross_attn.out_proj.weight", "dec", "dec.1.cross_out"),
        ("layers.2.fc2.weight", "enc", "enc.2.fc2"),
        ("cross_k.3.weight", "enc", "cross_kv"),
        ("vocabulary.proj_out.3.weight", "dec", "vocab"),
    ],
)
def test_independent_quant_reference_maps_joint_layers(name, stack, packed):
    from metal_parity import packed_name

    assert packed_name(name, stack) == packed


def test_future_projection_detects_one_leak_outside_first_eight_features():
    from types import SimpleNamespace

    import torch
    from metal_parity import jacobian

    class LeakyEncoder(torch.nn.Module):
        prefix_sink_bins = 0

        def encode(self, trials, **kwargs):
            (x,) = trials
            y = x.clone()
            y[13, 31] += x[14, 0]
            return SimpleNamespace(last_hidden_state=y.unsqueeze(0))

    state = torch.get_rng_state()
    assert jacobian(LeakyEncoder(), torch.ones(32, 32), 0) > 0
    # A non-multiple of the block width also exercises the final short VJP.
    calls = []
    assert (
        jacobian(LeakyEncoder(), torch.ones(32, 33), 0, full=True, progress=lambda *row: calls.append(row))
        == 1
    )
    assert len(calls) == 31 and calls[12] == (13, 33, 0.0) and calls[13] == (14, 33, 1.0)
    assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.parametrize("mode", ["frame_ln", "frame_ln_stationary"])
@pytest.mark.parametrize("entry", ["single_gelu", "double_gelu"])
def test_dense_oracle_is_causal_and_uses_both_entry_modes(mode, entry):
    import torch
    from metal_parity import encode, jacobian, make_model, prepare, revision_reference

    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        model, _ = make_model("wrapped", mode=mode, entry=entry)
        x = torch.randn(43, 256)
        assert jacobian(model, x, 0) == 0.0
        model.float()
        altered = x.clone()
        altered[19:] += 1.25
        with torch.inference_mode():
            enc, _, seeds, _ = prepare(model, "mixed_w4_w6", "q8_0", {"enc.0.qkv": 8, "vocab": 4})
            assert enc.single_gelu == (entry == "single_gelu")
            live, blank, kv = encode(model, enc, seeds, x, 0)
            changed, other_blank, other_kv = encode(model, enc, seeds, altered, 0)
            assert torch.equal(live[:, :19], changed[:, :19])
            assert torch.equal(blank[:, :19], other_blank[:, :19])
            for a, b in zip(kv, other_kv):
                assert torch.equal(
                    a[:, :, : 19 + model.prefix_sink_bins],
                    b[:, :, : 19 + model.prefix_sink_bins],
                )
            assert not torch.equal(live, changed)
            revision = revision_reference(model, enc, x, 0)
            second = revision_reference(model, enc, altered, 0)
            assert not torch.equal(revision[0][:, :19], second[0][:, :19])
    finally:
        torch.set_num_threads(previous)


def workload_manifest():
    return {
        "split": "val",
        "arch_variant": "metal",
        "d_model": 128,
        "n_heads": 2,
        "prefix_sink_bins": 4,
        "max_source_positions": 256,
        "cache_size": 32,
        "vocab_size": 256,
        "in_channels": 256,
        "metal": {
            "n_enc_layers": 1,
            "n_dec_layers": 2,
            "ffn_dim": 512,
            "decoder_ffn_dim": 384,
            "unet_causal_mode": "frame_ln_stationary",
            "widths": [128, 64],
            "tensors": {
                "vocab": {"bytes": 256 * 134},
                "enc.ln": {"bytes": 512, "raw": True},
                "dec.ln": {"bytes": 512, "raw": True},
                "down.1.1": {"bytes": 4096, "rows": 64, "cols": 192, "raw": False},
                "mid.0": {"bytes": 1024, "rows": 32, "cols": 64, "raw": False},
                "up.0": {"bytes": 1024, "rows": 64, "cols": 32, "raw": False},
                "refine.0.0": {"bytes": 2048, "rows": 64, "cols": 128, "raw": False},
            },
        },
    }


def test_query_tile_counts_include_padded_products_and_masked_v1_loads():
    from metal_work import _attention_tiles

    pack = workload_manifest()
    event = {
        "visible": 20,
        "prefix": 4,
        "expansion": [{"parents": 3}],
        "forced": [{"tokens": 17}],
        "full_chunk": {"kv_read_bytes": 0},
    }
    fp16 = _attention_tiles(pack, [event], cache="fp16")
    parent = _attention_tiles(pack, [event], cache="fp16", v1=True)
    # Two eight-query groups fetch one 32-key block each. V2 zeroes the
    # final twelve keys without reading them. The matrix dot tiles are equal.
    assert fp16["encoder"]["kv_read_bytes"]["total"] == 2 * 20 * 512
    assert parent["encoder"]["kv_read_bytes"]["total"] == 2 * 32 * 512
    assert parent["encoder"]["attention_macs"] == fp16["encoder"]["attention_macs"]
    assert fp16["encoder"]["attention_macs"]["p50"] == 16 * 32 * 2 * 128
    assert fp16["prefill"]["kv_read_bytes"]["p95"] == 1024 * (10 + 20)
    assert fp16["expansion"]["kv_read_bytes"]["p99"] == 1024 * (3 * 5 + 20)
    assert parent["expansion"]["attention_macs"]["total"] == 2 * 2 * 128 * (3 * 5 + 8 * 32)
    # A 17-token tail uses ordinary per-row attention, including its 153 self pairs.
    assert fp16["forced"]["kv_read_bytes"]["p50"] == 1024 * (153 + 17 * 20)
    assert fp16["forced"] == parent["forced"]
    missed = dict(event, beam_draft=True, second_draft=False)
    packed = _attention_tiles(pack, [missed], cache="q8_0")
    # Both eight-query groups share a single read. A rejected second
    # proposal still consumed every sibling's KV before the retry.
    assert packed["encoder"]["kv_read_bytes"]["total"] == 20 * 264
    assert packed["prefill"]["kv_read_bytes"]["p50"] == 528 * (10 + 3 * (5 + 6) + 20)
    assert packed["prefill"]["attention_macs"]["total"] == 512 * (43 + 16 * 32)
    assert packed["expansion"]["kv_read_bytes"]["p95"] == 528 * (3 * 6 + 20)
    assert packed["full_chunk"]["kv_read_bytes"]["total"] == sum(
        packed[k]["kv_read_bytes"]["total"] for k in ("encoder", "prefill", "expansion", "forced")
    )
    with pytest.raises(ValueError, match="aligned"):
        _attention_tiles(dict(pack, n_heads=4), [event], cache="fp16")
    with pytest.raises(ValueError, match="omitted"):
        _attention_tiles(pack, [dict(event, full_chunk={"kv_read_bytes": 10**9})], cache="fp16")


def test_analytic_chunk_and_step_work_counts_only_consistent_payloads():
    from metal_work import operands

    pack = workload_manifest()
    opts = {"visible": 52, "prefix": 2, "beam": 3, "steps": 2}
    half = operands(pack, **opts)
    precise = operands({**pack, "day_affines": {"dtype": "<f4"}}, **opts)
    assert precise["encoder"]["read_bytes"] - half["encoder"]["read_bytes"] == 2 * 129 * 256
    assert precise["expansion"] == half["expansion"]
    q8 = operands(pack, cache="q8_0", **opts)
    pruned = operands(pack, cache="q8_0", active_rows=[1, 2], **opts)
    for n, (step, full) in enumerate(zip(pruned["expansion"], q8["expansion"], strict=True), 1):
        assert step["macs"] * 3 == full["macs"] * n
        assert full["weight_bytes"] - step["weight_bytes"] == (3 - n) * 132
        assert full["kv_read_bytes"] - step["kv_read_bytes"] == (3 - n) * (2 + n) * 2 * 264
    assert half["full_chunk"]["macs"] == q8["full_chunk"]["macs"]
    q11 = operands(pack, cache="q11_0", **opts)
    with pytest.raises(ValueError, match="64-wide"):
        operands({**pack, "n_heads": 4}, cache="q11_0", **opts)
    for result, row in ((half, 4 * 128), (q8, 2 * 128 + 4 * 2), (q11, 2 * 2 * 90)):
        assert result["encoder"]["kv_read_bytes"] == row * 52
        assert result["encoder"]["kv_write_bytes"] == row * 3 * 16
        assert result["prefill"]["kv_read_bytes"] == row * 2 * (2 + 52)
        first, second = result["expansion"]
        assert first["weight_bytes"] == 512 + 256 * 134 + 3 * 132
        assert first["kv_read_bytes"] == row * 2 * (3 * 3 + 52)
        assert second["read_bytes"] - first["read_bytes"] == row * 2 * 3
        assert first["macs"] == 3 * (2 * (6 * 128 * 128 + 2 * 128 * 384) + 128 * 256 + 2 * 2 * 128 * (3 + 52))
        assert second["macs"] - first["macs"] == 2 * 2 * 128 * 3
        total = result["full_chunk"]
        assert total["read_bytes"] == total["weight_bytes"] + total["kv_read_bytes"]
        assert total["flops"] == 2 * total["macs"]
    grouped = operands(pack, cache="q8_cross_blocks", **opts)
    assert grouped["encoder"]["kv_read_bytes"] == 512 * 52
    assert grouped["encoder"]["kv_write_bytes"] == (512 + 2 * 272) * 16
    assert grouped["expansion"][1]["kv_read_bytes"] == 272 * 2 * 52 + 512 * 2 * 3 * 4
    with pytest.raises(ValueError, match="64-wide"):
        operands({**pack, "n_heads": 4}, cache="q8_cross_blocks", **opts)
    for mode in ("q8_source", "q8_cross", "q8_decoder"):
        mixed = operands(pack, cache=mode, **opts)
        enc, dec = (
            (264 if mode == "q8_source" else 512),
            (264 if mode == "q8_decoder" else 512),
        )
        assert mixed["encoder"]["kv_read_bytes"] == enc * 52
        assert mixed["expansion"][1]["kv_read_bytes"] == 264 * 2 * 52 + dec * 2 * 3 * 4
    pack["metal"]["unet_causal_mode"] = "frame_ln"
    short = operands(pack, **opts)
    saved_macs = 8 * (64 * 192 + 64 * 128) + 12 * (32 * 64 + 64 * 32)
    assert half["encoder"]["macs"] - short["encoder"]["macs"] == saved_macs
    for bad in (
        {"visible": 16},
        {"prefix": 0},
        {"steps": 31},
        {"beam": 9},
        {"cache": "invalid"},
        {"active_rows": [1]},
        {"active_rows": [2, 4]},
        {"active_rows": [1, 2], "beam": 2},
    ):
        with pytest.raises(ValueError):
            operands(pack, **{**opts, **bad})
    pack["split"] = "invalid"
    with pytest.raises(ValueError):
        operands(pack, **opts)


def test_bidirectional_work_counts_sinks_full_attention_and_tiled_cross_without_ctc():
    from metal_work import operands

    pack = workload_manifest()
    args = {"visible": 52, "prefix": 4, "beam": 1, "steps": 1, "cache": "q8_0"}
    with pytest.raises(ValueError, match="revision"):
        operands(pack, revision_bins=17, **args)
    pack["pass2_max_bins"] = 252
    spec = pack["metal"]
    spec.update(n_dec_layers=16, unet_causal_mode="frame_ln")
    spec["tensors"].update(
        cross_kv={"bytes": 1000, "raw": False},
        ctc={"bytes": 754, "rows": 28, "cols": 128, "raw": False},
    )
    turn = operands(pack, revision_bins=17, **args)
    front = 17 * 256 * 135 + 9 * (64 * 192 + 64 * 128) + 5 * (32 * 64 + 64 * 32)
    stack = 21 * (4 * 128**2 + 2 * 512 * 128 + 32 * 128**2)
    enc = turn["encoder"]
    assert enc["macs"] == front + stack + 2 * 128 * 21**2
    assert enc["kv_read_bytes"] == 8 * 128 * 21
    assert enc["kv_write_bytes"] == (8 * 128 + 16 * (256 + 4 * 2)) * 21
    assert enc["weight_bytes"] == operands(pack, **args)["encoder"]["weight_bytes"] + 1000 - 754
    # The first 128-frame allocation can fit all 21 rows with eight layers.
    # Rounding only to 32 here would incorrectly charge a second projection.
    spec["n_dec_layers"] = 8
    compact = operands(pack, revision_bins=17, **args)
    assert compact["encoder"]["weight_bytes"] == enc["weight_bytes"] - 1000
    spec["n_dec_layers"] = 16
    retained = operands(pack, revision_bins=17, previous_revision_bins=131, **args)
    assert retained["encoder"]["macs"] == enc["macs"]
    assert retained["encoder"]["weight_bytes"] == enc["weight_bytes"] - 1000
    # A direct cross projection writes complete heads once, even with a
    # smaller first workspace. Only the weight traffic changes.
    direct = operands(pack, revision_bins=17, direct_revision_kv=True, **args)
    assert direct == retained
    with pytest.raises(ValueError, match="Direct cross"):
        operands(pack, direct_revision_kv=True, **args)
    with pytest.raises(ValueError, match="Direct cross"):
        operands(pack, revision_bins=17, direct_revision_kv=1, **args)
    with pytest.raises(ValueError, match="previous revision"):
        operands(pack, revision_bins=17, previous_revision_bins=253, **args)
    with pytest.raises(ValueError, match="previous revision"):
        operands(pack, previous_revision_bins=64, **args)
    for k, total in turn["turn"].items():
        assert total == enc[k] + turn["prefill"][k] + turn["expansion"][0][k]


@pytest.mark.parametrize("frontend", ["frame_ln", "frame_ln_stationary"])
def test_consuming_revision_skips_only_the_live_frontend(frontend):
    from metal_work import operands

    pack = workload_manifest()
    pack["pass2_max_bins"] = 252
    pack["metal"]["unet_causal_mode"] = frontend
    pack["metal"]["tensors"].update(
        cross_kv={"bytes": 1234, "raw": False},
        ctc={"bytes": 700, "rows": 28, "cols": 128, "raw": False},
        project={"bytes": 900, "rows": 128, "cols": 128, "raw": False},
    )
    opt = {"visible": 0, "prefix": 4, "beam": 1, "steps": 2, "cache": "q8_0", "revision_bins": 127}
    full = operands(pack, **opt)
    cached = operands(pack, **opt, reuse_frontend=True)
    n, d = 131, 128
    # Encoder, bidirectional QK and AV including the sinks, and both cross projections.
    expected = n * (4 * d**2 + 2 * d * 512 + 2 * d * n + 2 * 2 * d**2)
    assert cached["encoder"]["macs"] == expected < full["encoder"]["macs"]
    assert cached["encoder"]["weight_bytes"] == 512 + 1234
    for field in ("kv_read_bytes", "kv_write_bytes"):
        assert cached["encoder"][field] == full["encoder"][field]
    for field in ("prefill", "expansion"):
        assert cached[field] == full[field]
    for change in ({"previous_revision_bins": 32}, {"revision_bins": None}, {"reuse_frontend": 1}):
        with pytest.raises(ValueError, match="consuming revision"):
            operands(pack, **{**opt, "reuse_frontend": True, **change})


def test_suppressed_mass_keeps_both_stops_and_counts_each_duplicate():
    from compare_metal import suppression_effect

    scores = np.array([[0] * 6, [-1000, -1000, -1000, 1000, -1000, 1000]], dtype=np.float32)
    full = suppression_effect(scores, eos=2, wait=4)
    # Four retained rows vs six in the first row. Two suppressed copies
    # dominate the second. Neither underflow nor log(0) should mask them.
    assert full == pytest.approx([np.log(6 / 4), 2000 - np.log(2)])
    assert suppression_effect(scores, 2, 4, 4)[0] == pytest.approx(np.log(6 / 5))
    scores[1, 4] = 1000
    assert suppression_effect(scores, 2, 4)[1] == pytest.approx(np.log(3))
    assert suppression_effect(scores, 4, 5).tolist() == [0, 0]
    with pytest.raises(ValueError, match="classifier"):
        suppression_effect(scores, 3, 2)


def metered_report():
    data = report()
    data["task_work"] = {}
    data["latency_ms"]["full_chunk"] = data["latency_ms"]["full_chunk_b3"]
    launch = {
        "submissions": 7,
        "compute_encoders": 7,
        "cpu_gpu_waits": 7,
        "dispatches": 42,
        "direct_dispatches": 28,
        "indirect_dispatches": 14,
        "indirect_ranges": 28,
        "empty_ranges": 21,
        "gpu_ms": 18.25,
    }

    def quantity(value):
        return {"p50": value, "p95": value, "p99": value, "total": 7 * value}

    chunk = {
        "count": 7,
        "operands": {
            "linear_macs": 700,
            "attention_macs": 70,
            "weight_bytes": 350,
            "kv_read_bytes": 70,
            "kv_write_bytes": 14,
        },
        "macs": quantity(110),
        "flops": quantity(220),
        "read_bytes": quantity(60),
        "weight_bytes": quantity(50),
        "kv_read_bytes": quantity(10),
    }
    work = {
        "version": 1,
        "byte_convention": "packed_tensor_and_visible_kv_payload",
        "sampled_peak_allocated_bytes": 500,
        "all_launches": launch,
        "full_chunk": chunk,
        "silent_chunk": deepcopy(chunk),
        "encoder": deepcopy(chunk),
        "full_chunk_launches": {
            "totals": deepcopy(launch),
            "submissions": quantity(1),
            "dispatches": quantity(6),
            "cpu_gpu_waits": quantity(1),
            "gpu_ms": {"count": 7, "p50": 1.25, "p95": 3.5, "p99": 4},
        },
    }
    data["kernels"] = {
        "weight_sha256": "c" * 64,
        "weight_bytes": 123,
        "metal_allocated_bytes": 500,
        "gpu_ms": {},
        "search_submissions": 1,
        "autoregressive_steps": 0,
        "steps_per_submission": 1,
        "v2": {
            "work": work,
            "kv_cache": "q8_0",
            "ctc_gated": True,
            "ctc_threshold": 0.35,
            "wake_mask_sha256": "d" * 64,
            "silent": {
                "full_chunk_ms": {"count": 7},
                "decoder_ms": {"p50": 0, "p95": 0, "p99": 0},
            },
        },
    }
    return data


def test_pacing_check_keeps_the_same_work_and_drops_private_trials():
    from metal_work import compare_pacing, paired

    a = metered_report()
    a["pacing_mode"] = "unpaced_compute"
    b = deepcopy(a)
    b["pacing_mode"] = "real_time_paced"
    b["max_wakeup_jitter_ms"] = 12
    b["latency_ms"]["full_chunk"]["p50"] = 5
    work = b["kernels"]["v2"]["work"]
    work["all_launches"]["gpu_ms"] = 28
    work["full_chunk_launches"]["totals"]["gpu_ms"] = 28
    work["full_chunk_launches"]["gpu_ms"]["p50"] = 2
    work["sampled_peak_allocated_bytes"] += 4096
    reports = {"unpaced": a, "paced": b}
    original = deepcopy(reports)
    result = compare_pacing(reports)
    assert reports == original
    assert result["matched_full_chunks"] == 7 and result["matched_transcripts"] == 1
    assert "pacing_mode" not in result["protocol"]
    assert result["runs"]["paced"]["max_wakeup_jitter_ms"] == 12
    assert result["runs"]["paced"]["work"]["all_launches"]["gpu_ms"] == 28
    assert "private word" not in json.dumps(result)
    with pytest.raises(ValueError):
        paired(reports)


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.update(pacing_mode="unpaced_compute"),
        lambda r: r.update(low_power_mode=True),
        lambda r: r["trials"][0].update(ids=[1, 2]),
        lambda r: r["kernels"]["v2"].update(kv_cache="fp16"),
        lambda r: r["kernels"]["v2"].update(ctc_min_frames=1),
        lambda r: r["kernels"].update(weight_sha256="9" * 64),
        lambda r: r["kernels"]["v2"]["work"]["all_launches"].update(dispatches=43, direct_dispatches=29),
        lambda r: r["kernels"]["v2"]["work"].update(expansion_rows={"total": 1}),
    ],
)
def test_clock_comparison_rejects_other_changes(change):
    from metal_work import compare_pacing

    a = metered_report()
    a["pacing_mode"] = "unpaced_compute"
    b = deepcopy(a)
    b["pacing_mode"] = "real_time_paced"
    change(b)
    with pytest.raises(ValueError):
        compare_pacing({"unpaced": a, "paced": b})


def test_paired_report_uses_the_last_process_high_water_mark():
    from metal_work import extract

    sample = metered_report()
    assert extract(sample)["process_peak_bytes"] == 100_000_000
    work = sample["kernels"]["v2"]["work"]
    work["process_peak_phys_footprint_bytes"] = 100_049_128
    assert extract(sample)["process_peak_bytes"] == 100_049_128
    for invalid in (99_999_999, 100_000_000.1, None):
        work["process_peak_phys_footprint_bytes"] = invalid
        with pytest.raises(ValueError, match="process peak"):
            extract(sample)


@pytest.mark.parametrize(
    "bad",
    [
        {"empty_ranges": 28},
        {"indirect_dispatches": 0, "direct_dispatches": 42},
        {"indirect_dispatches": 6, "direct_dispatches": 36},
        {"indirect_ranges": 28.0},
        {"direct_dispatches": -1, "indirect_dispatches": 43},
        {"gpu_ms": True},
    ],
)
def test_indirect_command_counts_tell_empty_ranges_from_dispatches(bad):
    from metal_work import _validate_launches

    sample = metered_report()["kernels"]["v2"]["work"]["all_launches"]
    _validate_launches(sample)
    _validate_launches({**sample, "empty_ranges": 28, "indirect_dispatches": 0, "direct_dispatches": 42})
    with pytest.raises(ValueError, match="command"):
        _validate_launches({**sample, **bad})


def test_paired_work_summary_omits_trial_content_and_requires_identical_gate_decisions():
    from metal_work import paired

    before = metered_report()
    after = deepcopy(before)
    summary = paired({"first": before, "second": after})
    assert "private word" not in json.dumps(summary)
    assert summary["runs"]["first"]["work"]["full_chunk"]["flops"]["total"] == 1540
    assert summary["runs"]["second"]["paired_to_baseline"]["beam3"]["identical_ids"] == 1
    assert summary["runs"]["first"]["ctc_min_frames"] == 2
    after["kernels"]["v2"]["ctc_min_frames"] = 1
    with pytest.raises(ValueError, match="Unpaired gate"):
        paired({"first": before, "second": after})
    after["kernels"]["v2"]["ctc_min_frames"] = 2
    after["kernels"]["v2"]["wake_mask_sha256"] = "e" * 64
    with pytest.raises(ValueError, match="Unpaired gate"):
        paired({"first": before, "second": after})


def test_gate_audit_compares_partial_outputs_separately_from_final_ids():
    from metal_work import checked_work, paired

    gated = metered_report()
    gated["kernels"]["v2"]["gate_audit"] = {
        "count": 7,
        "closed_nonempty_hypotheses": 0,
        "closed_nonempty_displays": 0,
        "closed_nonempty_commits": 0,
        "hypothesis_sha256": "1" * 64,
        "display_sha256": "2" * 64,
        "committed_sha256": "3" * 64,
    }
    shadow = deepcopy(gated)
    shadow["kernels"]["v2"]["ctc_gated"] = False
    shadow["kernels"]["v2"]["gate_audit"].update(closed_nonempty_hypotheses=1, hypothesis_sha256="4" * 64)
    result = paired({"shadow": shadow, "gated": gated})["runs"]["gated"]
    assert result["gate_outputs_equal_to_baseline"] == {
        "hypothesis": False,
        "display": True,
        "committed": True,
    }
    assert result["paired_to_baseline"]["beam3"]["identical_ids"] == 1
    for bad in ({"count": 6}, {"closed_nonempty_displays": 1}, {"committed_sha256": "X" * 64}):
        sample = deepcopy(gated)
        sample["kernels"]["v2"]["gate_audit"].update(bad)
        with pytest.raises(ValueError, match="gate"):
            checked_work(sample)


def test_gate_trace_counts_individual_changes_and_keeps_local_digests_private():
    from metal_work import checked_work, paired

    data = metered_report()
    v2 = data["kernels"]["v2"]
    v2["wake_mask_sha256"] = hashlib.sha256(bytes(7)).hexdigest()
    v2["work"]["live_trace"] = [{"closed": True} for _ in range(7)]
    v2["gate_audit"] = {
        "count": 7,
        "closed_nonempty_hypotheses": 0,
        "closed_nonempty_displays": 0,
        "closed_nonempty_commits": 0,
        "hypothesis_sha256": "1" * 64,
        "display_sha256": "2" * 64,
        "committed_sha256": "3" * 64,
        "arrival_digests": base64.b64encode(bytes(128 * 7)).decode(),
    }
    before = deepcopy(data)
    shadow = before["kernels"]["v2"]
    shadow["ctc_gated"] = False
    items = bytearray(128 * 7)
    items[128 + 32] = 1  # Only the proposal confidence changed at this arrival.
    items[256] = items[256 + 32] = items[256 + 64] = 1
    shadow["gate_audit"].update(
        arrival_digests=base64.b64encode(items).decode(), hypothesis_sha256="4" * 64, display_sha256="5" * 64
    )
    sample = paired({"shadow": before, "after": data})
    assert "arrival_digests" not in json.dumps(sample)
    assert sample["runs"]["after"]["gate_output_changes"] == {
        "proposal_ids": {"closed": 1, "open": 0},
        "hypothesis": {"closed": 2, "open": 0},
        "display": {"closed": 1, "open": 0},
        "committed": {"closed": 0, "open": 0},
    }
    for invalid in ("%%", base64.b64encode(items[:-1]).decode()):
        broken = deepcopy(before)
        broken["kernels"]["v2"]["gate_audit"]["arrival_digests"] = invalid
        with pytest.raises(ValueError, match="gate trace"):
            checked_work(broken)
    v2["gate_audit"]["hypothesis_sha256"] = "4" * 64
    with pytest.raises(ValueError, match="comparisons disagree"):
        paired({"shadow": before, "after": data})
    v2["work"]["live_trace"][2]["closed"] = False
    with pytest.raises(ValueError, match="gate trace decisions"):
        checked_work(data)


def test_closed_gate_has_one_command_buffer_and_no_indirect_ranges_per_arrival():
    from metal_work import checked_work

    data = metered_report()
    work = data["kernels"]["v2"]["work"]
    launch = work["full_chunk_launches"]
    for counters in (work["all_launches"], launch["totals"]):
        counters.update(direct_dispatches=42, indirect_dispatches=0, indirect_ranges=0, empty_ranges=0)
    quiet = work["silent_launches"] = deepcopy(launch)
    assert checked_work(data)["silent_launches"]["totals"]["submissions"] == 7
    # Even a zero-length range is unnecessary when the gate is closed.
    for counters in (work["all_launches"], quiet["totals"]):
        counters.update(indirect_ranges=1, empty_ranges=1)
    with pytest.raises(ValueError, match="one encoder submission"):
        checked_work(data)
    for counters in (work["all_launches"], quiet["totals"]):
        counters.update(indirect_ranges=0, empty_ranges=0)
    quiet["totals"]["gpu_ms"] -= 0.125
    with pytest.raises(ValueError, match="wake class launch"):
        checked_work(data)


def test_joined_arrivals_have_one_gpu_interval_and_no_decoder_only_timer():
    from metal_work import checked_work

    data = metered_report()
    v2 = data["kernels"]["v2"]
    stats = v2["silent"]
    stats["joined_arrivals"] = 1
    with pytest.raises(ValueError, match="joined arrival"):
        checked_work(data)
    work = v2["work"]
    v2["active"] = v2.pop("silent")
    work["active_chunk"] = work.pop("silent_chunk")
    with pytest.raises(ValueError, match="decoder timing"):
        checked_work(data)
    del stats["decoder_ms"]
    assert checked_work(data)["active_chunk"]["count"] == 7
    for value in (8, -1, True):
        stats["joined_arrivals"] = value
        with pytest.raises(ValueError, match="joined arrival"):
            checked_work(data)


def test_revision_histogram_counts_one_sample_per_turn():
    from metal_work import checked_work

    data = metered_report()
    work = data["kernels"]["v2"]["work"]
    work["revision_launches"] = deepcopy(work["full_chunk_launches"])
    data["latency_ms"]["pass2_turn"] = {"count": 6}
    with pytest.raises(ValueError, match="launch histogram"):
        checked_work(data)


def test_revision_work_includes_longer_losing_paths_and_budget_stop():
    from metal_work import _revision_widths

    turns = [{"ids": [1] * size, "revision_fallback": False} for size in (1, 0, 4)]
    assert list(_revision_widths(turns, 1, 4, None)) == [[1], [], [1, 1, 1]]
    observed = [[3, 2, 1], [], [3, 1, 2]]
    assert list(_revision_widths(turns, 3, 4, observed)) == observed
    for trace in (None, [], [[3], [], [1]], [[3], [0], [1, 1, 1]], [[3] * 4, [], [1] * 3]):
        with pytest.raises(ValueError):
            list(_revision_widths(turns, 3, 4, trace))
    turns[0]["revision_fallback"] = True
    with pytest.raises(ValueError, match="fallback"):
        list(_revision_widths(turns, 3, 4, observed))


def test_revision_pair_requires_matching_search():
    before = report()
    before["modes"] = {"pass2": before["modes"]["beam3"]}
    before["trials"][0]["mode"] = "pass2"
    after = deepcopy(before)
    after["kernels"] = {"v2": {"revision_beam": 3}}
    with pytest.raises(ValueError, match="revision beam"):
        compare(before, after)


@pytest.mark.parametrize("bad", ["dispatch", "wait", "empty", "memory", "flops", "bytes", "count", "decoder"])
def test_work_accounting_rejects_inconsistent_measurements(bad):
    from metal_work import checked_work

    data = metered_report()
    detail = data["kernels"]["v2"]
    work = detail["work"]
    if bad == "dispatch":
        work["all_launches"]["direct_dispatches"] += 1
    if bad == "wait":
        work["full_chunk_launches"]["totals"]["cpu_gpu_waits"] -= 1
    if bad == "empty":
        work["all_launches"]["empty_ranges"] = 30
    if bad == "memory":
        work["sampled_peak_allocated_bytes"] -= 1
    if bad == "flops":
        work["encoder"]["flops"]["total"] += 1
    if bad == "bytes":
        work["full_chunk"]["operands"]["kv_read_bytes"] += 10
    if bad == "count":
        work["silent_chunk"]["count"] -= 1
    if bad == "decoder":
        detail["silent"]["decoder_ms"]["p99"] = 1
    with pytest.raises(ValueError):
        checked_work(data)


def test_greedy_margin_uses_the_last_shared_prefix_and_counts_eos():
    from metal_parity import greedy_margin

    class Decoder:
        def prefill(self, prefix):
            assert prefix == [9, 7]
            return np.array([0, 1.00001, 1, 0])

        def decode_step_b1(self, token, position):
            assert (token, position) == (1, 2)
            return np.array([0.5, 0, 2.345703125, 2.34375])

    decoder = Decoder()
    assert greedy_margin(decoder, [9, 7], [1], [2], 3) == 0  # Equal only after FP16 classification.
    assert greedy_margin(decoder, [9, 7], [1, 2], [1], 3) == 0.001953125
    assert greedy_margin(decoder, [9, 7], [1, 2, 0], [1, 0], 3) == 1.845703125
    with pytest.raises(ValueError, match="vocabulary"):
        greedy_margin(decoder, [9, 7], [1], [-1], 3)
    with pytest.raises(ValueError, match="different"):
        greedy_margin(decoder, [9, 7], [1], [1], 3)


def test_parity_summary_reports_outliers_without_transcripts():
    from metal_parity import aggregate

    valid = {"max_abs_diff": 0.001, "rmse": 0.0005, "cosine_similarity": 1.0}
    row = {
        "trial": 101,
        "greedy": [99999],
        "beam3": [99999],
        "beam3_equal": True,
        "greedy_equal": True,
        "beam8_equal": True,
        "hidden": valid,
        "logits": valid,
        "blank": valid,
        "blank_threshold_delta": 0,
        "future_boundaries": 15,
        "future_responses": 15,
        "future_kv_bytes_compared": 120 * 4096,
        "future_logits_compared": 15 * 51864,
        "max_future_delta": 0.0,
        "max_tail_score_delta": 0.01,
    }
    other = {
        **row,
        "trial": 102,
        "future_boundaries": 1,
        "future_responses": 1,
        "future_kv_bytes_compared": 7 * 4096,
        "future_logits_compared": 51864,
        "revision_direct": {**valid, "max_abs_diff": 0.0501, "cosine_similarity": 0.99998},
        "hidden": {**valid, "rmse": 0.00501},
        "blank": {**valid, "max_abs_diff": 0.003},
        "revision_equal": False,
        "revision_greedy_margin": 0.0,
        "max_future_delta": 1e-10,
    }
    del other["beam8_equal"]
    summary = aggregate([row, other])
    assert summary["revision_greedy_margin"] == {"count": 1, "ties": 1, "min": 0.0, "max": 0.0}
    assert summary["future_boundaries"] == summary["future_responses"] == 16
    assert summary["future_kv_bytes_compared"] == 127 * 4096
    assert summary["future_logits_compared"] == 16 * 51864
    assert summary["failed_endpoints"] == 1
    assert summary["failed_by_check"] == {
        "blank.max_abs": 1,
        "hidden.rmse": 1,
        "revision_direct.max_abs": 1,
        "revision_direct.cosine": 1,
        "revision.ids": 1,
        "future": 1,
    }
    assert summary["beam8_equal"] == {"count": 1, "matched": 1}
    assert summary["beam3_equal"] == {"count": 2, "matched": 2}
    assert "trial" not in json.dumps(summary) and "[99999]" not in json.dumps(summary)
    assert summary["failed_endpoints_by_group"] == {
        "live_tensor_limits_or_blank_winner": 0,
        "revision_tensor_limits": 1,
        "tensor_limits_or_blank_winner": 1,
        "search_ids": 1,
        "rmse_only": 0,
    }
    only_rmse = {**row, "trial": 103, "logits": {**valid, "rmse": 0.0051}}
    both = {**other, "trial": 104, "blank_winner_delta": 1, "beam3_equal": False}
    mixed = aggregate([row, other, only_rmse, both])
    assert mixed["failed_endpoints"] == 3
    assert mixed["failed_endpoints_by_group"] == {
        "live_tensor_limits_or_blank_winner": 1,
        "revision_tensor_limits": 2,
        "tensor_limits_or_blank_winner": 2,
        "search_ids": 2,
        "rmse_only": 1,
    }
    with pytest.raises(ValueError, match="distinct"):
        aggregate([row, row])


def _gate_alignment_fixture(tmp_path, **overrides):
    data = metered_report()
    v2 = data["kernels"]["v2"]
    mask = bytes([0, 0, 0, 1, 1, 1, 1])
    v2["wake_mask_sha256"] = hashlib.sha256(mask).hexdigest()
    v2["silent"]["full_chunk_ms"]["count"] = v2["gated_arrivals"] = 3
    probe = {k: data[k] for k in ("split", "checkpoint_sha256", "val_index_sha256", "quant")}
    probe.update(trial=1, day=0, bins=152, kv_cache="q8_0", weight_sha256="c" * 64)
    (tmp_path / "probe.json").write_text(json.dumps(probe))
    blanks = np.ones(152, dtype="<f4")
    blanks[48:50] = 0.5
    blanks.tofile(tmp_path / "blank.f32")
    entries = {
        "trial_ids": [1],
        "days": [0],
        "n_bins": [128],
        "word_intervals_ms": [[640, 800], [1000, 1600]],
        "word_intervals_valid": [True],
        "word_intervals_offsets": [0, 2],
        **overrides,
    }
    archive = tmp_path / "words.npz"
    np.savez(archive, **{"val/" + k: v for k, v in entries.items()})
    meta = {
        "format": "historical_word_alignments_v1",
        "scope": "past_only_from_scratch",
        "init": "none",
        "manifest": {"val_index_sha256": data["val_index_sha256"]},
        "npz_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
    }
    path = tmp_path / "words.json"
    path.write_text(json.dumps(meta))
    return data, path


def test_word_times_classify_verified_decisions_without_changing_them(tmp_path):
    from metal_work import verify_gate

    data, path = _gate_alignment_fixture(tmp_path)
    work = data["kernels"]["v2"]["work"]
    work["live_trace"] = [
        {"closed": i < 3, "wall_ms": i + 1, "commands": [{"gpu_ms": 0.25}, {"gpu_ms": 0.5}]} for i in range(7)
    ]
    result = verify_gate(data, tmp_path, alignments=path)
    timing = result.pop("word_timing")
    assert result == verify_gate(data, tmp_path)
    assert timing["closed_during_word_span"] == 1 and timing["no_open_full_chunk"] == 0
    assert timing["first_open_minus_word_onset_ms"]["p50"] == 640
    before, during, after, missing = timing["phases"].values()
    assert before["chunks"] == before["closed"] == 2
    assert during["chunks"] == 3 and during["closed"] == 1
    assert during["wall_ms"]["p50"] == 4 and during["gpu_ms"]["p50"] == 0.75
    assert after["chunks"] == 2 and after["closed"] == missing["chunks"] == 0
    assert "private" not in json.dumps(timing) and "trial" not in json.dumps(timing)
    work["live_trace"][0]["closed"] = False
    with pytest.raises(ValueError, match="aligned gate trace"):
        verify_gate(data, tmp_path, alignments=path)


def test_word_timing_keeps_missing_spans_and_no_wake_separate(tmp_path):
    from metal_work import verify_gate

    data, path = _gate_alignment_fixture(tmp_path, word_intervals_valid=[False])
    timing = verify_gate(data, tmp_path, alignments=path)["word_timing"]
    assert timing["phases"]["unaligned"] == {"closed": 3, "chunks": 7}
    assert timing["unaligned_recordings"] == 1 and timing["no_open_full_chunk"] == 0
    data, path = _gate_alignment_fixture(tmp_path)
    np.ones(152, dtype="<f4").tofile(tmp_path / "blank.f32")
    v2 = data["kernels"]["v2"]
    v2["wake_mask_sha256"] = hashlib.sha256(bytes(7)).hexdigest()
    v2["silent"]["full_chunk_ms"]["count"] = v2["gated_arrivals"] = 7
    timing = verify_gate(data, tmp_path, alignments=path)["word_timing"]
    assert timing["aligned_recordings"] == timing["no_open_full_chunk"] == 1
    assert timing["first_open_minus_word_onset_ms"] is None
    assert timing["phases"]["overlaps_word_span"] == {"closed": 3, "chunks": 3}


@pytest.mark.parametrize(
    "change",
    [
        {"days": [2]},
        {"n_bins": [129]},
        {"word_intervals_offsets": [0, 1]},
        {"word_intervals_ms": [[640, 800], [1200, 2561]]},
        {"word_intervals_ms": [[640, 800], [500, 590]]},
        {"word_intervals_ms": [[640, 800]], "word_intervals_offsets": [0, 1]},
    ],
)
def test_aligned_gate_rejects_cross_recording_or_malformed_timing(tmp_path, change):
    from metal_work import verify_gate

    data, path = _gate_alignment_fixture(tmp_path, **change)
    with pytest.raises(ValueError, match="alignment|word"):
        verify_gate(data, tmp_path, alignments=path)


def test_aligned_gate_binds_archive_to_validation_index_and_scope(tmp_path):
    from metal_work import verify_gate

    data, path = _gate_alignment_fixture(tmp_path)
    meta = json.loads(path.read_bytes())
    for change in [
        {"scope": "unknown"},
        {"npz_sha256": "0" * 64},
        {"manifest": {"val_index_sha256": "unrelated"}},
    ]:
        path.write_text(json.dumps({**meta, **change}))
        with pytest.raises(ValueError, match="Unpaired validation"):
            verify_gate(data, tmp_path, alignments=path)


def test_gate_verification_reconstructs_window_expiry_latch_and_final_flush(tmp_path):
    from metal_work import verify_gate

    data = metered_report()
    v2 = data["kernels"]["v2"]
    v2["ctc_threshold"] = 0.5
    mask = bytes([0, 0, 0, 1, 1, 1, 1])
    v2["wake_mask_sha256"] = hashlib.sha256(mask).hexdigest()
    v2["silent"]["full_chunk_ms"]["count"] = v2["gated_arrivals"] = 3
    meta = {k: data[k] for k in ("split", "checkpoint_sha256", "val_index_sha256", "quant")}
    meta.update(trial=1, day=0, bins=152, kv_cache=v2["kv_cache"], weight_sha256="c" * 64)
    (tmp_path / "probe.json").write_text(json.dumps(meta))
    trace = np.ones(152, dtype="<f4")
    trace[[15, 47, 48]] = 0.5  # The hit at 15 expired before the one at 47.
    trace[112:] = 0.0  # The last arrival and flush never participate in this hash.
    trace.tofile(tmp_path / "blank.f32")
    assert verify_gate(data, tmp_path)["silent_chunks"] == 3
    combined = deepcopy(data)
    combined["modes"]["pass2"] = deepcopy(data["modes"]["beam3"])
    combined["trials"].append({**combined["trials"][0], "mode": "pass2", "revision_fallback": False})
    assert verify_gate(combined, tmp_path) == verify_gate(data, tmp_path)
    combined["trials"][-1]["revision_fallback"] = True
    with pytest.raises(ValueError, match="fallback"):
        verify_gate(combined, tmp_path)
    alternate = deepcopy(data)
    config = alternate["kernels"]["v2"]
    for hits, silent in [(1, 0), (32, 7)]:
        config["ctc_min_frames"] = hits
        config["silent"]["full_chunk_ms"]["count"] = config["gated_arrivals"] = silent
        config["wake_mask_sha256"] = hashlib.sha256(bytes([int(hits == 1)] * 7)).hexdigest()
        assert verify_gate(alternate, tmp_path)["silent_chunks"] == silent
    for invalid in (0, 33, True, 1.5):
        config["ctc_min_frames"] = invalid
        with pytest.raises(ValueError, match="Invalid CTC frame count"):
            verify_gate(alternate, tmp_path)
    # A longer input may have a valid rolling probe, even though benchmark
    # timing includes only full arrivals up to the last cacheable quantum.
    meta["neural_capacity"] = 53
    (tmp_path / "probe.json").write_text(json.dumps(meta))
    limited = deepcopy(data)
    limited["latency_ms"]["full_chunk"]["count"] = 3
    limited["kernels"]["v2"]["wake_mask_sha256"] = hashlib.sha256(mask[:3]).hexdigest()
    assert verify_gate(limited, tmp_path)["full_chunks"] == 3
    del meta["neural_capacity"]
    (tmp_path / "probe.json").write_text(json.dumps(meta))
    v2.update(ctc_gated=False, gated_arrivals=0)
    assert verify_gate(data, tmp_path)["full_chunks"] == 7
    with pytest.raises(ValueError, match="shadow run"):
        verify_gate(data, tmp_path, sweep=True)
    v2["work"]["live_trace"] = [{"closed": not bit} for bit in mask]
    empty = hashlib.sha256(bytes(8)).digest()
    digests = bytearray(empty * (4 * len(mask)))
    digests[128 + 64] ^= 1  # A display change at the second arrival.
    v2["gate_audit"] = {"count": 7, "arrival_digests": base64.b64encode(digests).decode()}
    grid = verify_gate(data, tmp_path, sweep=True)["sensitivity"]
    assert len(grid) == 18
    for row in grid:
        assert row["closed"] == (0 if row["hits"] == 1 else 3)
        assert row["nonempty_display"] == int(row["hits"] == 2)
        assert row["nonempty_ids"] == row["nonempty_commit"] == 0
    assert "arrival_digests" not in json.dumps(grid)
    v2.update(ctc_gated=True, gated_arrivals=3)
    with pytest.raises(ValueError, match="shadow run"):
        verify_gate(data, tmp_path, sweep=True)
    v2.update(ctc_gated=False, gated_arrivals=0)
    trace[16] = 0
    trace.tofile(tmp_path / "blank.f32")
    with pytest.raises(ValueError, match="Wake mask"):
        verify_gate(data, tmp_path)
    trace[0] = np.nan
    trace.tofile(tmp_path / "blank.f32")
    with pytest.raises(ValueError, match="Invalid CTC"):
        verify_gate(data, tmp_path)
    meta["kv_cache"] = "fp16"
    (tmp_path / "probe.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Unpaired"):
        verify_gate(data, tmp_path)


def test_projection_reuse_requires_identical_codes_scales_bias_and_a_local_representative(tmp_path):
    from metal_work import projected_rows

    n = 132
    codes = np.ones((n, 32), dtype="i1")
    params = np.ones((n, 2), dtype="<f2")
    bias = np.zeros(n, dtype="<f2")
    params[[124, 126], 0] = 2
    bias[[125, 127]] = 3
    weights = codes.tobytes() + params.tobytes() + bias.tobytes()
    tokens = json.dumps({"eos_id": 118, "wait_id": 121}).encode()
    (tmp_path / "metal_weights.bin").write_bytes(weights)
    (tmp_path / "tokenizer_meta.json").write_bytes(tokens)
    manifest = {
        "split": "val",
        "arch_variant": "metal",
        "metal": {
            "version": 2,
            "tensors": {"vocab": {"rows": n, "cols": 32, "offset": 0, "bits": 8, "group": 32}},
            "weight_sha256": hashlib.sha256(weights).hexdigest(),
            "sidecar_sha256": {"tokenizer_meta.json": hashlib.sha256(tokens).hexdigest()},
        },
    }
    # Only 122/123, 126/127 and 130/131 can reuse both row dots.
    assert projected_rows(manifest, tmp_path) == n - 6
    manifest["metal"]["version"] = 1
    assert projected_rows(manifest, tmp_path, engine_version=2) == n - 6
    manifest["metal"]["version"] = 2
    (tmp_path / "metal_weights.bin").write_bytes(weights + b"x")
    with pytest.raises(ValueError, match="Incorrect packed"):
        projected_rows(manifest, tmp_path)
    manifest["metal"]["version"] = 1
    assert projected_rows(manifest, tmp_path) == n


def test_trace_recounts_each_dispatch_group_tail_and_surviving_parent(tmp_path, monkeypatch):
    import metal_work as work

    data = metered_report()
    data["trials"][0]["bins"] = 17  # exactly one measured arrival
    pack = workload_manifest()
    pack.update(
        checkpoint_sha256="abc", val_index_sha256="def", is_architecture_stub=False, n_layers=1, quant="w8"
    )
    data.update(d_model=128, n_heads=2, n_layers=1)
    pack["metal"].update(weight_sha256="c" * 64, version=2)
    (tmp_path / "bundle_manifest.json").write_text(json.dumps(pack))
    monkeypatch.setattr(work, "projected_rows", lambda pack, folder, **options: 256)
    opts = {"visible": 20, "beam": 3, "cache": "q8_0"}
    costs = work.operands(pack, prefix=4, steps=1, active_rows=[2], **opts)
    extra = work.operands(pack, prefix=10, steps=0, projected=9, **opts)["prefill"]
    # Nine forced positions require two vocabulary loads but one decoder prefill.
    assert extra["weight_bytes"] == 512 + 10 * 132 + 2 * 134 * 256
    first = costs["expansion"][0]
    total = {k: v + extra[k] for k, v in costs["full_chunk"].items()}

    def quantity(n):
        return {"p50": n, "p95": n, "p99": n, "total": n}

    def summary(item):
        return {
            "count": 1,
            "operands": {
                "linear_macs": item["macs"],
                "attention_macs": 0,
                **{k: item[k] for k in ("weight_bytes", "kv_read_bytes", "kv_write_bytes")},
            },
            **{k: quantity(v) for k, v in item.items() if k != "kv_write_bytes"},
        }

    detail = data["kernels"]["v2"]
    detail.pop("silent")
    metrics = detail["work"]
    metrics.pop("silent_chunk")
    command = {
        "submissions": 1,
        "compute_encoders": 1,
        "cpu_gpu_waits": 1,
        "dispatches": 8,
        "direct_dispatches": 6,
        "indirect_dispatches": 2,
        "indirect_ranges": 4,
        "empty_ranges": 3,
        "gpu_ms": 1.5,
    }
    later = {
        **command,
        "dispatches": 2,
        "direct_dispatches": 2,
        "indirect_dispatches": 0,
        "indirect_ranges": 0,
        "empty_ranges": 0,
        "gpu_ms": 0.5,
    }
    gpu = {k: command[k] + later[k] for k in command}
    data["latency_ms"]["full_chunk"] = {"count": 1, "p50": 3, "p95": 3, "p99": 3}
    metrics.update(
        encoder=summary(costs["encoder"]),
        prefill=summary(costs["prefill"]),
        expansion=summary(first),
        forced=summary(extra),
        active_chunk=summary(total),
        full_chunk=summary(total),
        all_launches=gpu,
        expansion_rows=quantity(2),
        expansion_dispatches=quantity(2),
        full_chunk_launches={
            "totals": gpu,
            "gpu_ms": {"count": 1, "p50": 2, "p95": 2, "p99": 2},
            "submissions": quantity(2),
            "dispatches": quantity(10),
            "cpu_gpu_waits": quantity(2),
        },
    )
    event = {
        "visible": 20,
        "prefix": 4,
        "beam": 3,
        "closed": False,
        "wall_ms": 3,
        "encoder": costs["encoder"],
        "prefill": costs["prefill"],
        "commands": [command, later],
        "expansion": [{"parents": 2, "dispatches": 2, "cost": first}],
        "forced": [{"tokens": 10, "projected": 9, "cost": extra}],
        "full_chunk": total,
    }
    metrics["live_trace"] = [event]
    assert work.verify_trace(data, tmp_path)["verified_commands"] == 2
    assert "live_trace" not in work.extract(data)["work"]
    for field, bad in (
        ("wall_ms", 3.5),
        ("visible", 36),
        ("second_draft", True),
        ("commands", [command]),
        ("commands", [{**command, "indirect_dispatches": 3, "direct_dispatches": 5}, later]),
        ("commands", [{**command, "empty_ranges": 2}, later]),
        ("expansion", [{"parents": 2, "dispatches": 1, "cost": first}]),
        ("expansion", [{"parents": 3, "dispatches": 2, "cost": first}]),
        ("forced", [{"tokens": 10, "projected": 8, "cost": extra}]),
        ("closed", True),
    ):
        metrics["live_trace"] = [{**event, field: bad}]
        with pytest.raises(ValueError, match="trace|traced"):
            work.verify_trace(data, tmp_path)
    with pytest.raises(ValueError, match="geometry"):
        work.operands(pack, prefix=4, steps=0, projected=5, **opts)


def test_revision_draft_requires_same_recording_and_accepted_ids():
    from metal_work import _draft_inputs

    data = report()
    prior = data["trials"][0]
    prior.update(ids=[1, 2, 3], revision_fallback=False)
    turn = {**prior, "mode": "pass2"}
    data["trials"].append(turn)
    assert _draft_inputs(data, [turn], [True]) == [(3, True)]
    assert _draft_inputs(data, [turn], [None]) == [(0, False)]
    turn["ids"] = [1, 8]
    assert _draft_inputs(data, [turn], [False]) == [(3, False)]
    for changes in ({"ids": [7]}, {"day": 1}, {"trial": 3}, {"bins": 100}):
        with pytest.raises(ValueError, match="draft"):
            _draft_inputs(data, [{**prior, **changes}], [True])
    with pytest.raises(ValueError, match="draft"):
        _draft_inputs(data, [turn], [])
    with pytest.raises(ValueError, match="draft"):
        _draft_inputs(data, [turn], [1])
    prior["ids"] = [1] * data["max_tokens"]
    with pytest.raises(ValueError, match="draft"):
        _draft_inputs(data, [turn], [False])


def test_batched_revision_shares_weight_reads_and_recounts_rejections():
    from metal_work import checked_work, operands

    pack = workload_manifest()
    pack["pass2_max_bins"] = 252
    pack["metal"]["tensors"]["cross_kv"] = {"bytes": 1000, "raw": False}
    args = {"visible": 0, "prefix": 12, "beam": 1, "steps": 0, "revision_bins": 37}
    one, eight, nine = [operands(pack, **args, projected=n)["prefill"] for n in (1, 8, 9)]
    assert one["weight_bytes"] == eight["weight_bytes"]
    assert nine["weight_bytes"] - one["weight_bytes"] == pack["metal"]["tensors"]["vocab"]["bytes"]
    assert nine["macs"] - one["macs"] == 8 * pack["vocab_size"] * pack["d_model"]
    assert one["kv_read_bytes"] == nine["kv_read_bytes"]

    data = metered_report()
    v2 = data["kernels"]["v2"]
    work = v2["work"]
    data["latency_ms"]["pass2_turn"] = {"count": 3}
    work["revision_draft_checks"] = [True, False, None]
    work["revision"] = {
        name: {"count": count, "operands": {"weight_bytes": weight}}
        for name, count, weight in (
            ("turn", 3, 20),
            ("encoder", 3, 12),
            ("prefill", 2, 4),
            ("verification", 2, 4),
        )
    }
    checked_work(data)
    for flags in ([True, False], [True, True, None], [1, False, None], [True, False, False]):
        work["revision_draft_checks"] = flags
        with pytest.raises(ValueError, match="revision"):
            checked_work(data)


@pytest.mark.parametrize(("prefix", "second_stream"), [(2, 0), (5, 0), (6, 51200), (13, 51200)])
def test_live_beam_draft_shares_the_prompt_and_keeps_the_retry(prefix, second_stream):
    from metal_work import operands

    pack = workload_manifest()
    pack["metal"]["tensors"]["dec.0.qkv"] = {"bytes": 51200, "rows": 384, "cols": 128, "raw": False}
    opt = {"visible": 68, "prefix": prefix, "beam": 3, "cache": "q8_0"}
    baseline = operands(pack, **opt, steps=2)
    single = operands(pack, **opt, steps=1, active_rows=[3])
    hit = operands(pack, **opt, steps=1, beam_draft=True)
    miss = operands(pack, **opt, steps=2, beam_draft=False)
    stop = operands(pack, **opt, steps=0, beam_draft=False)
    draft = stop["prefill"]
    assert draft == hit["prefill"] == miss["prefill"]
    # Each sibling can see the prompt and itself. No sibling can read the other two.
    assert draft["macs"] == single["prefill"]["macs"] + single["expansion"][0]["macs"]
    assert draft["weight_bytes"] == single["prefill"]["weight_bytes"] + 3 * 132 + second_stream
    assert draft["kv_read_bytes"] == single["prefill"]["kv_read_bytes"] + 3 * (128 * 2 + 2 * 4) * 2
    assert hit["expansion"] == baseline["expansion"][1:]
    assert miss["expansion"] == baseline["expansion"]
    assert hit["full_chunk"]["macs"] == baseline["full_chunk"]["macs"]
    assert hit["full_chunk"]["weight_bytes"] == baseline["full_chunk"]["weight_bytes"] - (
        51200 + 512 + 256 * 134 - second_stream
    )
    assert miss["full_chunk"]["macs"] == baseline["full_chunk"]["macs"] + single["expansion"][0]["macs"]
    for bad in ({"beam": 1}, {"prefix": 14}, {"beam_draft": 1}, {"projected": 2}, {"steps": 32 - prefix}):
        with pytest.raises(ValueError, match="geometry"):
            operands(pack, **{**opt, "steps": 0, "beam_draft": True, **bad})


def test_live_beam_draft_counters_require_gpu_search_and_a_prompt():
    from metal_work import checked_work

    data = metered_report()
    v2 = data["kernels"]["v2"]
    work = v2["work"]
    v2.update(requested_gpu_search=True, requested_beam_draft=True)
    work["beam_drafts"] = {"attempted": 1, "accepted": 1}
    assert "prefill" not in work
    with pytest.raises(ValueError, match="beam draft"):
        checked_work(data)
    for attempted, accepted in ((2, 1), (1, 2), (0, 0), (1, True)):
        work["second_drafts"] = {"attempted": attempted, "accepted": accepted}
        with pytest.raises(ValueError, match="second beam draft"):
            checked_work(data)


@pytest.mark.parametrize("prefix", [2, 4, 5, 6, 8, 10])
def test_second_draft_reuses_one_weight_pass_and_retries_from_the_first_miss(prefix):
    from metal_work import operands

    pack = workload_manifest()
    pack["pass2_max_bins"] = 64
    pack["metal"]["tensors"]["dec.0.qkv"] = {"bytes": 51200, "rows": 384, "cols": 128, "raw": False}
    opt = {"visible": 68, "prefix": prefix, "beam": 3, "cache": "q8_0"}
    base = operands(pack, **opt, steps=3)
    one = operands(pack, **opt, steps=2, beam_draft=True)
    both = operands(pack, **opt, steps=1, beam_draft=True, second_draft=True)
    partial = operands(pack, **opt, steps=2, beam_draft=True, second_draft=False)
    miss = operands(pack, **opt, steps=3, beam_draft=False, second_draft=False)
    assert both["prefill"] == partial["prefill"] == miss["prefill"]
    assert both["prefill"]["weight_bytes"] == one["prefill"]["weight_bytes"] + 3 * 132
    assert both["prefill"]["macs"] == one["prefill"]["macs"] + base["expansion"][1]["macs"]
    assert both["full_chunk"]["macs"] == base["full_chunk"]["macs"]
    assert both["full_chunk"]["kv_write_bytes"] == base["full_chunk"]["kv_write_bytes"]
    assert both["expansion"] == base["expansion"][2:]
    assert partial["expansion"] == base["expansion"][1:]
    assert miss["expansion"] == base["expansion"]
    for invalid in (
        {"prefix": 11},
        {"beam_draft": None},
        {"beam_draft": False},
        {"second_draft": 1},
        {"steps": 31 - prefix},
        {"revision_bins": 63},
    ):
        with pytest.raises(ValueError, match="geometry"):
            operands(pack, **{**opt, "steps": 0, "beam_draft": True, "second_draft": True, **invalid})


def test_dispatched_dot_counts_include_ctc_alignment_and_prompt_padding():
    from metal_work import _attention_tiles, operands

    pack = workload_manifest()
    pack.update(d_model=512, n_heads=8)
    metal = pack["metal"]
    metal["tensors"]["ctc"] = {"rows": 28, "cols": 512, "raw": False, "bytes": 28728}
    costs = operands(pack, visible=20, prefix=6, beam=3, steps=1, cache="q8_0", beam_draft=True)
    event = {
        "visible": 20,
        "prefix": 6,
        "beam_draft": True,
        "encoder": costs["encoder"],
        "prefill": costs["prefill"],
        "expansion": [{"parents": 3, "cost": costs["expansion"][0]}],
        "forced": [],
        "full_chunk": costs["full_chunk"],
    }
    rows = _attention_tiles(pack, [event], cache="q8_0")
    # Four extra output channels for CTC and a masked 16-by-32 source block.
    enc = 16 * 4 * 512 + 1024 * (16 * 32 - (16 * 20 - 120))
    # Six prompt rows round up to eight. Three draft vectors stay exact.
    # Cross attention handles all nine queries with two 8-by-32 tiles.
    stack = 2 * (6 * 512 * 512 + 2 * 512 * metal["decoder_ffn_dim"])
    prompt = 2 * stack + 2048 * (16 * 32 - 9 * 20)
    step = 2048 * (8 * 32 - 3 * 20)
    for component, base, padding in (
        ("encoder", event["encoder"], enc),
        ("prefill", event["prefill"], prompt),
        ("expansion", costs["expansion"][0], step),
        ("full_chunk", event["full_chunk"], enc + prompt + step),
    ):
        stats = rows[component]
        assert stats["dot_macs"]["total"] == base["macs"] + padding
        assert stats["dot_flops"]["p95"] == 2 * stats["dot_macs"]["p95"]
        assert stats["read_bytes"]["total"] == base["weight_bytes"] + stats["kv_read_bytes"]["total"]


@pytest.mark.parametrize(("prefix", "depth"), [(2, 4), (4, 4), (5, 3)])
def test_deep_drafts_preserve_ancestry_and_charge_all_siblings_once(prefix, depth):
    from metal_work import DRAFTS, operands

    pack = workload_manifest()
    opt = {"visible": 20, "beam": 3, "prefix": prefix, "cache": "q8_0"}
    baseline = operands(pack, steps=depth, **opt)
    first = operands(pack, steps=depth - 1, beam_draft=True, **opt)
    for accepted in range(depth + 1):
        flags = {name: i < accepted for i, name in enumerate(DRAFTS[:depth])}
        run = operands(pack, steps=depth - accepted, **opt, **flags)
        assert run["expansion"] == baseline["expansion"][accepted:]
        assert run["prefill"]["macs"] == baseline["prefill"]["macs"] + sum(
            step["macs"] for step in baseline["expansion"]
        )
        assert run["prefill"]["weight_bytes"] == first["prefill"]["weight_bytes"] + (depth - 1) * 3 * 132
        assert (
            run["prefill"]["kv_read_bytes"] == first["prefill"]["kv_read_bytes"] + (depth - 1) * 3 * 264 * 2
        )
    for bad in (
        {"prefix": 6},
        {"beam_draft": None},
        {"second_draft": False},
        {"third_draft": 1},
        {"prefix": 5, "fourth_draft": False},
    ):
        with pytest.raises(ValueError, match="geometry"):
            operands(pack, steps=0, **{**opt, **flags, **bad})


@pytest.mark.parametrize(
    ("proposed", "output", "common", "match"),
    [
        ([1, 2, 3], [1, 2, 3], 3, True),
        ([1, 2, 3], [], 0, False),
        ([1, 2, 3], [8, 2, 3], 0, False),
        ([1, 2, 3], [1], 1, False),
        ([1, 2, 3], [1, 2, 8], 2, False),
        ([1, 2, 3], [1, 2, 3, 4], 3, False),
        (list(range(12)), list(range(12)), 12, True),
        (list(range(15)), list(range(15)), 12, False),
        (list(range(15)), list(range(12)) + [8], 12, False),
    ],
)
def test_verified_revision_rows_stop_at_first_disagreement_or_eos(proposed, output, common, match):
    from metal_work import _verified_rows

    assert _verified_rows(proposed, output, 4, common + 1, match) == min(12, len(proposed))
    for rejected, accepted in [(True, match), (common, match), (common + 2, match), (common + 1, not match)]:
        with pytest.raises(ValueError, match="boundary"):
            _verified_rows(proposed, output, 4, rejected, accepted)
    for prefix in (False, 0, 6, 17):
        with pytest.raises(ValueError, match="prefix"):
            _verified_rows(proposed, output, prefix, common + 1, match)


def test_partial_verification_removes_prefill_on_a_miss_and_cannot_skip_a_row():
    from metal_work import checked_work

    data = metered_report()
    data["latency_ms"]["pass2_turn"] = {"count": 3}
    v2 = data["kernels"]["v2"]
    v2["requested_gpu_search"] = True
    work = v2["work"]
    work["revision_draft_checks"] = [True, False, None]
    work["revision"] = {
        name: {"count": count, "operands": {"weight_bytes": weight}}
        for name, count, weight in (
            ("turn", 3, 20),
            ("encoder", 3, 12),
            ("prefill", 1, 4),
            ("verification", 2, 4),
        )
    }
    for rows in ([4, 2], [4, False, 0], [4, 0, 0], [4, 1, 1], [4, 17, 0], [1, 1, 0]):
        work["revision_draft_rows"] = rows
        with pytest.raises(ValueError, match="continuation"):
            checked_work(data)
    work["revision_draft_rows"] = [4, 1, 0]
    checked_work(data)
    v2["requested_gpu_search"] = False
    with pytest.raises(ValueError, match="continuation"):
        checked_work(data)


@pytest.mark.parametrize(
    "invalid,message",
    [
        ({"indirect_program_builds": 0}, "indirect program"),
        ({"indirect_program_resizes": 7}, "indirect program"),
        ({"indirect_commands_encoded": 2}, "indirect program"),
        ({"indirect_program_resizes": True}, "indirect program"),
        ({"source_page_bins": 0}, "indirect program"),
        ({"trimmed_turns": 0}, "source page"),
        ({"trimmed_source_bytes": 129}, "source page"),
        ({"trimmed_source_bytes": -128}, "source page"),
    ],
)
def test_indirect_program_updates_are_separate_from_execution(invalid, message):
    from metal_work import checked_work, extract

    report = metered_report()
    stats = {
        "indirect_searches": 7,
        "indirect_program_builds": 1,
        "indirect_program_resizes": 2,
        "indirect_commands_encoded": 15,
        "trimmed_turns": 1,
        "trimmed_source_bytes": 128 * 38016,
        "source_page_bins": 128,
    }
    engine = report["kernels"]["v2"]
    engine.update(stats)
    result = extract(report)
    assert all(result[k] == v for k, v in stats.items())
    assert result["work"]["all_launches"]["dispatches"] == 42
    engine.update(invalid)
    with pytest.raises(ValueError, match=message):
        checked_work(report)


@pytest.mark.parametrize("use_file", [False, True])
def test_fitted_checkpoint_uses_the_training_index_verified_at_load(tmp_path, monkeypatch, use_file):
    import export_sirloin_metal_pack as export

    path = tmp_path / "BEST.pt" if use_file else tmp_path
    run = tmp_path / "run.json"
    run.write_text(json.dumps({"manifest": {"train_index_sha256": "train-a"}}))

    def verified_checkpoint(directory, *, metal):
        assert metal and directory == path
        return "model", "metadata", {"val_index_sha256": "val"}

    monkeypatch.setattr(export, "load_checkpoint", verified_checkpoint)
    _, _, source = export.load_metal_checkpoint(path, with_training_index=True)
    assert source == {"train_index_sha256": "train-a", "val_index_sha256": "val"}
    assert export.load_metal_checkpoint(path)[2] == {"val_index_sha256": "val"}

    def changed(directory, *, metal):
        run.write_text(json.dumps({"manifest": {"train_index_sha256": "train-b"}}))
        return verified_checkpoint(directory, metal=metal)

    monkeypatch.setattr(export, "load_checkpoint", changed)
    with pytest.raises(ValueError, match="manifest changed"):
        export.load_metal_checkpoint(path, with_training_index=True)


def test_future_prompt_checks_require_a_complete_vocabulary_per_cut():
    from metal_parity import check_future_coverage

    meta = {
        "arch_variant": "metal",
        "future_boundaries": 15,
        "future_logits_compared": 15 * 51864,
        "future_kv_bytes_compared": 120 * 4096,
    }
    check_future_coverage(meta, 51864)
    for change in [
        {"future_logits_compared": 15 * 51864 - 1},
        {"future_kv_bytes_compared": 0},
        {"future_boundaries": 14},
        {"future_logits_compared": True},
    ]:
        with pytest.raises(ValueError, match="prompt comparison"):
            check_future_coverage({**meta, **change}, 51864)
    check_future_coverage({**meta, "arch_variant": "hybrid", "future_logits_compared": 0}, 51864)
    check_future_coverage({"future_boundaries": 15}, 51864)


def _archived_metal_v2():
    return json.loads((KIT.parent / "Kernels" / "benchmarks.json").read_bytes())["metal_v2"]


def test_metal_release_archive_is_aggregate_validation_only():
    data = _archived_metal_v2()
    assert data["split"] == "val" and data["external_lm"] is False
    assert data["prepared_input_lookahead_ms"] == 0
    assert data["inputs"]["extra_revision_matrix_bytes"] == 0
    assert data["inputs"]["baseline_w8_weights_bytes"] == data["inputs"]["v2_w8_weights_bytes"]
    packs = data["inputs"]["standalone_packs"]
    assert packs["w8"]["prefix_sink_payload_bytes"] == data["inputs"]["raw_prefix_sink_bytes"]
    for key, item in packs.items():
        assert item["total_bytes"] == sum(item["file_bytes"].values())
        if key in data["weights"]:
            assert item["file_bytes"]["metal_weights.bin"] == data["weights"][key]["weight_bytes"]
    for proof in data["numerics"]["pytorch"].values():
        assert proof["split"] == "val" and proof["endpoints"] == proof["perturbed_recordings"] == 713
        assert proof["max_future_delta"] == 0
        checks = proof["failed_endpoints_by_group"]
        tensor_failures = checks["tensor_limits_or_blank_winner"]
        live = checks["live_tensor_limits_or_blank_winner"]
        revision = checks["revision_tensor_limits"]
        assert max(live, revision) <= tensor_failures <= live + revision
        assert tensor_failures + checks["rmse_only"] <= proof["failed_endpoints"]
        assert checks["search_ids"] <= proof["failed_endpoints"]
        assert len(proof["summary_sha256"]) == 64
    for proof in data["numerics"]["future_jacobian"].values():
        assert proof["future_jacobian"] == 0 and proof["future_entries"] > 0

    def check_public_summary(value):
        if isinstance(value, dict):
            assert not value.keys() & {
                "text",
                "reference",
                "ids",
                "prefix_tokens",
                "spikes_file",
                "trial_id",
                "live_trace",
                "arrival_digests",
            }
            if "split" in value:
                assert value["split"] == "val"
            if {"count", "p50", "p95", "p99"} <= value.keys():
                assert value["count"] >= 0
                if value["count"]:
                    assert value["p50"] <= value["p95"] <= value["p99"]
            for child in value.values():
                check_public_summary(child)
        elif isinstance(value, list):
            for child in value:
                check_public_summary(child)
        elif isinstance(value, float):
            assert np.isfinite(value)
        elif isinstance(value, str):
            assert not any(s in value for s in ("/private/tmp/", "/Users/", "/Volumes/", "Spikes/"))

    check_public_summary(data)


@pytest.mark.parametrize(
    "group,pacing,arrivals,full,words",
    [("paced_8", "real_time_paced", 453, 445, 51), ("unpaced_713", "unpaced_compute", 40688, 39975, 4675)],
)
def test_metal_release_archive_reconciles_work_and_pacing(group, pacing, arrivals, full, words):
    sweep = _archived_metal_v2()[group]
    assert sweep["protocol"]["pacing_mode"] == pacing
    assert {row["quant"] for row in sweep["runs"].values()} >= {"w8", "w4", "w6", "mixed_w4_w6"}
    for row in sweep["runs"].values():
        assert row["live_arrivals"] == arrivals and row["modes"]["beam3"]["reference_words"] == words
        work = row["work"]
        launches = work["full_chunk_launches"]
        assert launches["gpu_ms"]["count"] == row["wall_ms"]["full_chunk_b3"]["count"] == full
        totals = launches["totals"]
        assert 0 < totals["cpu_gpu_waits"] <= totals["submissions"] == totals["compute_encoders"]
        assert totals["dispatches"] == totals["direct_dispatches"] + totals["indirect_dispatches"]
        assert 0 <= totals["empty_ranges"] <= totals["indirect_ranges"]
        assert work["sampled_peak_allocated_bytes"] >= row["metal_allocated_bytes"] > 0
        assert work["process_peak_phys_footprint_bytes"] == row["process_peak_bytes"] > 0
        assert work["full_chunk"]["count"] == full
        for phase in ["full_chunk", "expansion", "encoder", "prefill"]:
            costs = work[phase]
            assert costs["flops"]["total"] == 2 * costs["macs"]["total"]
            assert (
                costs["read_bytes"]["total"]
                == costs["weight_bytes"]["total"] + costs["kv_read_bytes"]["total"]
            )


def test_metal_release_archive_charges_speculation_and_certifies_skipped_work():
    data = _archived_metal_v2()
    live = data["unpaced_713"]["runs"]
    for name, control in data["diagnostics"]["draft_controls"].items():
        previous = live[control["baseline"]]["work"]
        current = live[name]["work"]
        saved = sum(
            current.get(k + "_drafts", {}).get("accepted", 0) for k in ("beam", "second", "third", "fourth")
        )
        assert saved == previous["expansion"]["count"] - current["expansion"]["count"]
        assert control["paired"]["identical_ids"] == 713
        assert current["full_chunk"]["macs"]["total"] >= previous["full_chunk"]["macs"]["total"]
    for key in ["paced_8", "unpaced_713"]:
        gate = data["gate"][key]["runs"]
        assert gate["gated"]["silent"]["max_decoder_ms"] == 0
        assert (
            gate["gated"]["silent"]["decoder_ms"]["count"] == gate["shadow"]["silent"]["decoder_ms"]["count"]
        )
        assert gate["gated"]["work"]["silent_chunk"]["count"] > 0
        assert gate["gated"]["work"]["silent_launches"]["totals"]["indirect_dispatches"] == 0
    for pair in data["native"]["draft"].values():
        assert pair["runs"]["draft"]["paired_to_baseline"]["pass2"]["identical_ids"] == 713


def test_metal_release_archive_holds_work_fixed_between_arrival_schedules():
    data = _archived_metal_v2()
    paired = data["matched_cadence_8"]
    checks = paired["paced_over_unpaced"]
    assert set(checks) == set(paired["unpaced"]["runs"])
    assert {
        "pace-w8-four",
        "pace-mixed-four",
        "pace-w4-four",
        "pace-w6-four",
        "pace-w8-precise-blocks",
    } <= set(checks)
    for key, check in checks.items():
        assert check["measured_full_chunks"] == 445
        assert check["ordered_outputs_equal"] and check["work_distributions_equal"]
        warm = paired["unpaced"]["runs"][key]
        if key in ("shadow", "gated"):
            paced = data["gate_first_hit"]["paced_8"]["runs"][key]
        else:
            paced = data["paced_8"]["runs"][key]
        assert warm["report_sha256"] == check["unpaced_sha256"]
        assert paced["report_sha256"] == check["paced_sha256"]
        assert warm["weight_sha256"] == paced["weight_sha256"]
        assert warm["work"]["full_chunk"] == paced["work"]["full_chunk"]
        for metric in ("p50", "p95", "p99"):
            assert check["wall"][metric] == pytest.approx(
                paced["wall_ms"]["full_chunk_b3"][metric] / warm["wall_ms"]["full_chunk_b3"][metric]
            )
            assert check["gpu"][metric] == pytest.approx(
                paced["work"]["full_chunk_launches"]["gpu_ms"][metric]
                / warm["work"]["full_chunk_launches"]["gpu_ms"][metric]
            )


def test_metal_release_archive_distinguishes_tile_payload_and_physical_traffic():
    data = _archived_metal_v2()
    assert data["host"]["measured_dram_bytes"] is None
    work = data["work_checks"]
    assert work["rebuilt_meter"]["identical_launch_counts"]
    assert work["release_trace"]["full_arrivals_compared"] == 39975
    assert work["release_trace"]["release_with_and_without_trace_all_launch_counts_equal"]
    trace = work["release_trace"]
    assert trace["no_tail"] + trace["two_forced_scores"] == trace["single_buffer_searches"] == 39975
    calls = data["unpaced_713"]["runs"]["w8_four"]["work"]["full_chunk_launches"]["totals"]
    assert calls["submissions"] == trace["single_buffer_searches"] + 2 * trace["two_forced_scores"]
    assert calls["submissions"] == trace["checks"]["verified_commands"]
    assert calls["indirect_ranges"] - calls["empty_ranges"] == trace["checks"]["verified_counts"]["expansion"]
    for key, live in [("baseline", "e51f535_w8"), ("release", "w8_four")]:
        runs = work["attention_query_tiles"]["runs"][key]
        for phase in ["full_chunk", "expansion"]:
            tiled = runs[phase]
            visible = data["unpaced_713"]["runs"][live]["work"][phase]
            assert tiled["count"] == visible["count"]
            assert tiled["dot_macs"]["total"] >= visible["macs"]["total"]
            assert tiled["dot_flops"]["total"] == 2 * tiled["dot_macs"]["total"]
            assert (
                tiled["read_bytes"]["total"]
                == tiled["kv_read_bytes"]["total"] + visible["weight_bytes"]["total"]
            )
        for field in ["kv_read_bytes", "read_bytes", "dot_macs", "dot_flops"]:
            assert runs["full_chunk"][field]["total"] == sum(
                runs[phase][field]["total"] for phase in ["encoder", "prefill", "forced", "expansion"]
            )


def test_metal_release_archive_one_hit_gate_counts_decisions_and_work():
    data = _archived_metal_v2()
    first = data["gate_first_hit"]
    assert all(sum(by_gate.values()) == 0 for by_gate in first["traces"]["changes"].values())
    for gate in [first["unpaced_713"], first["paced_8"], *data["release_gate"].values()]:
        proof = gate["verified_against_ungated_probe"]
        shadow, skipped = [gate["runs"][arm] for arm in ("shadow", "gated")]
        assert shadow["ctc_min_frames"] == skipped["ctc_min_frames"] == 1
        assert shadow["wake_mask_sha256"] == skipped["wake_mask_sha256"] == proof["wake_mask_sha256"]
        silent = skipped["silent"]
        closed = proof["silent_chunks"]
        assert closed == silent["full_chunk_ms"]["count"] == shadow["silent"]["full_chunk_ms"]["count"]
        assert 0 < closed < proof["full_chunks"]
        assert skipped["active"]["full_chunk_ms"]["count"] == proof["full_chunks"] - closed
        assert silent["total_decoder_ms"] == silent["max_decoder_ms"] == 0
        assert silent["decoder_ms"]["count"] == closed
        counts = skipped["work"]["silent_launches"]["totals"]
        assert counts["cpu_gpu_waits"] == counts["compute_encoders"] == counts["submissions"] == closed
        assert counts["indirect_ranges"] == counts["indirect_dispatches"] == 0


def test_metal_release_archive_grouped_cross_is_downstream_of_ctc():
    data = _archived_metal_v2()["numerics"]
    check = data["fp32_prep_fp16_vs_grouped_cross"]
    assert check["bit_identical_hidden"] == check["hidden_compared"] == 508933632
    assert check["bit_identical_ctc_blanks"] == check["ctc_blank_frames"] == 662674
    proof = data["pytorch"]["fp32_preprocess_q8_cross_blocks"]
    assert proof["failed_endpoints"] == proof["blank_winner_delta"] == proof["max_future_delta"] == 0
    assert proof["future_responses"] == 757
    for measurement in (
        "hidden",
        "logits",
        "revision_hidden",
        "revision_logits",
        "revision_original_preprocessing",
    ):
        assert proof[measurement]["max_abs"] <= 0.05 and proof[measurement]["min_endpoint_cosine"] >= 0.99999
    expected = {
        f"{size}-{channels}-{entry}/{cache}"
        for size in ("base", "small", "medium")
        for channels in (256, 512)
        for entry in ("single_gelu", "double_gelu")
        for cache in ("fp16", "q8_0", "q11_0", "q8_cross_blocks")
    }
    for frontend in ("frame_ln", "frame_ln_stationary"):
        rows = data["release_synthetic"][frontend]["rows"]
        assert set(rows) == expected
        assert all(row["max_future_delta"] == 0 for row in rows.values())


def test_metal_release_archive_perturbs_future_inputs_for_all_geometries():
    data = _archived_metal_v2()
    perturb = data["work_checks"]["release_future_perturbation"]
    assert perturb["max_future_delta"] == 0
    assert perturb["cases"] == 2 * 3 * 2 * 2 * 4
    assert perturb["future_logits_compared"] == perturb["future_boundaries"] * 51864
    assert perturb["future_kv_bytes_compared"] > 0
    assert perturb["future_boundaries"] == sum(
        entry["future_boundaries"]
        for group in data["numerics"]["release_synthetic"].values()
        for entry in group["rows"].values()
    )
    assert perturb["combined_arrival_checks"] == 9 * perturb["cases"]
    assert perturb["revision_cache_checks"] == 2 * perturb["cases"]
    assert perturb["final_revision_checks"] == perturb["cases"]


def test_metal_release_projection_check_keeps_binary_and_numeric_comparisons_separate():
    archive = _archived_metal_v2()
    work = archive["work_checks"]
    diagnostic = work["revision_projection_order"]
    assert diagnostic["controls"] == 2 and diagnostic["old_projection_tail_rows"] == [3, 5, 5]
    pairs = work["release_probe_comparisons"]
    assert (
        set(diagnostic["settings"]) == set(pairs) == {"fp16", "q8", "q8_cross", "precise", "q8_cross_blocks"}
    )
    for key, comparison in pairs.items():
        assert comparison["endpoints"] == comparison["identical_live_probes"] == 713
        assert (
            comparison["identical_revision_hidden_tensors"]
            == comparison["identical_revision_decisions"]
            == 713
        )
        same = comparison["identical_all_tensor_hashes"]
        left, right = comparison["ordered_pair_sha256"]
        assert same == (left == right)
        assert comparison["strict_binary_comparison_exit_code"] == (0 if same else 1)
        assert comparison["identical_revision_logit_tensors"] == (713 if same else 710)
        control = diagnostic["settings"][key]
        assert control["changed_revision_logit_tensors"] == 3
        assert control["changed_argmax"] == control["changed_revision_tokens"] == 0
        assert control["changed_live_tensors"] == control["changed_revision_hidden_tensors"] == 0
        assert 0 < control["maximum_absolute_delta"] < 0.001
        assert control["min_endpoint_cosine"] >= 0.99999
    current = archive["numerics"]["pytorch"]
    previous = archive["numerics"]["earlier_pytorch_controls"]
    assert len(previous) == 5
    for key, old in previous.items():
        new = current[key]
        assert old["queue_job"] != new["queue_job"]
        for field in ("hidden", "blank", "logits", "revision_hidden", "weight_sha256"):
            assert old[field] == new[field]


def test_metal_release_archive_reconciles_same_weight_revision_on_matched_recordings():
    archive = _archived_metal_v2()
    revision = archive["native"]
    full = revision["release_reuse"]["runs"]["four_levels"]
    counts = full["revision_drafts"]
    observed = archive["work_checks"]["greedy_drafts"]["w8_713"]
    assert full["reuse_frontend"] and full["direct_revision_kv"]
    assert counts["verified"] == observed["compared"] == 713
    assert counts["decisions_reused"] == observed["decisions_verified"]
    assert counts["expansions_replaced"] == counts["decisions_reused"] - counts["verified"]
    assert full["work"]["revision"]["expansion"]["count"] == observed["subsequent_expansions"]
    assert counts["accepted"] + observed["continuations"] <= counts["verified"]
    assert observed["log_probability_differences"] == 0
    assert full["weight_sha256"] == archive["unpaced_713"]["runs"]["w8_four"]["weight_sha256"]
    for mode in ["beam3", "pass2"]:
        assert full["paired_to_baseline"][mode]["identical_ids"] == 713
    short = revision["release_reuse_679"]["runs"]["after_live"]
    old = revision["eligible_679"]["runs"]["e51f535_hybrid_w8"]
    assert short["eligible_live_and_revision_trials_equal_to_713_subset"] == 679
    assert old["modes"]["pass2"]["reference_words"] == short["modes"]["pass2"]["reference_words"] == 4347
    assert short["paired_to_hybrid"]["word_edit_delta"] == (
        short["modes"]["pass2"]["word_edits"] - old["modes"]["pass2"]["word_edits"]
    )
    for item, n in [(full, 713), (short, 679)]:
        assert item["wall_ms"]["pass2_turn"]["count"] == n
        assert item["work"]["revision_launches"]["gpu_ms"]["count"] == n
        assert item["work"]["revision"]["turn"]["count"] == n
    for key in ["p50", "p95", "p99"]:
        assert short["wall_ms_ratio_hybrid_over_revision"][key] == pytest.approx(
            old["wall_ms"]["pass2_turn"][key] / short["wall_ms"]["pass2_turn"][key]
        )


def test_metal_release_archive_retains_cold_start_in_medium_distribution():
    controls = _archived_metal_v2()["medium"]["fresh_process_controls"]
    runs = controls["order"]
    assert len(runs) == 12
    for label in ["parent", "w8", "w4"]:
        assert sum(run["label"] == label for run in runs) == 4
        assert controls["query_tiles"][label]["full_chunk"]["count"] == 64
    for run in runs:
        assert run["reconciled_to_untraced"]
        assert sum(command["gpu_ms"] for command in run["commands_first"]) == pytest.approx(
            run["first_gpu_ms"]
        )
        assert run["full_wall_ms"]["count"] == run["full_gpu_ms"]["count"] == 64
        assert run["subsequent_wall_ms"]["count"] == run["subsequent_gpu_ms"]["count"] == 63
        if run["first_is_slowest"]:
            assert run["first_wall_ms"] >= run["full_wall_ms"]["p99"] >= run["subsequent_wall_ms"]["p99"]


def test_metal_release_word_timing_reconciles_gate_and_calendar_counts():
    data = _archived_metal_v2()
    matches = data["gate_word_timing"]
    one = matches["release_one_hit"]
    for n, label in enumerate(("one_hit", "two_hit"), 1):
        traced = matches["release_" + label]
        assert traced["changes"] == matches[label + "_control"]["changes"]
        assert traced["max_decoder_ms_when_closed"] == 0 and traced["final_ids"] == 713
        for arm in ("shadow", "gated"):
            assert traced["runs"][arm]["ctc_min_frames"] == n
    for run in data["release_gate"].values():
        aligned = run["aligned_gate"]
        proof = run["verified_against_ungated_probe"]
        assert aligned["alignment_sha256"] == matches["alignment_sha256"]
        assert aligned["aligned_recordings"] == 713 and aligned["unaligned_recordings"] == 0
        phases = aligned["phases"]
        assert sum(x["chunks"] for x in phases.values()) == proof["full_chunks"] == 39975
        assert sum(x["closed"] for x in phases.values()) == proof["silent_chunks"]
        assert aligned["closed_during_word_span"] <= phases["overlaps_word_span"]["closed"]
        assert aligned["first_open_minus_word_onset_ms"]["count"] + aligned["no_open_full_chunk"] == 713
    checks = data["release_gate"]["w8_q8_0"]["aligned_gate"]
    for arm in ("shadow", "gated"):
        traced = one["runs"][arm]
        assert traced["first_open_minus_word_onset_ms"] == checks["first_open_minus_word_onset_ms"]
        for label, totals in checks["phases"].items():
            timing = traced["phases"][label]
            assert totals["closed"] == timing["closed"]
            if totals["chunks"]:
                assert totals["chunks"] == timing["wall_ms"]["count"] == timing["gpu_ms"]["count"]


def test_metal_release_archive_accounts_for_every_medium_source_page():
    medium = _archived_metal_v2()["medium"]
    short = medium["t15_double_1031_beam3_only"]["runs"]
    pressure = medium["t15_double_2556"]
    long = pressure["beam3_4_tokens"]["runs"]
    # 24 layers, 16 K and V heads per layer. Both formats use the same
    # table of 64-bit addresses for up to 20 independent 128-frame pages.
    for label, vector_bytes in (("w8-fp16", 128), ("w8-q8", 66), ("w4-q8", 66)):
        weight = label[:2]
        reference = short[f"v2_{weight}_v2"]
        assert long[label]["weight_sha256"] == reference["weight_sha256"]
        for run, bins, size in ((reference, 1031, 66), (long[label], 2556, vector_bytes)):
            assert run["source_page_bins"] == 128
            capacity = ((bins + 4 + 127) // 128) * 128
            assert run["source_capacity"] == capacity
            expected = capacity * 24 * 2 * 16 * size + 20 * 8
            assert run["encoder_kv_bytes"] == run["cross_kv_bytes"] == expected
            full = run["work"]["full_chunk"]
            assert full["count"] == bins // 16
            assert full["flops"]["total"] == 2 * full["macs"]["total"]
    for key, sweep in pressure["stress_48_tokens"].items():
        row = sweep["runs"][key]
        assert row["weight_sha256"] == long["w8-q8"]["weight_sha256"]
        assert row["wall_ms"]["full_chunk"]["count"] == 159
        assert row["work"]["full_chunk_launches"]["gpu_ms"]["count"] == 159
        if key == "w8-turn":
            assert row["reuse_frontend"] and row["work"]["revision"]["turn"]["count"] == 1
            assert row["wall_ms"]["pass2_turn"]["count"] == 1


def test_metal_release_one_hit_gate_holds_work_fixed_across_schedules():
    d = _archived_metal_v2()
    sweeps = d["release_gate_cadence_8"]
    summary = sweeps["matched"]
    assert summary["reports"] == 4 and summary["recordings"] == 8
    assert summary["work_distributions"] and summary["ordered_outputs"]
    first, second = (sweeps[k] for k in ("unpaced", "paced"))
    assert first["verified_against_ungated_probe"] == second["verified_against_ungated_probe"]
    mask = first["verified_against_ungated_probe"]
    assert mask["full_chunks"] == summary["full_chunks_per_report"]
    for key in ("shadow", "gated"):
        left, right = first["runs"][key], second["runs"][key]
        assert left["gate_audit"] == right["gate_audit"]
        assert left["wake_mask_sha256"] == right["wake_mask_sha256"] == mask["wake_mask_sha256"]
        assert left["work"]["full_chunk"] == right["work"]["full_chunk"]
        for row in (left, right):
            closed = row["silent"]["full_chunk_ms"]["count"]
            assert closed == mask["silent_chunks"]
            assert closed + row["active"]["full_chunk_ms"]["count"] == mask["full_chunks"]
            assert (row["silent"]["max_decoder_ms"] == 0) == row["ctc_gated"] == (key == "gated")
            if row["ctc_gated"]:
                assert all(row["gate_outputs_equal_to_baseline"].values())
                assert row["work"]["silent_launches"]["totals"]["submissions"] == closed
