"""Validation protocol tests that do not require a physical phone."""

from __future__ import annotations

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
    logits[0] = 4.0
    logits.tofile(right / "logits.f32")
    blank = np.zeros(152, dtype="<f4")
    blank[0] = 0.5
    blank.tofile(right / "blank.f32")
    result = metrics()
    assert result["identical_argmax"] == 6 and result["logits_compared"] == 28
    assert result["max_logit_abs"] == 4 and result["logit_rmse"] == pytest.approx((16 / 28) ** 0.5)
    assert result["ctc_blank_frames"] == 152 and result["ctc_blank_disagreements_at_0_5"] == 1
    assert result["ctc_blank_rmse"] == pytest.approx(0.5 / 152**0.5)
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
    if schema == 3:
        (folder / "metal_weights.bin").write_bytes(b"broken")
    result = transfer("CPU_AND_NE", "0", "beam8", "3")
    assert result.returncode == 2 and not log.exists()
