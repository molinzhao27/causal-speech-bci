"""Host-only regression tests. No attached Android device is required."""

import copy
import struct
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tablet_benchmarks as bench
import tablet_bringup as bringup
import tablet_build as build
import tablet_device as device
import tablet_inputs as inputs
from pack_io import read_json, sha256, write_json
from replay_runner import check_runtime, runtime_flags

INDEX = "1" * 64
GPU = {"has_fp16": True, "has_storage16": True, "has_rounding_rte": True, "has_coopmat": True}
PACKS = {key: Path(key) for key in ("sirloin", "fettuccine", "qwen08b", "qwen2b")}
BATTERY = """Current Battery Service state:
  AC powered: false
  USB powered: false
  Wireless powered: false
  Dock powered: false
  status: 3
  Charge counter: 5034000
  level: 72
  scale: 100
"""


def test_cli_refuses_missing_val_and_reused_output_before_adb(tmp_path):
    for flags in ([], ["--val-only", "--speech-clips", "-2"], ["--val-only", "--unexpected"]):
        with pytest.raises(SystemExit):
            bringup.parse(["--bringup", "--out", str(tmp_path / "new"), "--build-only", *flags])
    with pytest.raises(SystemExit):
        bringup.parse(["--bringup", "--val-only", "--out", str(tmp_path), "--build-only"])
    script = Path(__file__).with_name("run_on_tablet.sh")
    result = subprocess.run(
        ["bash", script, "--bringup", "--build-only", "--out", tmp_path / "new"],
        env={"PYTHON": sys.executable},
        capture_output=True,
        check=False,
    )
    assert result.returncode == 2 and b"--val-only" in result.stderr and not (tmp_path / "new").exists()


@pytest.mark.parametrize("serial", ["-d", "usb", "192.168.1.2:0", "x:65536", "host:5555;touch"])
def test_connect_requires_explicit_wireless_port(monkeypatch, serial):
    monkeypatch.setattr(device, "command", lambda *_: pytest.fail("adb must not run"))
    with pytest.raises(ValueError):
        device.connect("adb", serial)


def test_power_requires_physical_unplugging_and_counter_units():
    first = device.battery(BATTERY)
    assert first == {"percent": 72.0, "unplugged": True, "charge_uah": 5034000}
    for invalid in (
        BATTERY.replace("false", "true"),
        BATTERY.replace("status: 3", "status: 2"),
        BATTERY.replace("status: 3", "status: 1"),
        BATTERY.replace("status: 3", ""),
        BATTERY.replace("USB powered:", "Other:"),
        "UPDATES STOPPED\n" + BATTERY,
    ):
        with pytest.raises(ValueError):
            device.battery(invalid)
    first.update(seconds=0, thermal_status=1, headroom=0.42, cpu_khz={"0": 900000}, gpu_hz={"gpu": 200000000})
    last = dict(first, seconds=30, percent=71, charge_uah=5001500)
    power = device.summarize([first, last])
    assert power["drain_mah"] == 32.5 and power["percent_points"] == 1
    assert not bench.failures({"power": power})
    last.update(gpu_hz={}, thermal_status=3, charge_uah=None)
    assert len(bench.failures({"power": device.summarize([first, last])})) == 2


@pytest.mark.parametrize("old", ["60000", "null"])
def test_screen_timeout_is_restored_on_interruption(monkeypatch, tmp_path, old):
    settings = {"value": old}

    def shell(_, *args):
        if args[:2] == ("settings", "get"):
            return settings["value"]
        if args[:2] == ("settings", "put"):
            settings["value"] = args[-1]
        if args[:2] == ("settings", "delete"):
            settings["value"] = "null"

    monkeypatch.setattr(device, "shell", shell)
    with pytest.raises(KeyboardInterrupt), device.screen_awake(None, tmp_path):
        assert settings["value"] == "2147483647"
        raise KeyboardInterrupt
    assert settings["value"] == old and read_json(tmp_path / "screen.json")["restored"]


def test_sensor_failure_is_durable_and_never_becomes_zero_drain(monkeypatch, tmp_path):
    row = dict(device.battery(BATTERY), thermal_status=0, headroom=0.2, cpu_khz={}, gpu_hz={})
    samples = iter([row, None])

    def sample(*_):
        if (value := next(samples)) is None:
            raise ValueError("external power")
        return value

    monkeypatch.setattr(device, "sample", sample)
    with device.monitor(None, None, tmp_path):
        pass
    report = read_json(tmp_path / "power.json")
    assert report["errors"] == ["external power"] and report["samples"] == 1
    assert report["drain_mah"] is None and report["percent_points"] is None
    assert len((tmp_path / "telemetry.jsonl").read_text().splitlines()) == 2


def test_elf_and_apk_require_aligned_embedded_arm64_bytes(tmp_path):
    data = bytearray(128)
    data[:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<H", data, 18, 183)
    struct.pack_into("<Q", data, 32, 64)
    struct.pack_into("<HH", data, 54, 56, 1)
    struct.pack_into("<II6Q", data, 64, 1, 5, 0, 0, 0, len(data), len(data), 16384)
    assert build.elf_alignment(data) == [16384]
    file = tmp_path / "test.apk"
    info = zipfile.ZipInfo("lib/" + build.LIB)
    size = 16384 - 30 - len(info.filename) - 4
    info.extra = struct.pack("<HH", 42, size) + bytes(size)
    with zipfile.ZipFile(file, "w") as archive:
        archive.writestr(info, data)
    assert build.verify_apk(file, data)["jni_offset"] == 16384
    with pytest.raises(ValueError, match="differs"):
        build.verify_apk(file, b"other")
    struct.pack_into("<Q", data, 112, 4096)
    with pytest.raises(ValueError, match="alignment"):
        build.elf_alignment(data)


def test_capability_filtered_matrix_does_not_apply_gpu_switches_to_cpu():
    jobs = dict(bench.jobs(PACKS, Path("."), GPU))
    assert len(jobs) == 20 and jobs["soak"][-1] == "1800" and bench.SOAK_ARRIVALS == 5626
    assert "--no-beam-draft" in jobs["no-draft"] and "--separate-arrivals" in jobs["separate"]
    assert "--incremental-qwen" in jobs["qwen08b-incremental"]
    assert "--live-qwen-word-boundary" in jobs["qwen2b-margin-1.5"]
    assert "--fp16-activations" in jobs["pass2-fp16"] and "--coopmat" in jobs["fettuccine-coopmat"]
    assert list(bench.variants(dict(GPU, has_rounding_rte=False, has_coopmat=False))) == [("default", [])]
    flags = {"threads": 4, "enable_coopmat": True}
    assert runtime_flags("cpu", flags) == ["--threads", "4"]
    assert runtime_flags("vulkan", flags) == ["--threads", "4", "--coopmat"]
    with pytest.raises(ValueError):
        check_runtime(dict(flags, enable_coopmat=1), "vulkan", flags)


def test_input_preparation_uses_whole_clips_and_never_scores_cropped_references(tmp_path, monkeypatch):
    path = tmp_path / "conversation_pack.json"
    binary = tmp_path / "conversation_pack.bin"
    rows = [
        {"id": str(i), "day": 5, "kind": kind, "bins": bins, "offset_bins": offset, "words": [{"text": "word"}]}
        for i, (kind, bins, offset) in enumerate([("speech", 32, 0), ("speech", 1600, 32), ("silence", 16, 1632)])
    ]
    np.zeros((1648, 512), dtype="<f2").tofile(binary)
    root = {
        "split": "val",
        "val_index_sha256": INDEX,
        "schema_version": 1,
        "participant": "T15",
        "channels": 512,
        "bin_ms": 20,
        "chunk_bins": 16,
        "file": binary.name,
        "sha256": sha256(binary),
        "dtype": "<f2",
        "clips": rows,
    }
    write_json(path, root)
    write_json(tmp_path / "tokenizer_meta.json", {"prefix_tokens": [9, 8]})
    args = SimpleNamespace(val_only=True, sirloin=tmp_path, studio_pack=path, speech_clips="1", fettuccine_corpus=None)
    monkeypatch.setattr(inputs, "load_models", lambda *_: ({}, {"sirloin": {}, "fettuccine": {}}, {}))
    out = tmp_path / "inputs"
    _, inventory = inputs.prepare(args, out)
    assert inventory["clips"] == ["0", "2"]
    assert read_json(out / "turns.json")["trials"][0]["reference"] == "word"
    assert read_json(out / "draft.json")["trials"][0]["decoder_input_ids"] == [9, 8, 4, 5]
    assert read_json(out / "conversation_pack.json")["clips"][-1]["offset_bins"] == 32
    for arm, bins in [("pass2", 1488), ("fettuccine", 1500)]:
        row = read_json(out / f"{arm}.json")["trials"][0]
        assert row["num_bins"] == bins and "reference" not in row and row["id"] == "1"
        assert (out / row["spikes"]).stat().st_size == bins * 512 * 4
    assert set(inventory["files"]) == {p.name for p in out.iterdir()}
    rows[-1]["split"] = "excluded"
    write_json(path, root)
    with pytest.raises(ValueError, match="Non-validation"):
        inputs.prepare(args, tmp_path / "rejected")
    assert not (tmp_path / "rejected").exists()


def test_checkpoint_prefix_matches_packed_sinks_for_every_cache(tmp_path):
    import sirloin_reference as live
    import torch

    model, tokens = live.make_model(channels=256, seed=42, center_tau=9.5)
    provenance = {
        "split": "val",
        "val_index_sha256": INDEX,
        "checkpoint_sha256": live.fett.model_fingerprint(model),
        "is_architecture_stub": True,
    }
    pack = tmp_path / "sirloin"
    with torch.inference_mode():
        manifest = live.metal.export_pack(
            model, tokens, provenance, pack, quant="w6", kv_cache="fp16", val_only=True, fp32_preprocess=True
        )
        for mode, reference in live.cache_variants(model, manifest, live.metal.KV_MODES, val_only=True):
            _, packed = live.from_pack(pack, manifest, tokens, val_only=True, kv_cache=mode)
            assert reference[2].keys() == packed[2].keys()
            for name, value in reference[2].items():
                assert torch.equal(value, packed[2][name]), (mode, name)


def test_offline_pack_preserves_channel_first_projection(tmp_path):
    import export_fettuccine_pack as fett
    import torch

    model, tokens = fett.make_synthetic(channels=512)
    provenance = {
        "split": "val",
        "val_index_sha256": INDEX,
        "checkpoint_sha256": fett.model_fingerprint(model),
        "is_architecture_stub": True,
    }
    pack = tmp_path / "offline"
    with torch.inference_mode():
        fett.export_pack(model, tokens, provenance, pack, val_only=True, quant="w8")
        simulator = fett.FettuccineSimulator(pack, val_only=True)
        fett.quantized_reference(model, "w8")
        trials = [torch.randn(1500, 512, generator=torch.Generator().manual_seed(42))]
        actual = simulator.adapter_features(trials, [-1])
        assert actual.transpose(1, 2).is_contiguous()
        torch.testing.assert_close(actual, model.adapter_features(trials, [-1]), atol=2e-5, rtol=1e-5)


def test_precision_checks_disallow_mislabeled_lms():
    def model(size, bits):
        return {
            "modelName": f"Qwen/Qwen3.5-{size}-Base",
            "schema": 2,
            "tensors": {"vocab": {"bits": 8}, "other": {"bits": bits}},
        }

    assert inputs.qwen_precision(model("0.8B", 8), "0.8B") == "W8"
    assert inputs.qwen_precision(model("2B", 4), "2B") == "W4E8"
    with pytest.raises(ValueError):
        inputs.qwen_precision(model("2B", 8), "2B")
    with pytest.raises(ValueError):
        inputs.qwen_precision(model("2B", 4), "0.8B")
    with pytest.raises(ValueError, match="linear"):
        inputs.qwen_precision(dict(model("2B", 4), schema=1), "2B")


def test_studio_parity_checks_scores_and_real_calls_not_skip_flags(tmp_path):
    clip = {
        "id": "v",
        "effective_bins": 16,
        "reference_words": 2,
        "live_word_edits": 0,
        "arrivals": [{"score_bits": 1, "text": "same", "woke": True}],
    }
    result = {
        "split": "val",
        "val_index_sha256": INDEX,
        "beam_draft": True,
        "fp16_activations": False,
        "enable_coopmat": False,
        "paced": True,
        "probes_enabled": False,
        "modes": "greedy",
        "closed_gate_backend": "vulkan",
        "separate_arrivals": False,
        "chained_arrivals": 1,
        "clips": [clip],
        "latency_ms": {},
        "vm_hwm_bytes": 120,
        "chunk_ms": [320],
        "chunks_over_320ms": 0,
        "backlog_completion_ms": [321],
        "backlog_over_320ms": 1,
        "backlog_latency_ms": {},
    }
    jobs = dict(bench.jobs(PACKS, tmp_path, GPU))
    inventory = {"clips": ["v"], "val_index_sha256": INDEX}

    def check(name, report):
        return bench.inspect(name, jobs[name], report, tmp_path, inventory)

    assert bench.failures(check("greedy", result)) == ["1 backlog_over_320ms"]
    write_json(tmp_path / "greedy.json", result)
    separate = dict(result, chained_arrivals=0, separate_arrivals=True)
    check("separate", separate)
    clip["arrivals"][0]["score_bits"] = 2
    with pytest.raises(ValueError, match="changed"):
        check("separate", separate)
    cpu = dict(separate, closed_gate_backend="cpu", separate_arrivals=False)
    assert check("cpu-gate", cpu)["ctc_bit_differences"] == 1
    live = dict(
        result,
        modes="beam3",
        live_qwen=True,
        live_qwen_word_boundary=True,
        live_qwen_margin=0.0,
        live_qwen_calls=1,
        live_qwen_skipped_margin=0,
    )
    clip["arrivals"][0]["live_qwen_calls"] = 1
    check("qwen2b-margin-0", live)
    write_json(tmp_path / "qwen2b-margin-0.json", live)
    clip["arrivals"][0].update(live_qwen_calls=0, live_qwen_skipped_margin=2, text="changed")
    clip["live_word_edits"] = 1
    live.update(live_qwen_calls=0, live_qwen_skipped_margin=2, live_qwen_margin=1.5)
    measured = check("qwen2b-margin-1.5", live)
    assert measured["calls_saved"] == 1 and measured["live_qwen_skipped_margin"] == 2
    assert measured["changed_displays"] == measured["extra_edits"] == 1 and not measured["margin_candidate"]
    bad = copy.deepcopy(live)
    bad["clips"][0]["arrivals"][0]["live_qwen_error"] = "device lost"
    with pytest.raises(ValueError, match="fell back"):
        check("qwen2b-margin-1.5", bad)


def test_device_probe_reports_native_width_disk_and_opt_in_capabilities(monkeypatch, tmp_path):
    shell_answers = {
        "getprop ro.product.cpu.abi": "arm64-v8a",
        "getprop ro.build.version.sdk": "35",
        "pm list features": "feature:android.hardware.vulkan.version=4206592",
        "df -k /data/local/tmp": "/dev/block/dm-1 60248864 20248864 40000000 34% /data",
        "cat /proc/meminfo": "MemTotal: 16000000 kB",
        "getconf PAGE_SIZE": "16384",
        "dumpsys battery": BATTERY,
    }
    monkeypatch.setattr(device, "shell", lambda _, *argv, **_kw: shell_answers.get(" ".join(argv), ""))

    def run(args, out):
        assert args == ["--self-test", "--coopmat", "--fp16-activations"]
        assert out == tmp_path / "capabilities.json"
        gpu = dict(GPU, device_name="fixture", subgroup_size=32)
        return {
            "split": "val",
            "self_test": True,
            "passed": True,
            "thermal_headroom": 0.31,
            "capabilities": {"vulkan_available": True, "vulkan": gpu},
        }

    runner = SimpleNamespace(_run=run)
    result = device.probe(None, runner, tmp_path)
    assert result["vulkan_version"] == "1.3.0" and result["available_kib"] == 40000000
    assert result["page_size"] == 16384 and result["ram_kib"] == 16000000
    assert not result["subgroup_16"] and result["gpu"]["subgroup_size"] == 32
    assert read_json(tmp_path / "device.json")["thermal_headroom"] == 0.31
    shell_answers["pm list features"] = "feature:android.hardware.vulkan.version=4202496"
    with pytest.raises(ValueError, match="Vulkan 1.3"):
        device.probe(None, runner, tmp_path)


def test_sensor_reader_keeps_units_and_uses_validation_only_cli(monkeypatch):
    def shell(_, *args, **_kwargs):
        return {
            ("dumpsys", "battery"): BATTERY,
            ("dumpsys", "thermalservice"): "Thermal Status: 2\n",
            ("cli", "--val-only", "--thermal-sample"): '{"split":"val","thermal_headroom":0.71}',
        }[args]

    cpu, gpu = ("/sys/devices/system/cpu/cpufreq/policy4/scaling_cur_freq", "/sys/class/devfreq/gpu/cur_freq")
    monkeypatch.setattr(device, "shell", shell)
    monkeypatch.setattr(device, "command", lambda *_a, **_kw: f"{cpu} 2100000\n{gpu} 800000000")
    row = device.sample(["adb"], "cli")
    assert row["headroom"] == 0.71 and row["thermal_status"] == 2
    assert row["cpu_khz"] == {cpu: 2100000} and row["gpu_hz"] == {gpu: 800000000}


def test_parity_journal_catches_partial_suite_and_continues(monkeypatch, tmp_path):
    args = SimpleNamespace(out=tmp_path, connect="tablet:5555")
    runner = SimpleNamespace(replay="cli", adb=["adb"], binary_sha256="b" * 64)
    commands = []

    def simulate(argv, log):
        commands.append(argv)
        assert "--val-only" in argv and "--self-test" in argv and argv[argv.index("--threads") + 1] == "4"
        assert argv[argv.index("--adb-serial") + 1] == args.connect
        directory = argv[argv.index("--out") + 1]
        assert log.stem == directory.name
        directory.mkdir()
        cases = [{"pipeline": name, "passed": True} for name, n in inputs.FIXTURE_COUNTS.items() for _ in range(n)]
        if "--fp16-activations" in argv:
            cases.pop()
        write_json(
            directory / "summary.json",
            {
                "split": "val",
                "passed": True,
                "self_test": True,
                "binary_sha256": runner.binary_sha256,
                "backend": argv[argv.index("--backend") + 1],
                "runtime": {"threads": 4},
                "cases": cases,
            },
        )

    monkeypatch.setattr(build, "run_logged", simulate)
    journal = bringup.Journal(tmp_path)
    bringup.parity(args, tmp_path / "fixtures", runner, journal, dict(GPU, has_coopmat=False))
    report = read_json(tmp_path / "summary.json")
    assert len(commands) == 4 and "--force-virtual-subgroup16" in commands[-1]
    assert report["steps"]["parity-virtual16"]["passed"] and report["unsupported"] == ["coopmat"]
    assert len(report["failures"]) == 1 and not report["steps"]["parity-fp16"]["passed"]


def test_soak_requires_full_continuous_schedule_and_power_window(tmp_path):
    jobs = dict(bench.jobs(PACKS, tmp_path, GPU))
    n = bench.SOAK_ARRIVALS
    report = {
        "split": "val",
        "val_index_sha256": INDEX,
        "beam_draft": True,
        "fp16_activations": False,
        "enable_coopmat": False,
        "paced": True,
        "probes_enabled": False,
        "modes": "greedy",
        "closed_gate_backend": "vulkan",
        "separate_arrivals": False,
        "latency_ms": {},
        "vm_hwm_bytes": 1,
        "chunk_ms": [10] * n,
        "chunks_over_320ms": 0,
        "backlog_completion_ms": [12] * n,
        "backlog_over_320ms": 0,
        "backlog_latency_ms": {},
        "soak_elapsed_ms": 1800010,
        "soak_seconds": 1800,
        "soak": {"arrivals": [{}] * n},
    }
    power = {
        "errors": [],
        "span_s": 1801,
        "max_interval_s": 32,
        "unavailable": [],
        "peak_status": 2,
        "peak_headroom": 0.68,
        "drain_mah": 178,
        "percent_points": 2,
    }
    inventory = {"val_index_sha256": INDEX}

    def check():
        write_json(tmp_path / "power.json", power)
        return bench.inspect("soak", jobs["soak"], report, tmp_path, inventory)

    assert not bench.failures(check())
    power.update(peak_headroom=1.00)
    assert bench.failures(check())
    power.update(max_interval_s=62)
    with pytest.raises(ValueError, match="power samples"):
        check()
    power.update(max_interval_s=30)
    report["soak"]["arrivals"].pop()
    with pytest.raises(ValueError, match="timeline"):
        check()


@pytest.mark.parametrize("fault", ["", "score", "binary"])
def test_matched_drafting_enforces_probe_and_token_parity(tmp_path, fault):
    order = []

    def replay(argv, out, *, probes):
        enabled = "--beam-draft" in argv
        order.append(enabled)
        if probes:
            probes.mkdir()
            for suffix in ["ctc_blank", "ctc_nonblank", "ctc_blank_winner", "encoder_hidden", "logits"]:
                altered = enabled and fault == "binary" and suffix == "logits"
                (probes / f"trial_0_{suffix}.bin").write_bytes(b"diff" if altered else b"same")
        cost = 4 if enabled else 6
        score = -0.15 if fault == "score" and enabled else -0.125
        row = {
            "num_bins": 16,
            "greedy": {"token_ids": [11], "token_logprobs": [score], "text": "test", "decode_ms": cost},
        }
        return {
            "split": "val",
            "val_index_sha256": INDEX,
            "beam_draft": enabled,
            "probes_enabled": bool(probes),
            "paced": False,
            "trials": [row],
            "chunk_ms": [cost],
            "latency_ms": {"p50": cost, "p95": cost},
        }

    runner = SimpleNamespace(_run=replay, backend="cpu", binary_sha256="4" * 64)

    def check():
        return bench.drafting(runner, Path("pack"), Path("corpus"), tmp_path / "compare", INDEX)

    if fault:
        with pytest.raises(ValueError, match="changed"):
            check()
        assert not (tmp_path / "compare/summary.json").exists()
    else:
        result = check()
        assert order == [False, True] + [False, True, True, False] * 2
        assert result["speedups"] == {"total_ms": 1.5, "decode_ms": 1.5}
        assert result["probes"] == 5
