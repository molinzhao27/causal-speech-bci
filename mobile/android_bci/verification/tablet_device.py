"""Wireless device selection, screen state and independent soak telemetry."""

from __future__ import annotations

import itertools
import json
import re
import shlex
import subprocess
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone

from pack_io import write_json
from parity_metrics import require

# These are optional on production builds. Never substitute a zero for an
# unreadable driver counter or require root to collect one.
CLOCKS = """
for f in /sys/devices/system/cpu/cpufreq/policy*/scaling_cur_freq \
         /sys/class/devfreq/*gpu*/cur_freq /sys/class/devfreq/*mali*/cur_freq \
         /sys/class/kgsl/kgsl-3d0/gpuclk; do
    if [ -r "$f" ]; then v=$(cat "$f" 2>/dev/null) && echo "$f $v"; fi
done
exit 0
"""


def command(argv, *, optional=False):
    result = subprocess.run(argv, text=True, capture_output=True, timeout=45, check=False)
    if optional and result.returncode:
        return ""
    require(result.returncode == 0, f"{argv[0]} returned {result.returncode}: {result.stderr.strip()}")
    return result.stdout.strip()


def connect(adb, serial):
    require(
        re.fullmatch(r"(?:[a-zA-Z0-9][a-zA-Z0-9.-]*|\[[0-9A-Fa-f:]+\]):[0-9]{1,5}", serial)
        and 1 <= int(serial.rsplit(":", 1)[-1]) <= 65535,
        "Expected --connect HOST:PORT",
    )
    command([adb, "connect", serial])
    device = [adb, "-s", serial]
    require(command([*device, "get-state"]) == "device", "Authorize the wireless tablet first")
    active = [line.split()[0] for line in command([adb, "devices"]).splitlines() if line.split()[1:2] == ["device"]]
    require(active == [serial], "Leave only the selected tablet online for connectedDebugAndroidTest")
    require(shell(device, "getprop", "ro.kernel.qemu") != "1", "A physical tablet is required")
    return device


def shell(device, *args, optional=False):
    return command([*device, "shell", shlex.join(list(map(str, args)))], optional=optional)


def battery(text):
    require("UPDATES STOPPED" not in text.upper(), "Android battery reporting is simulated")
    fields = {
        k.strip().lower(): v.strip().lower() for k, sep, v in (line.partition(":") for line in text.splitlines()) if sep
    }
    sources = {k: v for k, v in fields.items() if k.endswith(" powered")}
    require(
        {"ac powered", "usb powered", "wireless powered"} <= sources.keys()
        and all(value == "false" for value in sources.values())
        and fields.get("status") in {"3", "4", "5"},
        "External power or unknown battery state. Unplug all sources",
    )
    scale, level = int(fields["scale"]), int(fields["level"])
    require(scale > 0 and 0 <= level <= scale, "Invalid battery level")
    counter = fields.get("charge counter", "")
    return {
        "percent": 100 * level / scale,
        "unplugged": True,
        "charge_uah": int(counter) if counter.isdecimal() and int(counter) > 0 else None,
    }


def unplugged(device):
    return battery(shell(device, "dumpsys", "battery"))


@contextmanager
def screen_awake(device, out):
    old = shell(device, "settings", "get", "system", "screen_off_timeout")
    require(old == "null" or old.isdecimal(), "Cannot read screen timeout")
    restore = (
        ["settings", "delete", "system", "screen_off_timeout"]
        if old == "null"
        else ["settings", "put", "system", "screen_off_timeout", old]
    )
    write_json(out / "screen.json", {"old_timeout": old, "restore": restore, "restored": False})
    try:
        shell(device, "settings", "put", "system", "screen_off_timeout", "2147483647")
        shell(device, "input", "keyevent", "KEYCODE_WAKEUP")
        yield
    finally:
        shell(device, *restore)
        require(
            shell(device, "settings", "get", "system", "screen_off_timeout") == old,
            "Screen timeout restoration failed. See screen.json",
        )
        write_json(out / "screen.json", {"old_timeout": old, "restore": restore, "restored": True})


def probe(device, runner, out):
    props = {
        key: shell(device, "getprop", key)
        for key in (
            "ro.product.manufacturer",
            "ro.product.model",
            "ro.product.cpu.abi",
            "ro.soc.manufacturer",
            "ro.soc.model",
            "ro.board.platform",
            "ro.build.version.sdk",
            "ro.build.version.release",
        )
    }
    require(
        props["ro.product.cpu.abi"] == "arm64-v8a" and int(props["ro.build.version.sdk"]) >= 33,
        "Requires an arm64 tablet running API 33 or newer",
    )
    features = shell(device, "pm", "list", "features")
    version = re.search(r"android\.hardware\.vulkan\.version=(\d+)", features)
    ram = re.search(r"MemTotal:\s*(\d+)\s*kB", shell(device, "cat", "/proc/meminfo"))
    require(version and ram, "No Android Vulkan version or MemTotal")
    api = int(version.group(1))
    disk = shell(device, "df", "-k", "/data/local/tmp")
    # Toybox df reports 1 KiB blocks with three numeric columns directly
    # before the percentage. Preserve the full device string for diagnosis.
    blocks = re.search(r"(\d+)\s+(\d+)\s+(\d+)\s+\d+%\s+\S+", disk)
    require(blocks, "No storage capacity or free space for /data/local/tmp")
    page = shell(device, "getconf", "PAGE_SIZE", optional=True) or shell(device, "getconf", "PAGESIZE")
    state = {
        "properties": props,
        "page_size": int(page),
        "ram_kib": int(ram.group(1)),
        "disk": disk,
        "battery": unplugged(device),
        "storage_kib": int(blocks.group(1)),
        "available_kib": int(blocks.group(3)),
        "vulkan_version": f"{api >> 22}.{(api >> 12) & 1023}.{api & 4095}",
    }
    write_json(out / "device.json", state)
    require(api >= (1 << 22) + (3 << 12), "Android does not advertise Vulkan 1.3")
    # Cooperative matrix support is only reported after the opt-in runtime
    # checks actually execute. Never infer it from a device name.
    result = runner._run(["--self-test", "--coopmat", "--fp16-activations"], out / "capabilities.json")
    require(
        result.get("split") == "val"
        and result.get("self_test")
        and result.get("passed")
        and result["capabilities"]["vulkan_available"],
        "Vulkan self-test failed",
    )
    gpu = result["capabilities"]["vulkan"]
    require(
        gpu["device_name"]
        and gpu["subgroup_size"] > 0
        and all(
            type(gpu.get(field)) is bool for field in ("has_storage16", "has_fp16", "has_rounding_rte", "has_coopmat")
        ),
        "Missing GPU capability fields",
    )
    state.update(gpu=gpu, thermal_headroom=result["thermal_headroom"], subgroup_16=gpu["subgroup_size"] == 16)
    write_json(out / "device.json", state)
    return state


def sample(device, executable):
    row = unplugged(device)
    thermal = json.loads(shell(device, executable, "--val-only", "--thermal-sample"))
    require(thermal.get("split") == "val", "Missing validation-only thermal sample")
    service = shell(device, "dumpsys", "thermalservice", optional=True)
    status = re.search(r"Thermal Status:\s*(\d+)", service, re.IGNORECASE)
    clocks = command([*device, "shell", CLOCKS], optional=True)
    values = {k: int(v) for k, v in re.findall(r"^(/sys/\S+) (\d+)$", clocks, re.MULTILINE)}
    row.update(
        utc=datetime.now(timezone.utc).isoformat(),
        headroom=thermal["thermal_headroom"],
        thermal_status=int(status.group(1)) if status else None,
        cpu_khz={k: v for k, v in values.items() if "/cpufreq/" in k},
        gpu_hz={k: v for k, v in values.items() if "/cpufreq/" not in k},
    )
    return row


def summarize(samples):
    first, last = samples[0], samples[-1]
    drain = None
    if len(samples) >= 2 and first["charge_uah"] is not None and last["charge_uah"] is not None:
        drain = (first["charge_uah"] - last["charge_uah"]) / 1000
    missing = [
        field
        for field in ("headroom", "thermal_status", "cpu_khz", "gpu_hz")
        if any(row[field] is None or row[field] == {} for row in samples)
    ]
    if drain is None or any(row["charge_uah"] is None for row in samples):
        missing.append("charge_uah")
    return {
        "samples": len(samples),
        "first": first,
        "last": last,
        "span_s": last["seconds"] - first["seconds"],
        "max_interval_s": max((b["seconds"] - a["seconds"] for a, b in itertools.pairwise(samples)), default=0),
        "drain_mah": drain,
        "percent_points": first["percent"] - last["percent"] if len(samples) > 1 else None,
        "peak_headroom": max((row["headroom"] for row in samples if row["headroom"] is not None), default=None),
        "peak_status": max(
            (row["thermal_status"] for row in samples if row["thermal_status"] is not None), default=None
        ),
        "unavailable": missing,
    }


@contextmanager
def monitor(device, executable, folder, interval=30):
    """Independent adb reads keep the pacing loop free of shell and sensor work."""
    start = time.monotonic()
    done = threading.Event()
    rows, errors = [], []
    path = folder / "telemetry.jsonl"

    def record():
        try:
            row = sample(device, executable)
            row["seconds"] = time.monotonic() - start
            rows.append(row)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            errors.append(str(exc))
            row = {"seconds": time.monotonic() - start, "error": str(exc)}
        with path.open("a", encoding="utf-8") as stream:
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)

    def worker():
        while not done.wait(interval):
            record()

    record()
    require(not errors, f"Initial battery/thermal sample failed. See {path}")
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()
        record()
        write_json(folder / "power.json", {**summarize(rows), "errors": errors})
