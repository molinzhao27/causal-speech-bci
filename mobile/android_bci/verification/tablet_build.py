"""Build and inspect the Android artifacts used by the validation runner."""

from __future__ import annotations

import os
import platform
import secrets
import shlex
import shutil
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from pack_io import sha256, write_json
from parity_metrics import require

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "android_app"
TRIPLE = "aarch64-linux-android"
LIB = "arm64-v8a/libbci_jni.so"


def run_logged(argv, log, *, env=None, cwd=ROOT, stdin=None):
    argv = list(map(str, argv))
    with log.open("a", encoding="utf-8") as stream:
        print("$", shlex.join(argv), file=stream, flush=True)
        proc = subprocess.run(argv, env=env, cwd=cwd, input=stdin, stdout=stream, stderr=subprocess.STDOUT, check=False)
    require(proc.returncode == 0, f"{Path(argv[0]).name} exited {proc.returncode}. See {log}")


def elf_alignment(blob):
    """Check every ELF64 PT_LOAD, including the copy inside the APK."""
    require(blob[:6] == b"\x7fELF\x02\x01" and len(blob) >= 64, "Expected little-endian ELF64")
    require(struct.unpack_from("<H", blob, 18)[0] == 183, "Expected AArch64 ELF")
    offset = struct.unpack_from("<Q", blob, 32)[0]
    stride, count = struct.unpack_from("<HH", blob, 54)
    require(stride >= 56 and offset + count * stride <= len(blob), "Invalid ELF program headers")
    loads = []
    for i in range(count):
        kind, _, pos, addr, _, size, _, alignment = struct.unpack_from("<II6Q", blob, offset + i * stride)
        if kind == 1:
            require(
                alignment >= 16384
                and not alignment & (alignment - 1)
                and (addr - pos) % alignment == 0
                and pos + size <= len(blob),
                f"Invalid 16 KiB ELF alignment for LOAD {i}",
            )
            loads.append(alignment)
    require(loads, "ELF has no loadable segments")
    return loads


def verify_apk(apk, library):
    with zipfile.ZipFile(apk) as archive, apk.open("rb") as stream:
        info = archive.getinfo("lib/" + LIB)
        require(info.compress_type == zipfile.ZIP_STORED, f"Compressed JNI library in {apk}")
        stream.seek(info.header_offset)
        header = stream.read(30)
        require(header[:4] == b"PK\x03\x04", "Invalid APK local header")
        start = info.header_offset + len(header) + sum(struct.unpack_from("<HH", header, 26))
        require(start % 16384 == 0, f"APK native library offset {start} is not 16 KiB aligned")
        blob = archive.read(info)
        require(blob == library, f"Packaged JNI library differs from the verified build in {apk}")
        return {"sha256": sha256(apk), "jni_offset": start, "load_alignments": elf_alignment(blob)}


def gradle(out, *tasks, serial=None):
    env = os.environ.copy()
    if serial:
        env["ANDROID_SERIAL"] = serial
    run_logged(
        [
            APP / "gradlew",
            "--no-daemon",
            f"-PbciPrebuiltJniDir={out / 'jniLibs'}",
            "-Pandroid.injected.androidTest.leaveApksInstalledAfterRun=true",
            *tasks,
        ],
        out / ("instrumentation.log" if serial else "build.log"),
        env=env,
        cwd=APP,
    )


def build(out):
    out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env["PATH"] = f"{Path.home() / '.cargo/bin'}:{env['PATH']}"
    sdk = env.get("ANDROID_HOME") or env.get("ANDROID_SDK_ROOT")
    require(sdk, "Set ANDROID_HOME to an Android SDK with API 35 and build-tools 35")
    ndk = Path(env.get("ANDROID_NDK_HOME", Path(sdk) / "ndk/27.2.12479018"))
    host = {"Darwin": "darwin-x86_64", "Linux": "linux-x86_64"}.get(platform.system())
    require(host, "Use a macOS or Linux host with the Android NDK")
    tools = ndk / "toolchains/llvm/prebuilt" / host / "bin"
    linker = tools / f"{TRIPLE}33-clang"
    require(linker.is_file(), f"Missing API 33 linker at {linker}")
    if not env.get("GLSLC") and not shutil.which("glslc"):
        env["GLSLC"] = str(ndk / "shader-tools" / host / "glslc")
    env["CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER"] = str(linker)
    env["CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS"] = "-C link-arg=-Wl,-z,max-page-size=16384"
    target = Path(env.get("CARGO_TARGET_DIR", out / "cargo")).resolve()
    args = [
        "--manifest-path",
        ROOT / "Cargo.toml",
        "--release",
        "--offline",
        "--locked",
        "--target",
        TRIPLE,
        "--target-dir",
        target,
    ]
    log = out / "build.log"
    run_logged(["cargo", "build", "-p", "bci-cli", *args], log, env=env)
    run_logged(
        ["cargo", "rustc", "-p", "bci-ffi", "--lib", *args, "--", "-C", "link-arg=-Wl,-soname,libbci_jni.so"],
        log,
        env=env,
    )
    release = target / TRIPLE / "release"
    replay = out / "bci_replay_rs"
    shutil.copy2(release / replay.name, replay)
    library = out / "jniLibs" / LIB
    library.parent.mkdir(parents=True)
    shutil.copy2(release / "libbci_ffi.so", library)
    symbols = subprocess.check_output([tools / "llvm-nm", "-D", "--defined-only", library])
    run_logged([sys.executable, ROOT / "android_bridge/check_exports.py"], log, stdin=symbols)
    dynamic = subprocess.check_output([tools / "llvm-readelf", "-dW", library])
    require(b"(SONAME)" in dynamic and b"[libbci_jni.so]" in dynamic, "Unexpected JNI SONAME")
    native = library.read_bytes()
    result = {
        file.name: {"sha256": sha256(file), "load_alignments": elf_alignment(file.read_bytes())}
        for file in (replay, library)
    }
    gradle(out, ":app:assembleDebug", ":app:assembleRelease", ":app:assembleDebugAndroidTest")
    apks = APP / "app/build/outputs/apk"
    for name in ("debug/app-debug.apk", "release/app-release-unsigned.apk"):
        apk = out / Path(name).name
        shutil.copy2(apks / name, apk)
        result[apk.name] = verify_apk(apk, native)
    write_json(out / "artifacts.json", result)
    return replay


def install_and_test(device, serial, out, archive):
    """Only the selected tablet may receive the debug app or tests."""
    apk = out / "app-debug.apk"
    log = out / "instrumentation.log"
    run_logged([*device, "install", "-r", "-t", apk], log)
    # App-private fixtures keep the native tests from silently self-skipping.
    # No production files enter the debug app's cache.
    name = "validation-" + secrets.token_hex(8)
    cache = "cache/" + name
    shell = [*device, "shell", "-T", "run-as", "org.bitexperiments.bci"]
    run_logged([*shell, "mkdir", "-p", "cache"], log)
    run_logged([*shell, "mkdir", cache], log)
    try:
        with archive.open("rb") as source, log.open("ab") as stream:
            subprocess.run(
                [*shell, "tar", "-C", cache, "-xf", "-"],
                stdin=source,
                check=True,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
        gradle(
            out,
            f"-Pandroid.testInstrumentationRunnerArguments.fixtures={name}",
            "-Pandroid.testInstrumentationRunnerArguments.checkVulkan=true",
            ":app:connectedDebugAndroidTest",
            serial=serial,
        )
    finally:
        run_logged([*shell, "rm", "-rf", cache], log)
    folder = APP / "app/build/outputs/androidTest-results/connected"
    counts = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
    classes = set()
    for path in folder.rglob("TEST-*.xml"):
        report = ET.parse(path).getroot()
        classes.update(row.get("classname", "").rsplit(".", 1)[-1] for row in report.iter("testcase"))
        for field in counts:
            counts[field] += int(report.get(field, 0))
    shutil.copytree(folder, out / "connected-results")
    write_json(out / "instrumentation.json", counts)
    require(
        counts["tests"] > 0
        and not any(counts[key] for key in ("skipped", "failures", "errors"))
        and {"ActivityTest", "StudioComposeTest", "NativeIntegrationTest"} <= classes,
        f"Expected passing activity, Compose and JNI suites without skips. See {log}",
    )
    return counts
