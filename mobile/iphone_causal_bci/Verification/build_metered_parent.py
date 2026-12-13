"""Rebuild the frozen V1 Mac target with V2's workload counters.

The checkout and V1 kernels are immutable. Stage only the pinned sources
needed by the original compiler invocation, then attach the same observers to
its Swift submission, dispatch and arrival boundaries. Use --val-only on all
Replay calls and submit them to the Mac GPU queue.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

PARENT = "e51f535711c37f36673df9df2b2832d12c040c71"
MOBILE = Path(__file__).resolve().parents[1]
FILES = {
    "App": "BenchmarkMetrics RunConditions CausalStreamingEngine V2dBundle V2dRuntime V2dSearch V2dBenchmark",
    "Verification": "Replay V2dReplay V2dSelfTest MetalProbe KernelChecks",
    "Kernels": "MetalContext MetalSession MetalFrontend",
}


def replace(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise ValueError(f"unexpected parent source near {old!r}")
    return source.replace(old, new)


def cache_mode_source() -> str:
    # The work calculator references the live cache format, even when the
    # baseline only uses FP16. Share the definition without V2 app extensions.
    source = (MOBILE / "Kernels" / "MetalOptions.swift").read_text()
    start = source.index("enum MetalKVMode:")
    return source[start : source.index("\n}\n", start) + 3]


def dispatch_source() -> str:
    # V1 only calls the direct encoder. Keep the same counting wrapper,
    # excluding its V2-only reference to the paged cross-attention cache.
    source = (MOBILE / "Kernels" / "MetalDispatch.swift").read_text()
    start = source.index("  // The decoder reads one page table.")
    end = source.index("  init(_ gpu: MetalContext", start)
    return replace(source[:start] + source[end:], "    pagedSource?.use(e)\n", "")


def instrument(root: Path, *, match_pacing: bool = False) -> None:
    kernels = root / "Kernels"
    cli = root / "Verification" / "V2dReplay.swift"
    source = replace(
        cli.read_text(),
        "    while let key = iter.next() {",
        "    var trace = false\n"
        "    while let key = iter.next() {\n"
        '      if key == "--trace-work" {\n'
        "        guard !trace else { throw BenchError(usage) }\n"
        "        trace = true\n"
        "        continue\n"
        "      }",
    )
    cli.write_text(
        replace(
            source,
            "    guard !modes.isEmpty,",
            "    guard !trace || (pack.pureMetal && modes.count == 1 && !modes.contains(.pass2)"
            ' && options["--probe-bins"] == nil),\n      !modes.isEmpty,',
        )
    )
    shutil.copyfile(MOBILE / "Kernels" / "MetalWork.swift", kernels / "MetalWork.swift")
    (kernels / "MetalDispatch.swift").write_text(dispatch_source())
    (kernels / "MetalKVMode.swift").write_text(cache_mode_source())
    context = kernels / "MetalContext.swift"
    source = context.read_text()
    source = (
        source[: source.index("extension MTLComputeCommandEncoder")]
        + source[source.index("extension MTLBuffer") :]
    )
    source = replace(
        source,
        "  let control: MTLBuffer",
        "  let control: MTLBuffer\n  let accounting: MetalAccounting",
    )
    source = replace(
        source,
        "    self.control = control",
        "    self.control = control\n    accounting = MetalAccounting(m, .fp16)",
    )
    for name in ("buffer", "b"):
        source = replace(
            source,
            f"\n    return {name}\n",
            "\n    if accounting.enabled { accounting.sampleMemory(device.currentAllocatedSize) }\n"
            f"    return {name}\n",
        )
    source = replace(
        source,
        "      e.bind(control, 7)\n      encode(e)",
        "      e.setBuffer(control, offset: 0, index: 7)\n"
        "      let encoded = MetalDispatch(e)\n      encode(encoded)",
    )
    source = replace(
        source,
        "      return (cmd.gpuEndTime - cmd.gpuStartTime) * 1000",
        "      let gpuMs = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000\n"
        "      accounting.submit(encoded, gpuMs: gpuMs, control: control)\n      return gpuMs",
    )
    context.write_text(source)

    session = kernels / "MetalSession.swift"
    source = session.read_text()
    source = replace(
        source,
        "    reservedEnd = offset + 16",
        "    gpu.accounting.append(visible: min(offset + count, m.maxSourcePositions))\n"
        "    reservedEnd = offset + 16",
    )
    source = replace(
        source,
        "    let count = tail.count + 1",
        "    let count = tail.count + 1\n    gpu.accounting.tail(ids.count, projected: count)",
    )
    source = replace(
        source,
        "        for i in t..<end {",
        "        for i in t..<end {\n          let issued = e.dispatches",
    )
    source = replace(
        source,
        "          project(e, rows: rows, args: args)\n          expand(e, args: args)",
        "          project(e, rows: rows, args: args)\n          expand(e, args: args)\n"
        "          if i > 0 { gpu.accounting.recordStep(e.dispatches - issued) }",
    )
    source = replace(
        source,
        "    return try readResult(committed: committed, budget: budget)",
        "    gpu.accounting.search(prefix: prefix.count, beam: beam, steps: Int(state[2]) - 1)\n"
        "    return try readResult(committed: committed, budget: budget)",
    )
    session.write_text(source)
    for name in FILES["Kernels"].split():
        path = kernels / f"{name}.swift"
        path.write_text(path.read_text().replace("MTLComputeCommandEncoder", "MetalDispatch"))

    bench = root / "App" / "V2dBenchmark.swift"
    source = bench.read_text()
    if match_pacing:
        source = replace(
            source,
            "try await clock.sleep(until: deadline, tolerance: .zero)",
            "try await MetalArrival.wait(until: deadline)",
        )
    source = replace(
        source,
        "  let gpuMs: [String: Percentiles]",
        "  let gpuMs: [String: Percentiles]\n  let work: MetalWork?",
    )
    source = replace(
        source,
        "    runtime.kernels?.stepsPerSubmission = stepsPerSubmission",
        "    runtime.kernels?.stepsPerSubmission = stepsPerSubmission\n"
        "    let accounting = (runtime.kernels as? MetalSession)?.gpu.accounting\n"
        "    accounting?.enabled = true\n"
        "    accounting?.sampleMemory(runtime.kernels?.allocatedBytes ?? 0)",
    )
    source = replace(
        source,
        "gpuMs: stats?.gpuMs.mapValues { Percentiles($0) } ?? [:])",
        "gpuMs: stats?.gpuMs.mapValues { Percentiles($0) } ?? [:],\n"
        "          work: complete ? accounting?.summary : nil)",
    )
    source = replace(
        source,
        "            let t = clockMs()\n            let end = min",
        "            accounting?.startArrival()\n            let t = clockMs()\n            let end = min",
    )
    source = replace(
        source,
        "            timing.record(computeMs: elapsed)",
        "            accounting?.endArrival(fullChunk: !final && ingested == 16, closed: false, wallMs: elapsed)\n"
        "            accounting?.sampleMemory(runtime.kernels?.allocatedBytes ?? 0)\n"
        "            timing.record(computeMs: elapsed)",
    )
    source = replace(
        source,
        "        if mode == .pass2 {\n          let t = clockMs()",
        "        if mode == .pass2 {\n          accounting?.startArrival()\n          let t = clockMs()",
    )
    source = replace(
        source,
        "          revisions.append(clockMs() - t)",
        "          revisions.append(clockMs() - t)\n          accounting?.endRevision()\n"
        "          accounting?.sampleMemory(runtime.kernels?.allocatedBytes ?? 0)",
    )
    bench.write_text(source)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-only", action="store_true", required=True)
    parser.add_argument(
        "--match-pacing",
        action="store_true",
        help="Use the same single-shot 320 ms arrival timer as V2 for paired paced runs",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="new directory for Replay and Sirloin.metallib",
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new directory")
    with tempfile.TemporaryDirectory(prefix="sirloin-parent-") as temp:
        root = Path(temp)
        files = [f"{dir_}/{name}.swift" for dir_, names in FILES.items() for name in names.split()]
        for name in [*files, "Kernels/Sirloin.metal", "Verification/build.sh"]:
            path = root / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(
                subprocess.check_output(
                    ["git", "show", f"{PARENT}:mobile/iphone_causal_bci/{name}"],
                    cwd=MOBILE,
                )
            )
        instrument(root, match_pacing=args.match_pacing)
        subprocess.run(["/bin/bash", "Verification/build.sh"], cwd=root, check=True)
        args.out.mkdir(parents=True)
        for name in ("Replay", "Sirloin.metallib"):
            shutil.copy2(root / "Verification" / "build" / name, args.out / name)


if __name__ == "__main__":
    main()
