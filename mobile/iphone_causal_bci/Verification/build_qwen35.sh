#!/bin/bash
# Use the same Metal 3, patched app runtime and background error handler as iOS.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# == 1 && $1 == --val-only ]] || { echo "Usage: $0 --val-only" >&2; exit 2; }
Verification/prepare_metal_app.sh
out=Verification/build
xcrun --sdk macosx metal -std=metal3.0 -mmacosx-version-min=15.0 -fno-fast-math -DQWEN35_VERIFY=1 \
  -c Kernels/Qwen35.metal -o "$out/Qwen35.air"
xcrun --sdk macosx metallib "$out/Qwen35.air" -o "$out/Qwen35.metallib"
xcrun --sdk macosx swiftc -O -D SIRLOIN_METAL -D QWEN35_VERIFY -parse-as-library \
  -target "$(uname -m)-apple-macosx15.0" Kernels/*.swift \
  "$out"/MetalApp/{BenchmarkMetrics,RunConditions,CausalStreamingEngine,V2dBundle,V2dRuntime,V2dSearch,V2dBenchmark}.swift \
  Verification/Qwen35RescoreTests.swift -o "$out/Qwen35RescoreTests"
Verification/check_public_apis.sh "$out/Qwen35RescoreTests"
