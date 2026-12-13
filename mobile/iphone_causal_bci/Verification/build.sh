#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p Verification/build
Verification/prepare_metal_app.sh
xcrun --sdk macosx metal -std=metal3.0 -mmacosx-version-min=15.0 -fno-fast-math -c Kernels/Sirloin.metal -o Verification/build/Sirloin.air
xcrun --sdk macosx metallib Verification/build/Sirloin.air -o Verification/build/Sirloin.metallib
xcrun --sdk macosx swiftc -O -D SIRLOIN_METAL Kernels/*.swift -parse-as-library -target "$(uname -m)-apple-macosx15.0" \
  Verification/build/MetalApp/{BenchmarkMetrics,RunConditions,CausalStreamingEngine,V2dBundle,V2dRuntime,V2dSearch,V2dBenchmark}.swift \
  Verification/{Replay,V2dReplay,V2dSelfTest,MetalProbe,KernelChecks}.swift -o Verification/build/Replay
