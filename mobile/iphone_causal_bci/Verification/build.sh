#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p Verification/build
xcrun --sdk macosx swiftc -O -parse-as-library -target "$(uname -m)-apple-macosx15.0" \
  App/{BenchmarkMetrics,RunConditions,CausalStreamingEngine,V2dBundle,V2dRuntime,V2dSearch,V2dBenchmark}.swift \
  Verification/{Replay,V2dReplay,V2dSelfTest}.swift -o Verification/build/Replay
