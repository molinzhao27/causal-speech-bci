#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p Verification/build
Verification/prepare_metal_app.sh
xcrun --sdk macosx metal -std=metal3.0 -mmacosx-version-min=15.0 -fno-fast-math -c Kernels/Sirloin.metal -o Verification/build/Sirloin.air
xcrun --sdk macosx metallib Verification/build/Sirloin.air -o Verification/build/Sirloin.metallib
swift=(xcrun --sdk macosx swiftc -O -D SIRLOIN_METAL -parse-as-library -target "$(uname -m)-apple-macosx15.0")
if [[ -f Kernels/Qwen35MetalEngine.swift ]]; then
  swift+=(-D QWEN35_METAL)
  xcrun --sdk macosx metal -std=metal3.0 -mmacosx-version-min=15.0 -fno-fast-math -c Kernels/Qwen35.metal -o Verification/build/Qwen35.air
  xcrun --sdk macosx metallib Verification/build/Qwen35.air -o Verification/build/Qwen35.metallib
fi
runtime=(Kernels/*.swift Verification/build/MetalApp/{BenchmarkMetrics,RunConditions,CausalStreamingEngine,V2dBundle,V2dRuntime,V2dSearch,V2dBenchmark}.swift)
studio=(Verification/ConversationSeed.swift Verification/build/MetalApp/{DemoClipLibrary,ConversationTimelineModel,StudioModel,ConversationDecoder,ConversationTranscript,TurnRescorer}.swift)
"${swift[@]}" "${runtime[@]}" Verification/{Replay,V2dReplay,V2dSelfTest,MetalProbe,KernelChecks}.swift -o Verification/build/Replay
"${swift[@]}" "${runtime[@]}" "${studio[@]}" Verification/ConversationComposerTests.swift -o Verification/build/ConversationComposerTests
"${swift[@]}" "${runtime[@]}" "${studio[@]}" Verification/build/MetalApp/{NeuralRasterView,DemoPlayback}.swift \
  Verification/{ConversationStress,ConversationMetalTests}.swift -o Verification/build/ConversationMetalTests
"${swift[@]}" "${runtime[@]}" "${studio[@]}" Verification/build/MetalApp/{NeuralRasterView,DemoPlayback}.swift \
  Verification/{MockLookupRescorer,TurnRescoreTests,TurnRescoreMetalTests}.swift -o Verification/build/TurnRescoreTests
