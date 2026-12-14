#!/bin/bash
# Exercise the real embedded Metal app in a disposable simulator.
set -euo pipefail
if [[ $# -ne 1 || $1 != --val-only ]]; then
  echo "Usage: $0 --val-only" >&2
  exit 2
fi
cd "$(dirname "$0")/.."
build="$PWD/Verification/build/studio-ui"
mkdir -p "$build"
Verification/prepare_metal_app.sh
for entry in project.yml Kernels Resources .inputs; do
  ln -sfn "$PWD/$entry" "$build/$entry"
done
ln -sfn "$PWD/Verification/build/MetalApp" "$build/App"
ln -sfn "$PWD/Verification/StudioUITests.swift" "$build/StudioUITests.swift"

# Keep XCTest out of the app's signed target and test only the Release build.
cat > "$build/StudioUI.yml" <<'YAML'
include:
  - path: Kernels/project.yml
    relativePaths: false
targets:
  StudioUITests:
    type: bundle.ui-testing
    platform: iOS
    sources: [StudioUITests.swift]
    dependencies:
      - target: CausalBCIBench
    settings:
      base:
        PRODUCT_BUNDLE_IDENTIFIER: org.bitexperiments.StudioUITests
        GENERATE_INFOPLIST_FILE: YES
        TEST_TARGET_NAME: CausalBCIBench
        SWIFT_VERSION: "5.0"
schemes:
  StudioSmoke:
    build:
      targets:
        CausalBCIBench: all
        StudioUITests: [test]
    test:
      config: Release
      targets: [StudioUITests]
YAML
lm=""
if [[ -f Kernels/Qwen35MetalEngine.swift ]]; then lm=QWEN35_METAL; fi
TURN_LM_FEATURE="$lm" xcodegen generate --spec "$build/StudioUI.yml" --project-root "$build" --project "$build"
sim=$(xcrun simctl create "Speech BCI Verification $(uuidgen)" \
  "${STUDIO_SIM_TYPE:-com.apple.CoreSimulator.SimDeviceType.iPhone-17-Pro-Max}" \
  "${STUDIO_SIM_RUNTIME:-com.apple.CoreSimulator.SimRuntime.iOS-26-4}")
[[ -n $sim ]]
remove_studio_simulator() {
  xcrun simctl shutdown "$sim" >/dev/null 2>&1 || true
  xcrun simctl delete "$sim"
}
trap remove_studio_simulator EXIT
xcrun simctl bootstatus "$sim" -b
xcodebuild -quiet -project "$build/CausalBCIBench.xcodeproj" -scheme StudioSmoke \
  -configuration Release -destination "platform=iOS Simulator,id=$sim" \
  -derivedDataPath "$build/DerivedData" -parallel-testing-enabled NO \
  -resultBundlePath "$build/Studio-$(uuidgen).xcresult" test
