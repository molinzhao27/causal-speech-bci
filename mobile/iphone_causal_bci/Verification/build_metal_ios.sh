#!/bin/bash
# Keep the generated Metal project and derived data out of the shared UI project.
set -euo pipefail
cd "$(dirname "$0")/.."
app=$PWD
build="$app/Verification/build/ios"
spec="$app/Kernels/project.yml"
signing=(CODE_SIGNING_ALLOWED=NO)
if [[ ${1:-} == --signed ]]; then
  shift
  build="$app/Verification/build/ios-device"
  signing=(-allowProvisioningUpdates)
fi
if [[ ${1:-} == --replay-only ]]; then
  shift
  build="$app/Verification/build/ios-replay"
  spec="$app/Kernels/ReplayOnly.yml"
else
  resources=${SIRLOIN_RESOURCES:-"$app/Resources"}
  for entry in CausalEncoder.mlpackage OfflineEncoder.mlpackage WhisperDecoderStep.mlpackage Spikes; do
    [[ -d "$resources/$entry" ]] || {
      echo "Missing $entry in $resources. Use --replay-only for the headless validation target." >&2
      exit 2
    }
  done
fi
mkdir -p "$build"
Verification/prepare_metal_app.sh
ln -sfn "$app/project.yml" "$build/project.yml"
ln -sfn "$app/Verification/build/MetalApp" "$build/App"
ln -sfn "$app/Kernels" "$build/Kernels"
if [[ $spec == "$app/Kernels/project.yml" ]]; then
  ln -sfn "$(cd "$resources" && pwd -P)" "$build/Resources"
  if [[ -d "$app/.inputs" ]]; then
    ln -sfn "$app/.inputs" "$build/.inputs"
  fi
fi
xcodegen generate --spec "$spec" --project-root "$build" --project "$build"
xcodebuild -project "$build/CausalBCIBench.xcodeproj" -scheme CausalBCIBench \
  -configuration Release -destination 'generic/platform=iOS' -derivedDataPath "$build/DerivedData" \
  "${signing[@]}" "$@" build
release="$build/DerivedData/Build/Products/Release-iphoneos/CausalBCIBench.app"
test -s "$release/default.metallib"
xcrun lipo -verify_arch arm64 "$release/CausalBCIBench"
if [[ $spec == "$app/Kernels/ReplayOnly.yml" ]]; then
  [[ ! -e $release/Spikes && ! -e $release/iphone_benchmark_bundle.json ]]
  [[ -z $(find "$release" -name '*.mlmodelc' -print -quit) ]]
else
  python3 Verification/verify_embedded_pack.py --val-only "$release" \
    "$app/.inputs/CausalV2d" "$resources/Conversation"
fi
Verification/check_public_apis.sh "$release/CausalBCIBench"
if [[ ${signing[0]} == -allowProvisioningUpdates ]]; then
  codesign --verify --strict --deep --verbose=2 "$release"
fi
