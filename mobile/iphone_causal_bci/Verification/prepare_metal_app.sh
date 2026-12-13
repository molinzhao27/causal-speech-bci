#!/bin/bash
# Only the Metal targets need these entry points. Apply the narrow integration
# diff to disposable build inputs, never the shared app or its Xcode project.
set -euo pipefail
cd "$(dirname "$0")/.."
out=Verification/build/MetalApp
mkdir -p Verification/build
temp=$(mktemp -d Verification/build/.MetalApp.XXXXXX)
trap 'rm -rf "$temp"' EXIT
cp App/*.swift "$temp"/
patch -s -f -F0 -p1 -d "$temp" < Kernels/MetalApp.patch
# Do not follow a stale or unexpected symlink into the original source tree.
[[ ! -L "$out" ]] || { echo "Unexpected generated source symlink" >&2; exit 1; }
mkdir -p "$out"
for src in "$temp"/*.swift; do
  dest="$out/${src##*/}"
  [[ ! -L "$dest" ]] || exit 1
  cmp -s "$src" "$dest" || mv -f "$src" "$dest"
done
for src in "$out"/*.swift; do
  [[ -f "App/${src##*/}" ]] || rm -f "$src"
done
