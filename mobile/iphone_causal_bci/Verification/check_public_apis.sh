#!/bin/bash
# Targeted regression check for private accelerators and runtime symbol
# lookup. Apple's own Swift runtime may import dlsym, so check for direct
# dynamic lookups in our sources rather than rejecting the runtime itself.
set -euo pipefail
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 MACH_O [MACH_O ...]" >&2
  exit 2
fi
kit="$(cd "$(dirname "$0")/.." && pwd)"
forbidden='PrivateFrameworks/|AppleNeuralEngine|ANEClient|_ANE[A-Z_]|_MGCopy|_IOReport|_IOSurfaceAccelerator|_syscall|_AMX[A-Z_]'
lookup='IOKit|(^|[^[:alnum:]_])(dlopen|dlsym|syscall|NSClassFromString|MGCopyAnswer)[[:space:]]*\(|@_silgen_name'
sources=("$kit"/App/*.swift "$kit"/Kernels/*.{swift,metal} "$kit"/Verification/*.swift)
for header in "$kit"/Kernels/*.metalh; do
  if [[ -f "$header" ]]; then sources+=("$header"); fi
done
if [[ -d "$kit/Verification/build/MetalApp" ]]; then
  sources+=("$kit"/Verification/build/MetalApp/*.swift)
fi
if LC_ALL=C grep -nE "$forbidden|$lookup" "${sources[@]}"; then
  echo "Unexpected accelerator or symbol lookup in source" >&2
  exit 1
else
  [[ $? == 1 ]] || exit 2
fi
for binary in "$@"; do
  links=$(xcrun otool -L "$binary")
  symbols=$(xcrun nm -u "$binary")
  if LC_ALL=C grep -E "$forbidden" <<< "$links"$'\n'"$symbols"; then
    echo "Unexpected symbols or private frameworks in $binary" >&2
    exit 1
  else
    [[ $? == 1 ]] || exit 2
  fi
  echo "Public API scan passed for $binary"
done
