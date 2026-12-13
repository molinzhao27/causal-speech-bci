#!/bin/bash
# Synthetic weights and prepared inputs only. Run fixtures and probe first.
# Submit "probe" through gq submit --on mac --gpu --project bit.
set -euo pipefail
if [[ $# != 3 || $1 != --val-only || ! $2 =~ ^(fixtures|probe|parity|jacobian)$ ]]; then
  echo "Usage: $0 --val-only fixtures|probe|parity|jacobian OUTPUT" >&2
  exit 2
fi
frontend=${FRONTEND:-frame_ln_stationary}
[[ $frontend == frame_ln || $frontend == frame_ln_stationary ]] || exit 2
read -r -a modes <<< "${KV_CACHE_MODES:-fp16 q8_0}"
[[ ${#modes[@]} -gt 0 ]] || exit 2
for cache in "${modes[@]}"; do
  [[ $cache == fp16 || $cache == q8_0 || $cache == q11_0 || $cache == q8_cross_blocks ]] || exit 2
done
stage=$2
out=$3
here=$(cd "$(dirname "$0")" && pwd)
python=${PYTHON:-python3}
cli=${REPLAY:-"$here/build/Replay"}
if [[ $stage == fixtures ]]; then
  mkdir "$out"
else
  [[ -d "$out" ]]
  if [[ $stage == probe ]]; then
    [[ -x "$cli" ]]
    "$here/check_public_apis.sh" "$cli"
  fi
fi

# Nine complete chunks cross a cache page, followed by a partial arrival.
failed=0
for arch in base small medium; do
  for channels in 256 512; do
    for entry in single_gelu double_gelu; do
      fixture="$out/$arch-$channels-$entry"
      if [[ $stage == fixtures ]]; then
        "$python" "$here/make_metal_fixture.py" --val-only --arch "$arch" --channels "$channels" \
          --neural-entry-mode "$entry" --frontend "$frontend" --seed 42 --bins 159 \
          --quant w8 --out "$fixture"
        continue
      fi
      corpus="$fixture/iphone_benchmark_bundle.json"
      if [[ $stage == jacobian ]]; then
        # This check differentiates the original encoder once per geometry.
        # Its result is independent of how the GPU stores the three caches.
        echo "$stage $arch $channels $entry $frontend"
        "$python" "$here/metal_parity.py" --val-only --fixture-arch "$arch" --fixture-frontend "$frontend" \
          --corpus "$corpus" --probe "$fixture/probe-${modes[0]}" --jacobian \
          --summary "$fixture/jacobian.json" || failed=1
        continue
      fi
      for cache in "${modes[@]}"; do
        probe="$fixture/probe-$cache"
        echo "$stage $arch $channels $entry $cache"
        if [[ $stage == probe ]]; then
          [[ ! -e "$probe" ]]
          "$cli" --val-only --skip-plans --v2d "$fixture/w8" --corpus "$corpus" --gpu-search \
            --max-tokens 4 --kv-cache "$cache" --probe-bins 0 --probe-trials 1 --out "$probe"
        else
          # Preserve the outcome of every geometry even if a numerical tolerance fails.
          "$python" "$here/metal_parity.py" --val-only --fixture-arch "$arch" --fixture-frontend "$frontend" --corpus "$corpus" \
            --probe "$probe" --check-beam8 --summary "$fixture/parity-$cache.json" || failed=1
        fi
      done
    done
  done
done
exit "$failed"
