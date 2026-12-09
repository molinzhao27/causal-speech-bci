#!/bin/bash
set -euo pipefail

if [[ $# -lt 4 || $# -gt 7 || $1 != --val-only ]]; then
  echo "Usage: $0 --val-only EXPORT_DIR CORPUS_DIR LOCAL_REPORT.json [CPU_AND_NE|ALL] [0|1] [greedy,beam3,pass2]" >&2
  exit 2
fi
export_dir=$(cd "$2" && pwd -P)
corpus_dir=$(cd "$3" && pwd -P)
output=$4
compute=${5:-CPU_AND_NE}
paced=${6:-0}
modes=${7:-greedy,beam3,pass2}
device=00008160-001E2C8108C1400A
app=org.bitexperiments.CausalBCIBench
container=(--device "$device" --domain-type appDataContainer --domain-identifier "$app")

[[ $compute == CPU_AND_NE || $compute == ALL ]] || { echo "Invalid compute units" >&2; exit 2; }
[[ $paced == 0 || $paced == 1 ]] || { echo "Pacing must be 0 or 1" >&2; exit 2; }
case ",$modes," in *,,*) echo "Empty replay mode" >&2; exit 2;; esac
IFS=, read -ra selected <<< "$modes"
case ${V2D_SKIP_PLANS:-0} in
  0) plan_args=() ;;
  1) plan_args=(--skip-plans) ;;
  *) echo "V2D_SKIP_PLANS must be 0 or 1" >&2; exit 2 ;;
esac
seen=,
for mode in "${selected[@]}"; do
  case "$mode" in greedy|beam3|pass2) ;; *) echo "Unknown mode: $mode" >&2; exit 2;; esac
  [[ $seen != *",$mode,"* ]] || { echo "Duplicate mode: $mode" >&2; exit 2; }
  seen+="$mode,"
done

manifest="$export_dir/bundle_manifest.json"
corpus="$corpus_dir/iphone_benchmark_bundle.json"
for file in "$manifest" "$corpus"; do
  [[ $(plutil -extract split raw -o - "$file") == val ]] || { echo "Expected validation inputs: $file" >&2; exit 2; }
done
index=$(plutil -extract val_index_sha256 raw -o - "$manifest")
[[ -n $index && $index == "$(plutil -extract val_index_sha256 raw -o - "$corpus")" && -d "$corpus_dir/Spikes" ]] ||
  { echo "Missing validation spikes or mismatched index" >&2; exit 2; }
[[ ! -e $output ]] || { echo "Choose a new local report path: $output" >&2; exit 2; }
mkdir -p "$(dirname "$output")"
work=$(mktemp -d "$(dirname "$output")/.v2d-transfer.XXXXXX")
trap 'rm -rf "$work"' EXIT

# Reuse the app's transfer directory between runs. Mirror the explicitly selected files
# so compiled models or recordings from a previous export cannot override this run.
payload="$work/Payload"
mkdir "$payload"
for name in CausalV2dEncoder WhisperV2dDecoder; do
  if [[ -d "$export_dir/$name.mlmodelc" ]]; then
    cp -R "$export_dir/$name.mlmodelc" "$payload/"
  elif [[ -d "$export_dir/$name.mlpackage" ]]; then
    # Pre-compile on Mac CPU so the iPhone avoids in-process MIL compiler RAM spikes (jetsam headroom for 244M Small).
    xcrun coremlcompiler compile "$export_dir/$name.mlpackage" "$payload/" >/dev/null
  else
    echo "Missing $name in $export_dir" >&2
    exit 2
  fi
done
cp "$manifest" "$export_dir"/{sink_states.npz,day_affines.bin,tokenizer_meta.json} "$corpus" "$payload/"
cp -R "$corpus_dir/Spikes" "$payload/"
remote_dir=V2dHostReplay
remote_report="v2d-$(uuidgen).json"
xcrun devicectl device copy to "${container[@]}" --source "$payload" \
  --destination "Documents/$remote_dir" --remove-existing-content true
xcrun devicectl device process launch --device "$device" --terminate-existing --json-output "$work/launch.json" \
  "$app" -- --autorun-v2d "$remote_dir" --val-only --compute "$compute" --paced "$paced" --modes "$modes" --out "$remote_report" ${plan_args[@]+"${plan_args[@]}"}

pid=$(plutil -extract result.process.processIdentifier raw -o - "$work/launch.json")
echo "Waiting for Documents/$remote_report.done (PID $pid)"
deadline=$((SECONDS + ${V2D_TIMEOUT_SECONDS:-86400}))
while ! xcrun devicectl device copy from "${container[@]}" --source "Documents/$remote_report.done" \
    --destination "$work/done" --timeout 15 > "$work/copy.log" 2>&1; do
  if (( SECONDS >= deadline )); then
    cat "$work/copy.log" >&2
    echo "Timed out waiting for the device report" >&2
    exit 1
  fi
  if xcrun devicectl device info processes --device "$device" --filter "processIdentifier == $pid" \
       --timeout 15 --json-output "$work/process.json" >/dev/null 2>&1 &&
       ! plutil -extract result.runningProcesses.0.processIdentifier raw -o - "$work/process.json" >/dev/null 2>&1; then
    echo "App exited before completion. See device diagnostics for PID $pid." >&2
    exit 1
  fi
  sleep 3
done
[[ $(cat "$work/done") == completed ]] || { cat "$work/done" >&2; exit 1; }
xcrun devicectl device copy from "${container[@]}" --source "Documents/$remote_report" --destination "$work/report.json"
[[ $(plutil -extract completed raw -o - "$work/report.json") == true ]] || { echo "Incomplete report" >&2; exit 1; }
mv "$work/report.json" "$output"
echo "$output"
