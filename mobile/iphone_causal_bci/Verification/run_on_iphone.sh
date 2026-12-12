#!/bin/bash
set -euo pipefail

if [[ $# -lt 4 || $# -gt 8 || $1 != --val-only ]]; then
  echo "Usage: $0 --val-only EXPORT_DIR CORPUS_DIR LOCAL_REPORT.json [CPU_AND_NE|ALL] [0|1] [greedy,beam3,beam8,pass2] [steps_per_submission_1_to_8]" >&2
  exit 2
fi
export_dir=$(cd "$2" && pwd -P)
corpus_dir=$(cd "$3" && pwd -P)
output=$4
compute=${5:-CPU_AND_NE}
paced=${6:-0}
manifest="$export_dir/bundle_manifest.json"
variant=$(plutil -extract arch_variant raw -o - "$manifest")
schema=$(plutil -extract schema_version raw -o - "$manifest")
case "$schema:$variant" in
  3:metal) default_modes=greedy,beam3; packages=() ;;
  3:ane_bc1s) default_modes=greedy,beam3,pass2; packages=(CausalV2dEncoder) ;;
  [12]:*) default_modes=greedy,beam3,pass2; packages=(CausalV2dEncoder WhisperV2dDecoder) ;;
  *) echo "Unsupported bundle schema or backend" >&2; exit 2 ;;
esac
modes=${7:-$default_modes}
steps=${8:-1}
step_args=()
if [[ $steps != 1 ]]; then
  [[ $schema == 3 && $steps =~ ^[2-8]$ ]] || { echo "Multi-step search requires a Metal decoder and 2-8 steps" >&2; exit 2; }
  step_args=(--steps-per-submission "$steps")
fi
device=${V2D_DEVICE:-00008160-001E2C8108C1400A}
case ${V2D_REPLAY_ONLY:-0} in
  0) app=org.bitexperiments.CausalBCIBench ;;
  1) app=org.bitexperiments.SirloinValidation ;;
  *) echo "V2D_REPLAY_ONLY must be 0 or 1" >&2; exit 2 ;;
esac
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
  if [[ $mode == pass2 && $variant == metal || $mode == beam8 && $schema != 3 ]]; then
    echo "Mode $mode is unavailable for this bundle" >&2
    exit 2
  fi
  case "$mode" in greedy|beam3|pass2|beam8) ;; *) echo "Unknown mode: $mode" >&2; exit 2;; esac
  [[ $seen != *",$mode,"* ]] || { echo "Duplicate mode: $mode" >&2; exit 2; }
  seen+="$mode,"
done

[[ ! -e $output ]] || { echo "Choose a new local report path: $output" >&2; exit 2; }
mkdir -p "$(dirname "$output")"
work=$(mktemp -d "$(dirname "$output")/.v2d-transfer.XXXXXX")
trap 'rm -rf "$work"' EXIT

# Reuse the app's transfer directory between runs. Mirror the explicitly selected files
# so compiled models or recordings from a previous export cannot override this run.
payload="$work/Payload"
"${PYTHON:-python3}" "$(dirname "$0")/stage_validation.py" --val-only "$export_dir" "$corpus_dir" "$payload"
for name in ${packages[@]+"${packages[@]}"}; do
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
remote_dir=V2dHostReplay
remote_report="v2d-$(uuidgen).json"
xcrun devicectl device copy to "${container[@]}" --source "$payload" \
  --destination "Documents/$remote_dir" --remove-existing-content true
xcrun devicectl device process launch --device "$device" --terminate-existing --json-output "$work/launch.json" \
  "$app" -- --autorun-v2d "$remote_dir" --val-only --compute "$compute" --paced "$paced" --modes "$modes" --out "$remote_report" ${plan_args[@]+"${plan_args[@]}"} ${step_args[@]+"${step_args[@]}"}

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
