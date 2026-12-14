#!/bin/bash
# Default and --simulator use synthetic inputs. --studio uses the trained
# soup3 export and the local T15 conversation validation pack.
set -euo pipefail
if [[ ${1:-} != --val-only || $# -gt 2 || ( $# -eq 2 && $2 != --simulator && $2 != --studio ) ]]; then
  echo "Usage: $0 --val-only [--simulator | --studio]" >&2
  exit 2
fi
cd "$(dirname "$0")/.."
python=${PYTHON:-python3}
cli=Verification/build/Replay
scratch=$(mktemp -d)
simulator=
cleanup_sirloin_fixture() {
  if [[ -n $simulator ]]; then
    xcrun simctl shutdown "$simulator" >/dev/null 2>&1 || true
    xcrun simctl delete "$simulator"
  fi
  rm -rf "$scratch"
}
trap cleanup_sirloin_fixture EXIT

Verification/build.sh
Verification/check_public_apis.sh "$cli" Verification/build/{ConversationComposerTests,ConversationMetalTests,TurnRescoreTests}
Verification/build/TurnRescoreTests --val-only
if [[ ${2:-} == --studio ]]; then
  Verification/build/ConversationComposerTests --val-only Resources .inputs/CausalV2d
  # An unrelated process option must never install a second gate in Studio.
  Verification/build/ConversationMetalTests --val-only --ctc-gated
  exit 0
fi
Verification/build/ConversationComposerTests --val-only
for arch in odd asymmetric wrapped; do
  fixture="$scratch/$arch"
  "$python" Verification/make_metal_fixture.py --val-only --arch "$arch" --bins 111 \
    --out "$fixture" --quant fp16 w8 w6 w4
  "$cli" --val-only --self-test "$fixture"/{fp16,w8,w6,w4}
  corpus="$fixture/iphone_benchmark_bundle.json"
  for quant in fp16 w8 w6 w4; do
    probe="$fixture/probe-$quant"
    "$cli" --val-only --v2d "$fixture/$quant" --corpus "$corpus" --probe-bins 0 \
      --max-tokens 8 --out "$probe"
    "$python" Verification/metal_parity.py --val-only --fixture-arch "$arch" \
      --corpus "$corpus" --probe "$probe" --check-beam8
  done
done

# Shorter utterances also exercise native revision. Drive the same Swift
# paths on both devices, with an explicit mixed-precision override and Q8
# cache. The simulator uses the direct path (no indirect command buffers).
echo '{"vocab": 8, "dec.0.fc1": 6, "enc.0.qkv": 4, "cross_kv": 16}' > "$scratch/profile.json"
for arch in odd wide_mid wrapped; do
  fixture="$scratch/dual-$arch"
  if [[ $arch == odd ]]; then
    front=frame_ln
    bins=43
    calibration=(--fp32-preprocess)
  else
    front=frame_ln_stationary
    bins=67
    calibration=()
  fi
  "$python" Verification/make_metal_fixture.py --val-only --arch "$arch" --bins "$bins" \
    --out "$fixture" --quant mixed_w4_w6 --quant-profile "$scratch/profile.json" \
    --frontend "$front" --neural-entry-mode single_gelu --kv-cache q8_0 ${calibration[@]+"${calibration[@]}"}
  pack="$fixture/mixed_w4_w6"
  corpus="$fixture/iphone_benchmark_bundle.json"
  "$cli" --val-only --self-test "$pack"
  for kv in fp16 q8_0; do
    probe="$fixture/probe-$kv"
    "$cli" --val-only --v2d "$pack" --corpus "$corpus" --probe-bins 0 \
      --kv-cache "$kv" --gpu-search --max-tokens 8 --out "$probe"
    "$python" Verification/metal_parity.py --val-only --fixture-arch "$arch" --fixture-frontend "$front" \
      --corpus "$corpus" --probe "$probe" --check-beam8
  done
  "$python" Verification/metal_parity.py --val-only --fixture-arch "$arch" --fixture-frontend "$front" \
    --corpus "$corpus" --probe "$probe" --jacobian
  "$python" - "$probe/probe.json" "$arch" "$pack/bundle_manifest.json" <<'PY'
import json
import sys
from pathlib import Path

probe = json.loads(Path(sys.argv[1]).read_text())
width = json.loads(Path(sys.argv[3]).read_text())["vocab_size"]
if (probe["future_boundaries"] <= 0 or probe["future_kv_bytes_compared"] <= 0 or
        probe["future_logits_compared"] != width * probe["future_boundaries"]):
    raise SystemExit("Missing KV bytes or truncated prompt logits in the future-input check")
if probe["q8_codes_checked"] <= 0 or probe["revision_cache_checks"] != 2 or probe["max_future_delta"] != 0:
    raise SystemExit("Incomplete Q8, revision or causality checks")
if probe["live_revision_guards"] != 2 or probe["final_revision_checks"] != 1 or probe["initial_self_capacity"] != 0:
    raise SystemExit("Expected lazy decoder allocation and no revision of unarrived bins")
if sys.argv[2] == "wrapped" and probe["indirect_comparisons"] != 8:
    raise SystemExit("Expected direct and indirect beam comparisons at every width")
PY
done

# Reconstruct every arrival from the pack independently. The dual wrapped
# fixture uses different encoder/decoder depths, mixed precision and Q8 KV.
for gate in shadow gated; do
  "$cli" --val-only --v2d "$pack" --corpus "$corpus" --skip-plans --modes beam3 \
    --kv-cache q8_0 --gpu-search --max-tokens 8 --trace-work "--ctc-$gate" --out "$scratch/$gate.json"
done
"$python" Verification/metal_work.py --val-only --run shadow="$scratch/shadow.json" \
  --run gated="$scratch/gated.json" --trace-pack "$pack" --gate-probes "$probe" > "$scratch/work.json"
"$cli" --val-only --v2d "$pack" --corpus "$corpus" --skip-plans --modes pass2 \
  --kv-cache q8_0 --max-tokens 8 --out "$scratch/turn.json"
"$python" Verification/metal_work.py --val-only --run revision="$scratch/turn.json" \
  --revision-pack "$pack" > "$scratch/work-pass2.json"
"$cli" --val-only --v2d "$pack" --corpus "$corpus" --skip-plans --modes beam3,pass2 \
  --kv-cache q8_0 --max-tokens 8 --gpu-search --revision-draft --out "$scratch/draft.json"
"$python" Verification/metal_work.py --val-only --run revision="$scratch/draft.json" \
  --revision-pack "$pack" > "$scratch/work-draft.json"
"$python" - "$scratch/turn.json" "$scratch/draft.json" <<'PY'
import json
import sys
from pathlib import Path

def revisions(path):
    report = json.loads(Path(path).read_bytes())
    assert report["split"] == "val" and report["completed"]
    return [t["ids"] for t in report["trials"] if t["mode"] == "pass2"]

if revisions(sys.argv[1]) != revisions(sys.argv[2]):
    raise SystemExit("Draft verification changed the revision")
PY
"$cli" --val-only --v2d "$pack" --corpus "$corpus" --skip-plans --modes pass2 \
  --kv-cache fp16 --gpu-search --revision-beam 3 --max-tokens 8 --out "$scratch/beam-turn.json"
"$python" Verification/metal_work.py --val-only --run revision="$scratch/beam-turn.json" \
  --revision-pack "$pack" > "$scratch/work-beam-pass2.json"
"$cli" --val-only --v2d "$pack" --corpus "$corpus" --probe-bins 0 --max-tokens 8 \
  --kv-cache fp16 --gpu-search --revision-beam 3 --out "$scratch/beam-endpoint"
"$python" Verification/metal_parity.py --val-only --fixture-arch "$arch" --fixture-frontend "$front" \
  --corpus "$corpus" --probe "$scratch/beam-endpoint" --check-beam8

# A narrow fixture exercises the generic path. Here use a 512-wide model
# with a small vocabulary so the actual draft kernels also get exercised.
branch="$scratch/branch"
"$python" Verification/make_metal_fixture.py --val-only --arch branch --channels 256 --bins 159 \
  --quant mixed_w4_w6 --neural-entry-mode single_gelu --kv-cache q8_0 --out "$branch"
run_branch=("$cli" --val-only --v2d "$branch/mixed_w4_w6" --corpus "$branch/iphone_benchmark_bundle.json"
            --skip-plans --gpu-search --max-tokens 8)
"${run_branch[@]}" --beam-draft --probe-bins 0 --out "$branch/probe"
"${run_branch[@]}" --kv-cache q11_0 --probe-bins 0 --out "$branch/wide"
"${run_branch[@]}" --revision-reuse --revision-beam 3 --probe-bins 0 --out "$branch/entries"
"$cli" --val-only --v2d "$branch/mixed_w4_w6" --corpus "$branch/iphone_benchmark_bundle.json" \
  --skip-plans --gpu-search --max-tokens 24 --revision-draft --probe-bins 0 --out "$branch/continuation"
"${run_branch[@]}" --revision-reuse --revision-draft --modes beam3,pass2 --out "$branch/reused.json"
# Force a closed gate. The final flush and bidirectional revision still run.
"${run_branch[@]}" --revision-reuse --revision-draft --modes beam3,pass2 --ctc-gated \
  --ctc-threshold 1 --ctc-min-frames 1 --out "$branch/quiet.json"
"$python" Verification/metal_work.py --val-only --run quiet="$branch/quiet.json" \
  --revision-pack "$branch/mixed_w4_w6" --gate-probes "$branch/probe" > "$branch/checked-quiet.json"
"$python" Verification/metal_work.py --val-only --run reuse="$branch/reused.json" \
  --revision-pack "$branch/mixed_w4_w6" > "$branch/checked-reuse.json"
"${run_branch[@]}" --modes beam3 --trace-work --ctc-shadow --ctc-min-frames 1 --out "$branch/plain.json"
"${run_branch[@]}" --modes beam3 --trace-work --ctc-shadow --ctc-min-frames 1 --beam-draft --out "$branch/joint.json"
"${run_branch[@]}" --modes beam3 --trace-work --ctc-shadow --ctc-min-frames 1 --beam-draft --steps-per-submission 2 --out "$branch/bounded.json"
"$python" Verification/metal_work.py --val-only --run plain="$branch/plain.json" --run joint="$branch/joint.json" \
  --run bounded="$branch/bounded.json" --trace-pack "$branch/mixed_w4_w6" > "$branch/verified.json"
"$python" - "$branch" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
probe = json.loads((root / "probe/probe.json").read_bytes())
wide = json.loads((root / "wide/probe.json").read_bytes())
entries = json.loads((root / "entries/probe.json").read_bytes())
continuation = json.loads((root / "continuation/probe.json").read_bytes())
if continuation["revision_draft_boundaries"] < 6 or continuation["max_future_delta"] != 0:
    raise SystemExit("Missing continuation checks or unexpected future response")
quiet = json.loads((root / "checked-quiet.json").read_bytes())
combined = quiet["runs"]["quiet"]
if (quiet["ctc_trace_checks"][0]["silent_chunks"] != 9 or combined["silent"]["max_decoder_ms"] != 0
        or combined["gated_arrivals"] != 9 or combined["wall_ms"]["pass2_turn"]["count"] != 1):
    raise SystemExit("A closed gate must skip live search without suppressing revision")
runs = json.loads((root / "verified.json").read_bytes())["runs"]
if any(run["ctc_min_frames"] != 1 for run in runs.values()):
    raise SystemExit("Command-line CTC frame count did not reach the Metal session")
if (probe["beam_draft_checks"] < 3 or probe["second_draft_checks"] < 4 or probe["commit_draft_checks"] < 3
        or probe["deep_draft_checks"][0] < 4 or probe["deep_draft_checks"][1] < 5
        or probe["max_future_delta"] != 0 or probe["future_kv_bytes_compared"] <= 0):
    raise SystemExit("Missing live beam draft branch checks or unexpected future response")
if (entries["max_future_delta"] != 0 or not entries["entry_ids_equal"] or entries["revision_cache_checks"] != 2
        or entries["final_revision_checks"] != 1 or not 0 <= entries["entry_hidden_delta"] <= 0.05
        or not 0 <= entries["entry_logit_delta"] <= 0.05):
    raise SystemExit("Unexpected change in a revision using saved frontend activations")
if wide["kv_cache"] != "q11_0" or wide["fused_kv_values_checked"] <= 0 or wide["max_future_delta"] != 0:
    raise SystemExit("Missing Q11 round-trip checks or unexpected future response")
for run in (runs["joint"], runs["bounded"]):
    if not all(run["gate_outputs_equal_to_baseline"].values()) or run["paired_to_baseline"]["beam3"]["identical_ids"] != 1:
        raise SystemExit("Live draft changed the beam, confidence, display or committed tokens")
print("Live beam draft checks passed", probe["beam_draft_checks"], probe["second_draft_checks"],
      probe["commit_draft_checks"], probe["deep_draft_checks"])
PY
[[ ${2:-} == --simulator ]] || exit 0

# Only a new temporary simulated device is eligible. Do not select or erase
# an existing simulator, a paired phone or a user's installed app.
Verification/build_metal_ios.sh --replay-only
build="$PWD/Verification/build/ios-replay"
identifier=org.bitexperiments.SirloinMetalVerification
xcodebuild -project "$build/CausalBCIBench.xcodeproj" -scheme CausalBCIBench \
  -configuration Release -destination 'generic/platform=iOS Simulator' \
  -derivedDataPath "$build/DerivedData" ARCHS=arm64 PRODUCT_BUNDLE_IDENTIFIER="$identifier" \
  CODE_SIGNING_ALLOWED=NO build
app="$build/DerivedData/Build/Products/Release-iphonesimulator/CausalBCIBench.app"
test -f "$app/default.metallib"
simulator=$(xcrun simctl create "SIRLOIN-Verification-$(uuidgen)" \
  "${SIRLOIN_SIM_TYPE:-com.apple.CoreSimulator.SimDeviceType.iPhone-17-Pro}" \
  "${SIRLOIN_SIM_RUNTIME:-com.apple.CoreSimulator.SimRuntime.iOS-26-4}")
[[ -n $simulator ]]
xcrun simctl boot "$simulator"
xcrun simctl bootstatus "$simulator" >/dev/null
xcrun simctl install "$simulator" "$app"
container=$(xcrun simctl get_app_container "$simulator" "$identifier" data)
[[ -d $container/Documents ]]
directory="$container/Documents/Fixture"
"$python" Verification/stage_validation.py --val-only "$pack" "$fixture" "$directory"
modes=greedy,beam3,beam8,pass2
wake_args=(--ctc-shadow --ctc-threshold 1 --ctc-min-frames 1)
"$cli" --val-only --v2d "$pack" --corpus "$corpus" --skip-plans --modes "$modes" \
  --out "$scratch/mac.json" --steps-per-submission 4 "${wake_args[@]}"
xcrun simctl launch "$simulator" "$identifier" --autorun-v2d Fixture --val-only \
  --compute CPU_AND_NE --paced 0 --modes "$modes" --out validation.json --skip-plans --steps-per-submission 4 \
  "${wake_args[@]}"
report="$container/Documents/validation.json"
deadline=$((SECONDS + 120))
while [[ ! -f $report.done ]]; do
  if (( SECONDS >= deadline )); then
    echo "Simulator replay did not produce a completion marker" >&2
    exit 1
  fi
  sleep 1
done
[[ $(cat "$report.done") == completed ]] || { cat "$report.done" >&2; exit 1; }
"$python" - "$scratch/mac.json" "$report" <<'PY'
import json
import sys
from pathlib import Path

mac, ios = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
for d in (mac, ios):
    if not (d["completed"] and d["split"] == "val" and d["is_architecture_stub"]
            and set(d["modes"]) == {"greedy", "beam3", "beam8", "pass2"} and d["compute_units"] == "METAL"
            and d["quant"] == "mixed_w4_w6" and d["kernels"]["v2"]["kv_cache"] == "q8_0"
            and d["kernels"]["v2"]["work"]["full_chunk"]["count"] == 12
            and d["kernels"]["v2"]["ctc_min_frames"] == 1 and not d["kernels"]["v2"]["ctc_gated"]
            and d["kernels"]["v2"]["silent"]["full_chunk_ms"]["count"] == 12
            and d["latency_ms"]["pass2_turn"]["count"] == 1
            and d["kernels"]["steps_per_submission"] == 4 and len(d["trials"]) == 4):
        raise SystemExit("Incomplete or unexpected replay")
if mac["checkpoint_sha256"] != ios["checkpoint_sha256"] or mac["trials"] != ios["trials"]:
    raise SystemExit("Simulator and Mac outputs differ")
print("Matched all four validation paths on the Mac and iOS simulator")
PY
