# Galaxy Tab S12+ and S12 Ultra bring-up

**Physical validation is pending on both tablets.** Run once per device and firmware. A passing host build cannot establish tablet latency, battery drain, driver reliability or clinical performance. Keep BIT-test locked. Every export, fixture generation, self-test and replay requires `--val-only`.

[Run the full check](#one-command-per-tablet) · [Optional Wave 4](#optional-wave-4-comparisons) · [Read the evidence](#acceptance-checks) · [Finish the physical checks](#manual-checks-on-each-tablet) · [Host measurements](#host-measurements)

## Prepare the host once

Use Bash from the repository root on macOS or Linux. Activate the project Python environment with PyTorch, Transformers, NumPy, regex and the exporter dependencies. Install JDK 17, Android SDK 35, build-tools 35.0.0 and platform-tools. The build uses Gradle's debug signing key. Keep that key for updates. It leaves the unsigned release APK on the host.

```bash
set -euo pipefail
export PATH="$HOME/.cargo/bin:$ANDROID_HOME/platform-tools:$PATH"
export PYTHON="$(command -v python)"
export ANDROID_NDK_HOME="$ANDROID_HOME/ndk/27.2.12479018"
android=mobile/android_bci
verify="$android/verification"
apple=mobile/iphone_causal_bci
work="$(mktemp -d "${TMPDIR:-/tmp}/bci-tablet.XXXXXXXX")"
printf 'Private reports and packs in %s\n' "$work"

rustup target add aarch64-linux-android
cargo fetch --locked --manifest-path "$android/Cargo.toml"
bash "$verify/run_on_tablet.sh" --bringup --val-only --build-only --out "$work/build-check"
```

Set `ANDROID_HOME` and `JAVA_HOME` before running the block. The first Gradle build may fetch dependencies. Cargo builds are offline and locked. The runner uses `glslc` from `PATH`, `GLSLC` or the NDK. It builds a fresh arm64 CLI and JNI library, verifies the exported symbols against the C headers and Kotlin declarations, then checks every ELF load segment, the JNI library's SONAME, byte identity and 16 KiB ZIP alignment in both app APKs.

Reports include trial IDs, neural inputs, decoded text and device data. Use a private local directory outside the checkout, with room for model copies, native builds and all parity captures. Keep packs immutable during the run. The runner rejects an existing output directory. Its only device staging areas are a unique directory under `/data/local/tmp/bci_verify` and a short-lived synthetic test folder in the debug app cache.

## Prepare the packs

These commands use the staged T15 SIRLOIN Small and Studio library. The local Qwen sources are 0.8B W8 and 2B W4E8. Convert both to Android linear layout. The runner requires W4E8 for 2B and records both actual precisions.

```bash
sirloin="$apple/.inputs/CausalV2d"
studio="$apple/Resources/Conversation/conversation_pack.json"
q08="$work/Qwen35-0.8B-Base-W8"
q2="$work/Qwen35-2B-Base-W4E8"
for name in Qwen35-0.8B-Base-W8 Qwen35-2B-Base-W4E8; do
  "$PYTHON" "$verify/convert_qwen35_linear.py" --val-only \
    --source "$apple/.inputs/$name" --out "$work/$name" --chunk-rows 512
done
```

For the **W4E8 run at both sizes**, run the next block before assembling `inputs`. It downloads the public 0.8B Base snapshot pinned to the same revision as the staged W8 model. It needs `huggingface_hub`, `safetensors` and about 2.4 GB of additional space. The source weight hash comes from that revision's LFS metadata. The isolated cache keeps the local-only exporter on the pinned revision. To use the staged 0.8B W8 control instead, skip this block.

```bash
q08="$work/Qwen35-0.8B-Base-W4E8"
(
  export HF_HOME="$work/qwen08-hf" HF_HUB_CACHE="$work/qwen08-hf/hub"
  export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
  "$PYTHON" - --val-only <<'PY'
import hashlib, sys
from pathlib import Path
from huggingface_hub import snapshot_download

if sys.argv[1:] != ["--val-only"]:
    raise SystemExit("Use --val-only")
revision = "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68"
shard = "model.safetensors-00001-of-00001.safetensors"
folder = Path(snapshot_download(
    "Qwen/Qwen3.5-0.8B-Base", revision=revision, token=False,
    allow_patterns=["config.json", "tokenizer.json", "model.safetensors.index.json", shard],
))
digest = hashlib.sha256()
with (folder / shard).open("rb") as stream:
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        digest.update(chunk)
if folder.name != revision or digest.hexdigest() != "c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c":
    raise SystemExit("Unexpected Qwen 0.8B source revision or weights")
ref = folder.parents[1] / "refs" / "main"
ref.parent.mkdir(exist_ok=True)
ref.write_text(revision)
PY
  "$PYTHON" scripts/export_qwen35_metal.py --val-only --layout linear \
    --model Qwen/Qwen3.5-0.8B-Base --bits 4 --embedding-bits 8 --out "$q08"
)
```

Use an existing trained T15 FETTUCCINE Small pack for `fett` or export one below. The local iPhone inputs do not include this checkpoint. If `FETTUCCINE_RUN` is unset, the commands fetch the archived project run with the configured `ezgh:` remote. They check the training checkpoint against the SHA-256 in the [Small calibration manifest](../../results/paper2/t15_small_recal/run.json).

```bash
if [[ -z "${FETTUCCINE_RUN:-}" ]]; then
  FETTUCCINE_RUN="$work/fettuccine-small-s42"
  rclone copy remote:bci-storage/checkpoints/fettuccine-small-s42/ "$FETTUCCINE_RUN" \
    --include '/BEST.pt' --include '/run.json' --include '/backbone/**'
  (cd "$FETTUCCINE_RUN" && printf '%s  BEST.pt\n' \
    465b1c78fb21941507199205fc7d79497a3b25baa4922cbdf575bfa72db0f8a4 | shasum -a 256 -c -)
fi
fett="$work/fettuccine-small"
"$PYTHON" "$verify/export_fettuccine_pack.py" --val-only \
  --checkpoint-dir "$FETTUCCINE_RUN" --quant w8 --verify --out "$fett"
```

The runner checks pack hashes, sidecars, model dimensions, recording days and validation indices before adb. It selects the first three complete dated validation speech clips and one recorded pause for Studio. The first eligible long speech recording supplies a **1,488-bin** Pass-2 prefix and a **1,500-bin** offline prefix. Cropped windows have no sentence reference. Whole speech clips supply turn comparisons and word-edit counts.

If the offline model uses a different index or fitted day, set `FETTUCCINE_CORPUS` to its own indexed validation JSON. Include an eligible recording of at least 1,500 bins. The file needs `split` set to `val`, `val_index_sha256` matching the pack, and `trials` with `id`, `day`, `num_bins`, relative `spikes` filename, `spikes_sha256` and `dtype` (`<f2` or `<f4` for raw recordings). Never relabel a corpus to fit a model.

```bash
inputs=(--sirloin "$sirloin" --studio-pack "$studio" --fettuccine "$fett"
        --qwen08b "$q08" --qwen2b "$q2" --speech-clips 3)
if [[ -n "${FETTUCCINE_CORPUS:-}" ]]; then
  inputs+=(--fettuccine-corpus "$FETTUCCINE_CORPUS")
fi
bash "$verify/run_on_tablet.sh" --bringup --val-only \
  "${inputs[@]}" --preflight-only --out "$work/preflight"
```

Preflight also builds the 44 synthetic cases and the index-matched Studio Qwen companion for Android instrumentation. To reuse the fixtures, add `--fixtures "$work/preflight/fixtures"` to the full command. Without that option the runner generates them automatically. Use `--speech-clips all` for every supplied clip including controls. A complete 771-clip library has 42,286 arrivals per paced pass, so plan for several hours per pass. The default subset is a bring-up sample and cannot establish cohort WER.

## One command per tablet

1. Enable developer options and Wireless debugging on the unlocked tablet. Pair on a trusted network using `adb pair HOST:PAIR_PORT`. Enter the code at the adb prompt. Read the separate connection address from the Wireless debugging screen. An alternative is `adb -s "$USB_SERIAL" tcpip 5555` while wired, then disconnect USB and use the tablet's Wi-Fi address with port 5555.
2. Disconnect the charger, USB, keyboard dock power and wireless charging. Confirm the battery is sufficient for a build, all comparisons and another 30 minutes of playback. Keep only this tablet online in `adb devices`. The runner checks for external power and simulated battery state. It never calls `dumpsys battery unplug`.
3. Record the tablet SKU, ambient conditions, screen brightness, refresh rate and power mode for comparisons. Keep the tablet unlocked, at fixed brightness, in the same orientation, with other compute-intensive apps closed. Use the connection address of this device in place of the example.

```bash
tablet=192.168.1.42:37591
run="$work/tablet-$(date -u +%Y%m%dT%H%M%SZ)"
bash "$verify/run_on_tablet.sh" --bringup --val-only --connect "$tablet" \
  --out "$run" "${inputs[@]}" 2>&1 | tee "$run.log"
```

The runner builds the CLI, release Rust JNI, debug APK, unsigned release APK and instrumentation APK. It installs the debug app with `adb install -r -t`, stages only the verified synthetic test inputs, and runs `:app:connectedDebugAndroidTest` with Vulkan requested. It then runs independent parity suites, real-pack comparisons and a continuous paced 30-minute soak. The runner restores the screen timeout and removes its own staging files on normal exit or interruption. After a wireless disconnect, inspect `screen.json` for the exact restoration command and `adb.log` for the unique staging path. Preserve the report and use a fresh `--out` for a new run.

## Optional Wave 4 comparisons

The default run stays unchanged. Add `--wave4` for three extra 2B jobs and three silence controls. To include 4B, supply a **host directory** with a verified schema-2 linear 4B W4E8 pack. The runner checks the pack and stages it on the tablet with the other models. From a cached, trained Hugging Face Base snapshot, prepare it once with the following command.

```bash
q4="$work/Qwen35-4B-Base-W4E8"
"$PYTHON" scripts/export_qwen35_metal.py --val-only --layout linear \
  --model Qwen/Qwen3.5-4B-Base --bits 4 --embedding-bits 8 --out "$q4"
```

If you already have a schema-1 4B pack, run `"$PYTHON" "$verify/convert_qwen35_linear.py" --val-only --source "$metal4" --out "$q4"` instead. The converter streams complete 8-row tiles and checks dequantized FP16 bits against the Metal layout. Use trained weights for device benchmarks.

Both [4B](https://huggingface.co/Qwen/Qwen3.5-4B-Base/raw/main/config.json) and [9B](https://huggingface.co/Qwen/Qwen3.5-9B-Base/raw/main/config.json) use 32 layers and 16 DeltaNet query/key heads. Each pair of adjacent value heads shares one query/key head after convolution. The 4B model shares its vocabulary and output weights. Its W4E8 weight file is 2,923,233,280 bytes. The exporter also accepts `--model Qwen/Qwen3.5-9B-Base` with a fresh output directory. Its independent W8 output head brings W4E8 weights to 6,510,936,064 bytes, requiring 64-bit offsets. The tablet slot accepts only 4B.

After pairing and unplugging, run the following command using `inputs` from the host setup. Omit `--qwen-4b "$q4"` to run without the extra pack. For an offline check, replace `--connect "$tablet"` with `--preflight-only` and choose a new output directory.

```bash
run="$work/wave4-$(date -u +%Y%m%dT%H%M%SZ)"
bash "$verify/run_on_tablet.sh" --bringup --val-only --connect "$tablet" \
  --out "$run" "${inputs[@]}" --wave4 --qwen-4b "$q4" 2>&1 | tee "$run.log"
```

Each row below can also run independently by replacing `--wave4` with its flags. An explicit duration or beam overrides the preset. The normal 30-minute soak still runs last. Check the exact input IDs and hashes in `validation.json`, the per-job results under `benchmarks/` and the pass or failure of each step in `summary.json`.

| Option | Required evidence and interpretation |
| --- | --- |
| `--idle-gate-seconds 120` | Three fresh paced runs use the same repeated dated pause and 376 arrivals each. CTC threshold 1 holds Vulkan and CPU closed. Require exactly one `encode_chunk_gate_only` call per closed arrival and no wake, text, endpoint or chained call. Threshold 0 forces the Vulkan open control to wake and chain. A dated speech clip follows the last scheduled bin only to satisfy Studio library validation. |
| `--pass2-union-beam 8` | Use the same complete turns and 2B scorer as `qwen2b-stateless`. Require measured `pass2_ms` and a positive deduplicated `pass2_union_candidates` count matching the scored pool on every turn. Inspect changed winners, extra edits and turn p50/p95. A different winner is allowed. Beam 16 is also available. |
| `--live-escalation-beam 8` | Paced Greedy with live 2B must exercise both Greedy fast paths and escalated beam searches, with real LM calls, no fallback and zero service or backlog deadline misses. Compare extra edits and service time against the matched Greedy run. Repeat with `--live-escalation-beam 5` in a fresh directory for Beam-5. The smoke test uses a 0.5-nat token surprisal threshold so the short sample exercises escalation. Use `--live-escalation-margin 1.5` for the native default. If no escalation occurs, coverage remains unverified. |
| `--truecase --cross-turn-context 2` | Check incremental scoring of truecased candidates with both period and question suffixes. Require `question_scoring`, cache telemetry and history depths `0, 1, 2, 2, 0` across four complete same-day trials followed by a different recording day. Only past decoded winners condition the LM. This is a history, eviction and reset smoke test on a separate sequence, independent of `--speech-clips`. |
| `--qwen-4b "$q4"` | Require both stateless and incremental whole-turn replay, identical final text and edit counts, nonzero measured LM time, per-turn latency and process peak RSS (`vm_hwm_bytes`). Compare with the 2B controls on the same IDs. RSS includes the replay process and does not measure all GPU allocations. |

The idle duration is per arm, from 1 to 3,600 seconds. Short runs only check execution. For power comparisons use a duration long enough for the charge counter to change, and repeat at fixed brightness and similar thermal state. Each arm has its own `power.json` and `telemetry.jsonl`. Require both deadline counts to be zero and the same unplugged sensor checks as the long soak. Inspect `gate_only_calls` for one batched submission per closed arrival, including preroll rebuilds.

`benchmarks/idle-comparison.json` reports mean, p50 and p95 service time, mAh and mAh/min over the observed process window. Negative signed differences mean Vulkan closed used less time or charge per minute than that control. Check `verified` before drawing conclusions. A missed deadline or missing sensor fails the comparison. A missing charge counter leaves the rate null. An unchanged counter cannot establish an energy saving. These runs include process startup, sampling and report transfer.

## Acceptance checks

Inspect `summary.json` first. A zero exit with `automated-checks-passed` covers only the automated checks. `build-only` and `preflight-only` have narrower meanings. Failures are retained even if subsequent checks pass. Unavailable GPU modes are listed in `unsupported`. A missing driver feature gives no evidence about that mode. Both models still require the manual checks below.

| Check | Passing evidence |
| --- | --- |
| Device and Vulkan | `device.json` records manufacturer, product, SoC, board, API, page size, RAM, storage and battery. Require a physical arm64 device, API ≥ 33, Vulkan ≥ 1.3 and a successful compute probe. Compare the reported GPU with the expected Mali-G1 Ultra MC12 and native subgroup width with 16. Record any discrepancy before making a device-specific claim. Forced virtual 16 does not measure native width. |
| Precision eligibility | `capabilities.json` records `has_storage16`, `has_fp16`, `has_rounding_rte`, `has_coopmat`, subgroup width and thermal headroom. The harness requests FP16 activations only when the first three flags are true, and cooperative matrices only after the opt-in probe succeeds. The FP16 request flag alone cannot prove every shader used half storage. |
| APK and JNI | `build/artifacts.json` reports ≥16,384-byte alignment for every arm64 LOAD and APK library offset. The packaged library must match the verified build. Require successful installation and zero failures, errors or skips across activity, Compose and native instrumentation in `build/instrumentation.json`. |
| Synthetic parity | Each supported `parity-*/summary.json` must pass **44/44** with one binary hash and four CPU threads. There are 7 SIRLOIN, 30 FETTUCCINE, 6 Qwen and 1 Studio cases. Run CPU, default Vulkan, supported FP16 and cooperative modes separately, plus forced virtual subgroup 16. CPU fast-int8 controls never receive Vulkan options. |
| Greedy drafting | `benchmarks/drafting/summary.json` checks the first three selected trials or fewer. Require exact token IDs, token log probabilities, text, stop reason and five byte-identical binary probes per trial. The probes cover encoder states, logits and three CTC outputs. Two warm-up runs with probes precede four unpaced measurements per setting in ABBA order twice. Speedup is baseline divided by drafted median time. |
| SIRLOIN live | For paced Greedy, no-draft, separate encode/decode, CPU closed gate and Beam-3, require **zero** `chunks_over_320ms` and **zero** `backlog_over_320ms`. Compare p50, p95, p99 and max. Require actual chained calls in Greedy, zero in the separate and CPU-gate controls, and identical per-arrival decisions, scores, transcripts and word edits for drafting and chaining. The CPU gate may change low CTC bits. Count those separately and reject changed decisions or text. |
| Full windows | In `benchmarks/pass2-*.json` and `fettuccine-*.json` check exact lengths, matching token IDs, stop reason and transcript against default Vulkan. Use `mode_timings.pass2` and `mode_timings.greedy` respectively. These are full-window times, with no 320 ms streaming deadline or WER claim. |
| Qwen turn | For each size, require actual candidate scoring, incremental cache telemetry and identical final text, word edits and reference counts for stateless and incremental scoring. Compare `lm_ms` and the separate `turn_rescore` distribution. |
| Qwen live | Match Beam-3 and word-boundary-only controls at margins 0 and 1.5. Require zero scoring errors and no deadline misses. Record calls saved, changed arrivals and extra word edits. The gate changes decisions by design. `margin_candidate` requires fewer calls with no extra edits on this sample. Keep it off for general use until independent validation. |
| Soak | Require one native session over ≥1,800 s with 5,626 scheduled 16-bin arrivals including the one at time zero. Both deadline counts must be zero. The executable stays loaded across repeated clips, preserving the pacing clock. Inspect `benchmarks/soak.json`, `telemetry.jsonl` and `power.json` under `benchmarks/`. |
| Power and thermals | Require real unplugged readings, ≤60 s gaps at a nominal 30 s cadence, no counter increase, nonnegative percentage-point and mAh drain, peak Android thermal status below 3 and peak headroom below 1.0. Drain is the initial minus final charge counter in µAh divided by 1,000. CPU policy clocks are kHz and GPU clocks Hz. Missing headroom, charge counters or driver clocks leave the measurement unverified. There is no validated battery-life target for these tablets yet. |

The soak reads `AThermal_getThermalHeadroom(manager, 0)` in a separate CLI process alongside `dumpsys battery`, `dumpsys thermalservice` and readable CPU/GPU sysfs counters. Sampling and Wi-Fi consume power. The recorded interval also includes process startup and report transfer. Use the same procedure for each comparison. Do not grant root or change thermal policy to obtain a counter. The app's [battery soak](android_app/README.md#replay-and-compare) provides a separate foreground-service measurement.

## Manual checks on each tablet

- [ ] **Removable storage.** Copy a verified linear Qwen pack and the SIRLOIN model, each in its own folder, to the microSD card. Keep an internal copy for comparison. In **Settings & packs → Link folder**, select the folder containing the manifest through the system document picker. Grant read access and rescan. Confirm the linked folder is listed and the selected pack opens from detached descriptors. Import the matching validation recordings locally. Replay the same clip from each model location and compare the displayed text and endpoint.
- [ ] **Persistent SAF access.** Force-stop and reopen the app, then reboot and repeat. The saved tree URI must reopen without another grant. Stop playback and close the app before ejecting the card. An unavailable card must produce a recoverable error. Remount and rescan, then verify **Unlink** releases access. If a provider lacks random access, verify **Import copy** independently and record that direct loading remains unverified.
- [ ] **Screen off.** Allow playback notifications, start a multi-minute take at 1× and lock the screen. Check `adb -s "$tablet" shell dumpsys activity services org.bitexperiments.bci` for `SessionService`. Unlock and confirm playback advanced without duplicate releases. Repeat and use **Stop** in the notification. The service, notification and partial wake lock must end after in-flight work drains.
- [ ] **GPU recovery.** The instrumented Compose test injects two losses to verify bounded retries and CPU fallback. A physical driver loss remains unverified until observed. When one occurs, retain the error and packet position and check that no previous revision is emitted twice. A second loss must move both gates to CPU. Require identical release positions and endpoints throughout recovery. Require identical text on the same backend. On CPU fallback a near-tie may change replay text, but the original displayed release must stay intact. Do not reset the GPU or remove a mounted model during playback.
- [ ] **Record the decision.** Archive the reports privately per tablet and firmware. Mark missing sensors, untested precision packs, native subgroup differences and unobserved recovery explicitly. Keep optional modes disabled when their equivalence checks fail.

## Optional Physical Mali-G1 Profiling Follow-ups

- **M3** If profiling shows that per-key attention barriers cost significant time, test a 16-wide partner-lane dot product that removes those barriers.
- **L11** On a Mali GPU with more than eight cores, try two-pass GroupNorm if profiling identifies FETTUCCINE GroupNorm as a bottleneck.

**L5** Future JNI work can expose `refresh_affinity` and `cancel_benchmark` to the app.

## Recommended Live Qwen Operating Points (Full 713-Trial T15 Val Sweep)

A 1,500-setting `--val-only` Pareto sweep across all 713 real T15 validation trials ([mobile_qwen_pareto.md](../../results/paper1/mobile_qwen_pareto.md)) found that waiting for the first nonempty acoustic winner per turn (fixed in H1) combined with raised hysteresis (`2.00`) and acoustic margin gating (`1.5 nats`) cuts both flicker and GPU calls dramatically (both remain opt-in and off by default):

- **Recommended balanced / low-flicker (`2B W4E8`, `λ=0.30`, `hysteresis=2.00`, `margin=1.5`, word-boundary off):** `4.98%` live WER (vs `5.58%` speech-only), `NE = 0.0385` flicker (vs `0.0879` speech-only), **79.2%** Qwen GPU calls saved (`1.51×` est. GPU time, **572 MiB** smaller than W8).
- **Max accuracy (`2B W8`, `λ=0.30`, `hysteresis=2.00`, `margin=1.5`):** `4.77%` live WER, `NE = 0.0402`, **68.5%** GPU calls saved.
- **Lowest power (`0.8B W8`, `margin=1.5`):** `5.16%` live WER, `NE = 0.0599`, **85.7%** GPU calls saved (`1.38×` est. GPU time).

## Host measurements

All numbers below are validation-only, collected on an Apple M4 with four CPU threads in a release build. Vulkan results use MoltenVK. The host reported subgroup 32, 16-bit storage, FP16 arithmetic and round-to-nearest-even. The cooperative matrix probe was unavailable. **None of these rows measures a Galaxy Tab.**

The host parity suite passed 44/44 each on CPU, Vulkan, Vulkan with FP16 requested and forced virtual subgroup 16. Validation layers reported no errors. The host layer repeatedly warned that it did not recognize `VK_KHR_portability_subset`. A three-second CPU soak exercised 11 arrivals without deadline misses. Use the separate 30-minute run for physical battery and thermal results.

### Live decoding and Qwen calls

The real `CausalV2d` Small pack used ConfLA-3 on T15 validation clips `val-303`, `val-430` and `val-33`, with 726, 956 and 848 bins. These are 159 arrivals and 21 reference words without a flush. These measurements are medians across four fresh processes per setting in ABBA order twice, after a warm-up with forced probes. Times exclude model loading and pacing waits.

| Greedy | Sum of arrival times (ms) | Decoder (ms) | Arrival p50 / p95 (ms) |
| --- | ---: | ---: | ---: |
| CPU, separate token steps | 7,730.01 | 4,714.76 | 45.06 / 95.25 |
| CPU, draft verification | 6,070.67 | 3,175.85 | 37.56 / 57.49 |
| Vulkan, separate token steps | 8,946.33 | 5,936.71 | 50.69 / 93.11 |
| Vulkan, draft verification | 7,119.88 | 4,356.90 | 43.93 / 60.89 |

Drafting reduced total compute by **21.47% on CPU (1.273×)** and **20.42% on Vulkan (1.257×)**. Decoder time fell by 32.64% and 26.61%, respectively. An earlier independent CPU series measured 6,502.00 → 5,354.97 ms (1.214×). On each backend, the two controls matched on every final token ID, log probability, transcript and stop reason, all 15 binary probes and all 159 Studio arrival records. The three trials are too few for a population estimate.

The separate and chained Studio paths matched on **159/159** arrivals for each of CPU Greedy, CPU Beam-3, Vulkan Greedy and Vulkan Beam-3. Chaining combined 131 encode/decode pairs per run. On the single Vulkan Greedy comparison, separate calls took 5,231.9 ms and chained calls took 5,235.6 ms. There was no measurable gain in that pair. Switching only the closed gate to CPU changed 17 CTC score bit patterns without changing text or decisions.

With real Qwen3.5-2B-Base W4E8 on CPU, Beam-3 and word-boundary triggering, two runs per setting gave the following results. These are final **display** edits, including unreleased drafts. No turn finalized autonomously on these short clips.

| Margin (nats) | Live scoring calls | Qualifying proposals | Median Qwen time (ms) | Display edits / words | Compute overruns per run |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 48 | 0 | 9,788.62 | 0 / 21 | 1, 2 |
| 1.5 | 9 | 126 | 4,144.75 | 1 / 21 | 5, 3 |

The margin saved **39 calls (81.25%)** and changed 23 intermediate displays. One final word changed from “walk” to “work”. The 126 qualifying proposals include singletons and cases that boundary filtering would already have skipped. **Keep margin gating off by default.** This sample demonstrates a call reduction, with an accuracy cost and no measured battery benefit.

A separate paced host smoke run added the recorded `pause-25` control for 191 arrivals. Default Greedy, no-draft, separate and Beam-3 each missed zero compute or backlog deadlines. The CPU closed gate missed 2 compute and 2 backlog deadlines. With the 0.8B W8 pack, 1.5 nats changed calls from 48 to 9 and kept 1/21 display edits. With the 2B W4E8 pack it changed calls from 47 to 9 and edits from 0/21 to 1/21. Both zero-margin arms had zero misses. The gated arms had 9/17 and 2/4 compute/backlog misses respectively. The host was shared with other work. These runs do not meet the full tablet acceptance criteria.

Stateless and incremental turn scoring produced the same per-trial results for each staged LM, with 1/21 word edits for 0.8B W8 and 0/21 for 2B W4E8. Cooperative matrices and all physical measurements remain open.

The 0.8B W4E8 export from revision `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68` used 585,170,944 weight bytes, down **27.09%** from 802,619,392 at W8. The tokenizer and validation index matched. A second export reproduced the weights, manifest and tokenizer byte for byte. The 0.8B W4E8 stateless and incremental results also matched at 1/21 word edits.

On a separate 191-arrival paced host run, 0.8B W4E8 made 48 calls at zero margin and 9 calls at 1.5 nats. The gate changed 11 intermediate displays and held final display edits at 1/21. Both settings had zero compute and backlog misses. Median arrival time fell from 75.41 to 62.24 ms while p95 rose from 178.30 to 189.02 ms. Different host loads prevent a controlled latency comparison with the earlier W8 run.

### Full-window checks

The archived `fettuccine-small-s42` checkpoint exported to a W8 blob of 246,104,064 bytes. The independent PyTorch round trip on 320, 1,500 and 1,723 synthetic bins matched greedy IDs with zero maximum absolute error in both encoder states and logits. Preflight passed with this trained model, the other three real packs and all 44 regenerated fixtures.

One host Vulkan replay per setting used the same `val-7` recording on day 14. Each default and FP16-requested pair agreed on token IDs, text and EOS. Times measure the named mode only. These single-window timings do not establish a speed difference.

| Mode | Bins | Tokens | Default (ms) | FP16 requested (ms) |
| --- | ---: | ---: | ---: | ---: |
| SIRLOIN Small Pass 2 | 1,488 | 14 | 672.64 | 685.46 |
| FETTUCCINE Small greedy | 1,500 | 11 | 597.57 | 618.91 |

On that same 1,500-bin window, the four-thread Rust CPU run took 1,078.66 ms. All 11 FETTUCCINE token IDs matched the independently quantized PyTorch checkpoint for Rust CPU and both Vulkan settings. The prefix has no full-sentence accuracy score.

### Weight size and scoring time

Use a fresh output folder to reproduce the CPU comparison. The script rotates pack order and warms each pack once before five measured runs. Each process loads the pack afresh. The summary includes binary and weight hashes, per-mode medians and ranges. Pack sizes refer to weight blobs only.

```bash
"$PYTHON" "$verify/convert_qwen35_linear.py" --val-only \
  --source "$apple/.inputs/Qwen35-2B-Base-W8" --out "$work/Qwen35-2B-Base-W8" --chunk-rows 512
cargo build --release --offline --locked --manifest-path "$android/Cargo.toml" \
  --target-dir "$work/host-target" -p bci-cli
"$PYTHON" "$verify/measure_quantization.py" --val-only \
  --replay "$work/host-target/release/bci_replay_rs" --out "$work/quantization" \
  --qwen-w8 "$work/Qwen35-2B-Base-W8" --qwen-w4e8 "$q2"
```

**Synthetic SIRLOIN Small.** All three exports used the same seed-42 model and 128 × 512 synthetic recording, 16 bins per arrival, greedy ConfLA-3, a 12-token budget, FP32 preprocessing and `q8_cross_blocks`. Each total sums the eight arrival times. The p50 and p95 columns give the median of each run's percentiles.

| Weights | Bytes | MiB | Total median [range] (ms) | Arrival p50 / p95 (ms) | Max absolute token log-probability change vs W8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| W8 | 252,772,352 | 241.06 | 207.43 [198.58–209.82] | 24.18 / 32.05 | 0 |
| W4 | 157,614,080 | 150.31 | 245.22 [243.73–254.68] | 27.00 / 42.43 | 0.09919548 |
| `mixed_w4_w6` | 192,036,864 | 183.14 | 240.86 [239.90–270.79] | 27.27 / 40.29 | 0.10731471 |

Every run produced token IDs `[48, 51]` and EOS. Relative to W8, W4 saved 37.65% of weight bytes and took 18.22% more time. Mixed W4/W6 saved 24.03% and took 16.11% more time. No trained W4 speech checkpoint was evaluated. These synthetic outputs cannot estimate recognition accuracy.

**Real Qwen3.5-2B-Base.** Both linear packs used revision `b1485b2fa6dfa1287294f269f5fb618e03d52d7c` and the same tokenizer and validation binding. Conversion checked all 206 tensors per pack. The benchmark scored 16 synthetic shared-prefix candidates in `sentPeriod` format. The times below are medians per batch. Each mode is timed separately.

| Weights | Bytes | MiB | Trie [range] (ms) | Flat (ms) | Incremental (ms) | Prefill (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W8 | 2,004,533,248 | 1,911.67 | 650.32 [616.14–951.06] | 1,018.41 | 601.81 | 121.57 |
| W4E8 | 1,404,485,632 | 1,339.42 | 598.38 [592.48–1,992.72] | 1,154.96 | 594.36 | 139.53 |

W4E8 saved **29.93%** of weight bytes. Its median trie and incremental times fell by 7.99% and 1.24%, while its flat time rose by 13.41%. The ranges overlap and host contention was substantial. Treat the latency differences as observations from this batch.

Within each pack the trie, flat and incremental sentence scores matched exactly and the maximum incremental token difference was zero. Both packs selected candidate 13 (zero-based). Between packs, the mean absolute sentence-score change was 0.66364 nats and the maximum was 1.34637 nats. The largest absolute token-score change was 1.39672 nats. Agreement on one winner does not establish equivalent WER.
