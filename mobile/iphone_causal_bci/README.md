# Measure neural speech decoding latency on iPhone

## Speech BCI Studio

The Metal app opens on the composer with **Embedded Model** selected when available. Check the checkpoint and lookahead in the header. Use **…** between takes to switch search, gate, hold or model. Opening diagnostics or settings pauses playback. **Studio** returns to the editor and clears the take. **Resume** continues from the last observed input, including after a background interruption. **Play again** starts a fresh take.

Tap the magnifying glass to search by trial number (for example, **val-231**) or recording date. Tap a selected date again to show all sessions. **Solo** plays the full recording. **+** adds it at the selected gap or the end. The eye reveals attempted cues and enables word search. During a take, reveal shows only words whose aligned ends have passed.

The dice samples two distinct sentences and partner clips without looking at decoder output. With the full pack it avoids repeating the previous take’s prompts and partner recordings, including recordings shared between one-word and two-word clips. The first partner segment starts 2–3.5 seconds after the aligned speech end. Partner bubbles show the cues heard during that recording. Silence, listening and the next sentence’s lead-in together allow time for a release. The editor may also insert a 1.5-second recorded hesitation between words. These are illustrative edits of separate tasks.

Start with **Greedy**, **Fixed 0.35** and **Long pause hold**. Both searches have a 48-token budget. The optional training calibration uses the full checkpoint digest and a log-scale meter. It displays 0.00133 for soup3 or 0.000695 for v2g. The long hold requires 12 stable EOS updates (3.84 s) or 24 inactive updates (7.68 s) with stable displayed words and stop evidence for the last 12. A single draft word supported by just one active arrival gets up to 48 inactive updates (15.36 s) on the quiet path. A second active arrival or word restores the usual hold. The shorter 5/8 setting can split a hesitation.

The WER shown during playback updates at each release. With rescoring enabled, **Live WER before LM** in diagnostics tracks the original words even when a bubble changes. A recording can end with the last words still visible and no autonomous endpoint. **Displayed WER** includes those words. **Released WER** treats undelivered reference words as missed. No flush or endpoint is synthesized. **Replay + 10 s recorded rest** starts a new take with ten extra seconds from the last recording day. It also works if speech is still pending after listening or a shorter closing pause. Remove the added pause in Studio to restore the original timeline. If sentences run together, lengthen the pause after the first partner cue and replay. **Details** separates new wakes during listening from words added to an earlier turn. Pause words include late additions even if the decoder later retracts them.

The presets are selected examples. The 15-second quiet example continues into attempted speech. Causality starts at prepared inputs. The decoder receives neural data and the recording day only. When composing a pause from multiple T15 pre-onset segments, the editor leaves another 800 ms at each cut and loops the remaining recorded ranges if needed. Continuous controls and April 7 inter-trial rest are unchanged.

With the trained soup3 pack in `.inputs/CausalV2d/` and local recordings in `Resources/`, run these commands from this directory. See the [validation results and failure analysis](Verification/StudioAudit.md). On the shared Mac, [submit Metal and Xcode work to the GPU queue](Verification/StudioAudit.md#reproduce-the-audit). The Studio check runs the Mac tests with the same patched Swift sources as the app. The full build checks the embedded hashes, validation files, arm64 architecture and public API scan. Signing also verifies the final app signature.

```sh
Verification/check_metal.sh --val-only --studio
Verification/check_studio_ui.sh --val-only
Verification/build_metal_ios.sh
Verification/build_metal_ios.sh --signed DEVELOPMENT_TEAM=YOUR_APPLE_TEAM_ID
```

The optional UI check creates and deletes its own iPhone 17 Pro Max simulator on iOS 26.4. Override `STUDIO_SIM_TYPE` and `STUDIO_SIM_RUNTIME` with compatible installed simulator identifiers. It exercises blind search and date filters, inserts and splits, play and step, background recovery, settings, autoscroll, both kinds of EOF and interruption of both benchmark screens. During a take, **Details** shows timing, thermal state and current and peak memory footprint. Simulator timings describe the host.

See [the validation audit](Verification/StudioAudit.md) for the full-pack commands and results. The 12-trial validation screen below uses a separate benchmark.

To install the signed Release, set `DEVICE_ID` to the paired phone’s identifier from `xcrun devicectl list devices` and run

```sh
xcrun devicectl device install app --device "$DEVICE_ID" \
  Verification/build/ios-device/DerivedData/Build/Products/Release-iphoneos/CausalBCIBench.app
```

### Optional turn-end language model

**… → Turn-End LM Rescore** is off on launch. With a trained Metal speech model selected, turn it on to use the detected Qwen3.5 Base pack or pick a folder in Files. The subtitle shows the model and its weight size. The build script detects the optional engine in `Kernels/Qwen35MetalEngine.swift`. To embed a pack with that engine, place its three files in `.inputs/Qwen35/` before building. The app also checks `Documents/Qwen35/`. The pack contains `qwen35_manifest.json`, `qwen35_weights.bin` and `qwen35_tokenizer.json`.

Greedy and Beam-3 still stream words from the speech model alone. At an autonomous EOS or quiet tail, the optional scorer considers complete transcripts using the already observed frames. A revision can change earlier words and can introduce errors. The badge reports all added time. **Details** separates live and released word errors. Switching the option off releases the language model and the extra Whisper buffers. If scoring fails at release, Studio keeps the live words and turns the option off.

See [Turn-end verification](Verification/TurnRescore.md) for the model interface, validation-only lookup tests and timing protocol.

## Causal-v2d validation

On iOS 18+, open **… → Causal-v2d validation**. Check the model and sample size before selecting **Run validation**. A pure Metal model uses the GPU. For a Core ML export, place the two `.mlpackage` directories or device-compatible `.mlmodelc` counterparts beside the original manifest and sidecars. **CPU + Neural Engine** is the default for Core ML. **All** also permits GPU scheduling. The screen reports greedy, Beam-3 and, when available, Beam-8 and non-causal Pass-2 revision. Share the JSON from the results screen.

The default corpus contains the app’s 12 historical T15 validation trials. To use the Python benchmark’s exact ordered cohort, put its prepared `iphone_benchmark_bundle.json` and `Spikes/` next to the model manifest. The loader checks the validation split, index fingerprint, recording day and spike dimensions. Each run saves an incomplete snapshot before replay and after each trial in each execution mode, then saves the completed report.

### Paced validation on the iPhone

Turn on **Real-Time Paced (320 ms)** to replay live greedy and beam-3 arrivals on the recording clock. Each trial and live mode starts its own monotonic grid. The first arrival is due at 320 ms and each subsequent arrival is due 320 ms later. A final partial chunk occupies one slot. Pass-2 starts at turn end and reports its own compute time. A long-turn Pass-2 fallback reuses a live greedy result when available.

From the repository root, run the signed app on the paired phone with the following command. The two input directories may be the same when the export includes its validation corpus. Choose a fresh local report filename for each run. The example uses Base W8 and the first 16 historical validation trials.

```sh
mobile/iphone_causal_bci/Verification/run_on_iphone.sh --val-only \
  results/paper1/coreml_hillclimb/base_final/bundles/final_ane_bc1s_matmul4d_w8 \
  results/paper1/coreml_hillclimb/base_final/swift_verify/w8_16val \
  mobile/iphone_causal_bci/Verification/build/base-w8-16val-paced.json CPU_AND_NE 1 greedy,beam3,pass2
```

Use `ALL` to allow GPU scheduling or `0` for an unpaced sweep. The helper uses `Documents/V2dHostReplay` as its transfer directory, starts a fresh app process, and waits for the run-specific `.done` marker before copying the complete JSON. Run one helper at a time on the unlocked phone. The app displays the current function or trial. Autorun keeps the foreground screen awake after the report is saved. Set `V2D_SKIP_PLANS=1` to omit the static plan reads. Direct launches accept `--autorun-v2d FOLDER --val-only [--skip-plans] --compute CPU_AND_NE --paced 1 --modes greedy,beam3,pass2 --out NAME.json` with the same validation checks.

`live_chunks_measured` counts each executed live update, including the terminal flush. `chunks_over_320ms` and `max_chunk_overrun_ms` use compute time for those updates. `max_wakeup_jitter_ms` measures positive wakeup lag after actual sleeps and is null when there were none. The report records initial and maximum thermal state, starting Low Power Mode and battery level, hardware identifier and both footprint peaks. Per-function `preferred_operation_counts` and `preferred_cost_pct` describe the Core ML static plan for the chosen device configuration. Cost percentages use operations with known cost. `ops_without_cost` counts the rest.

### Replay ABI and policies

| Export | Encoder and cross attention | Decoder |
|---|---|---|
| Schema 1 | Absolute write offset, contiguous occupied prefix | Left-aligned prefill, scalar position and integer beam parents |
| Schema 2 | Four persistent sinks, one 16-bin FIFO write per arrival | Right-aligned prefill, FIFO self mask and one-hot 3×3 beam parents |

The uncompressed NumPy archive holds four KV seed tensors for the encoder and decoder. Schema 2 also stores its FP32 encoder, decoder and mode embedding tables there. Encoder position and mode are added in FP32 before the FP16 cast. An all-`-100` frame clears its frontend validity bit. The attention masks still track occupied frame slots. On a partial final arrival, only the real prefix of the 16 reserved FIFO slots is visible. Padded flush bins are valid zero observations.

The runtime compiles each package once per session. The benchmark collects compute plans before loading the runtime, then replays the full cohort in greedy, beam-3 and Pass-2 phases. Reports retain corpus order and the requested mode order. Each phase loads its own step function. Pass-2 releases the live encoder and ingest function. Resets clear existing state buffers in place and restore the live sink frames. Standalone revisions reuse the decoder cache. Interactive revisions allocate a separate cache to preserve live state. Input providers, page-aligned FP16 and Int32 tensors, output backings, and vocabulary and beam workspaces are reusable. When Core ML declines a proposed output backing, the runtime transfers the returned tensor into the reserved buffer. Foundation text processing, reports and the Core ML prediction API can allocate. Physical allocation counts require device profiling.

`CausalStreamingEngine.V2d` is single-owner and synchronous. Call `reset(day:)` before each recording. Immediately afterwards, `setDayAffineOverride(blocks:bias:)` accepts flattened FP16 physical 128×128 blocks and native-order bias for that recording. The following reset reloads the recorded day's affine, with an identity transform for unseen days. `ctcBlankProb` borrows the valid portion of the latest chunk output until the next append or reset. `beginRevision` and `endRevision` preserve the live encoder and cross-attention state.

Greedy and beam-3 use raw-vocabulary log probabilities, Whisper suppression lists and the configured prompt. Beam-3 ranks stopped paths separately with length penalty 0.2. ConfLA-3 takes the common prefix of three proposals, excludes the open trailing word and requires a geometric-mean lexical probability of 0.75. A nonfinal rewrite needs a 0.15 improvement in mean forced-tail log probability including WAIT. LA-3 and unconstrained decoding are also selectable.

**Pass-2 matches the cued-turn policy in `scripts/bench_coreml_v2d.py`.** At up to `min(1500, pass2_max_bins)` original bins, run `pass2_bidir` using the manifest’s padded width (1,536 in production) and greedily decode from an empty committed prefix with WAIT disabled. Accept the revision regardless of word-count change. Longer turns retain the live greedy result. Only the live path appends the checkpoint’s final flush.

### Headless validation on macOS 15+

From the repository root, build the shared Swift replay binary and run its model-free checks. Optional export-directory arguments also check real manifests, the NPZ members, the tokenizer and day-affine sizes.

```sh
kit=mobile/iphone_causal_bci
"$kit/Verification/build.sh"
"$kit/Verification/build/Replay" --val-only --self-test
```

For a paired measurement, set `EXPORT`, `CHECKPOINT`, `CORPUS` (a new directory), and `PYTHON_REPORT` to the corresponding export, checkpoint and Python benchmark artifacts. This example uses the Python benchmark's first validation trial. Set `--wer-trials 0` in the Python benchmark and materializer for the full checkpoint cohort (535 trials for days 0–33 or 713 trials for days 0–44). The materializer preserves FP32 input values and the checkpoint’s tokenizer cleanup and flush settings. Run the inference command inside the Mac compute queue.

```sh
~/envs/bit-mac/bin/python "$kit/Verification/export_val_replay.py" \
  --val-only --bundle "$EXPORT" --checkpoint-dir "$CHECKPOINT" --wer-trials 1 --out "$CORPUS"
"$kit/Verification/build/Replay" --val-only --v2d "$EXPORT" \
  --corpus "$CORPUS/iphone_benchmark_bundle.json" --compute CPU_AND_NE \
  --out "$CORPUS/swift.json" --python-report "$PYTHON_REPORT"
```

The comparator checks the checkpoint, export settings, compute units, policy, token budget, flush, trial order and references. By default it requires identical cohort sizes. With `--match-prefix`, the shorter cohort must match the start of the longer one in the same order. It compares transcripts and word errors on those paired trials only. It prints the WER delta and normalized transcript mismatch count for each requested mode and exits unsuccessfully on a difference. Use `--modes greedy,beam3,pass2` and `--max-tokens 48` to match a reference run. The production comparison requires a Python report with verified export provenance and WER rows.

The JSON reports p50/p95/p99 in milliseconds for full 16-bin encoder arrivals, decoder steps at each beam width, nonfinal full chunks including search and policy updates, and eligible Pass-2 turns. Full-chunk statistics also appear separately by beam width. The unpaced measurements include first-use costs and reflect real trial prefixes. The Python microbenchmark repeats a warmed midpoint prefix, so its latency distributions have a different sampling scheme. `run_peak_phys_footprint_mb` is sampled process footprint and `process_peak_phys_footprint_mb` is the kernel lifetime peak. V2d keeps models resident throughout the run. Per-function static plan percentages exclude constant declarations and report missing costs and plan errors. `--skip-plans` skips plan collection.

## Original phone benchmark

1. **Connect and sign.** Plug an unlocked iPhone running iOS 18 or later into the Mac. Open `CausalBCIBench.xcodeproj`, select the app target, then choose your **Team** under **Signing & Capabilities**. Accept trust and Developer Mode prompts on the phone if needed.
2. **Install and run.** Select the **CausalBCIBench** scheme and the physical iPhone, then press **⌘R**. The shared scheme launches **Release** without LLDB. You can also open the installed app from the Home Screen. Tap a trial pill to replay that recording. Use the **LA-3** menu to switch between LA-3, unconstrained live decoding, and the offline comparison. The raster shows recorded TX activity from four physical arrays.
3. **Measure latency.** Open **Benchmark** using the gauge at the top right. Leave **CPU + GPU** selected for the default run. Tap **Run Live Benchmark** for real-time playback of all 12 trials through three policies (about 12 minutes plus warmup), or **Unpaced Compute Sweep** for the same predictions without playback or display waits. Select a different compute mode to repeat. The landing-screen demo reuses its models across trials. Each benchmark starts with a fresh engine.
4. **Retrieve the report.** In the benchmark sheet, tap **Share saved JSON**, or copy it over USB with the command below. Replace `DEVICE_ID` with the identifier from `xcrun devicectl list devices`. The app atomically updates this file after each trial-policy replay. An interrupted run has `completed: false`. Copy the report before starting the next compute mode to retain both measurements.

   ```sh
   xcrun devicectl device copy from --device DEVICE_ID \
     --domain-type appDataContainer --domain-identifier org.bitexperiments.CausalBCIBench \
     --source Documents/iphone_live_latency_report.json \
     --destination ./iphone_live_latency_report.json
   ```

## Reading the measurements

Each live policy receives 16 neural bins every 320 ms, with a shorter last interval and 24 synthetic silence bins for the terminal flush. LA-3 commits words after three agreeing hypotheses. Unconstrained decoding may revise its entire draft. The historical whole-sentence comparator processes the recording once at the end. The benchmark releases the causal encoder before loading the offline encoder.

| Report field | Interpretation |
| --- | --- |
| `first_display_any_latency_ms` | First aligned display, including a rough substitution. Partial alignment considers words whose neural onset has passed. |
| `first_correct_display_latency_ms` | First chunk with the exact aligned target word, even if a later draft erases it. |
| `stabilized_correct_latency_ms` | When a final-correct word last stabilized, including compute. A changed suffix restarts the stabilization clock. |
| `offline_all_words_latency_ms` | Time until the sentence is ready for every reference word. The two `offline_matched_to_…` distributions use precisely the final-correct word positions of each live policy. |
| `completion_ms`, `backlog_completion_ms` | Arrival plus measured compute, and sequential completion after accounting for unfinished work from preceding chunks. Word latencies subtract the aligned word end. |
| `observed_first_ms`, `observed_correct_ms` | Paced playback only. Includes scheduling and the time to the next display-refresh callback. Skipped, cancelled or timed-out callbacks yield no observation. |

Each percentile includes its sample count. Chunk logs include the encoder bucket, encoder and decoder times, token-step times, tokens and text. Summaries include the number of chunks over 320 ms, maximum overrun, and maximum wakeup jitter for actual sleeps. `pacing_mode` distinguishes `real_time_paced` from `unpaced_compute`. Unpaced word latencies use the recording's arrival clock and measured compute.

`compute_units_allowed` records the user's selection. On iOS 17.4+ the optional `compute_plan_estimate` counts operations by the preferred device in Core ML's static plan. `model_warmup_ms` and chunk times are measurements. Reports also identify the checkpoint and model payloads, device, OS, build, debugger, thermal state, Low Power Mode, battery and any interruption of foreground playback. Memory uses decimal MB. `run_peak_phys_footprint_mb` is the largest current footprint sampled in this run. `process_peak_phys_footprint_mb` is the process-lifetime kernel peak.

## Corpus and verification

The 12 historical T15 validation recordings span 12 sessions and 92 words. The four original showcases are followed by one short and one long recording (threshold 1,024 bins) from each of four day bands. Trial 4 is retained for the onset regression. The fixed sample was selected to cover the 1,520-bin bucket and match historical LA-3 WER. Its 9/92 edits give 9.78% WER versus 10.01% across the 535 historical trials. Use the full cohort for accuracy estimates.

The source recordings, external attention caches and lexical table use FP16. The decoder transformer layers use FP32 to preserve greedy-token parity across compute modes. Both existing encoders are unchanged. The original all-FP16 decoder remains in `.inputs/original_fp16/` for comparison.

From the repository root, run the independent PyTorch and Mac Core ML verification with the project environment. `--bundle-only` regenerates the historical recordings and reference hypotheses without converting models. The kit's `.inputs/` directory supplies the matching historical comparator and word alignment.

```sh
~/envs/bit-mac/bin/python scripts/export_causal_coreml.py --val-only --verify-existing
```

To reproduce the headless Swift measurement, run the following from this kit's directory. The verifier uses the app engine and report writer, checks every intermediate on-disk snapshot, and compares every chunk against PyTorch tokens and text.

```sh
work=$(mktemp -d)
mkdir "$work/Replay.bundle"
for package in Resources/*.mlpackage; do
  xcrun coremlcompiler compile "$package" "$work/Replay.bundle"
done
cp -R Resources/Spikes Resources/*.json "$work/Replay.bundle/"
Verification/build.sh
for mode in 'CPU + GPU' 'CPU Only' 'All'; do
  caffeinate -i Verification/build/Replay --val-only "$work/Replay.bundle" "$mode" "$work/$mode.json"
done
```

The three Swift reports contain the measured Mac timings. The numerical export check records future-perturbation differences, encoder comparisons and PyTorch parity. [CPU + GPU](mac_swift_replay.json) · [CPU Only](mac_swift_replay_cpu_only.json) · [All](mac_swift_replay_all.json) · [Numerical verification](mac_verification.json) · [iOS build record](build_verification.txt)
