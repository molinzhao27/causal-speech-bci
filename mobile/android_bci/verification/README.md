# Android validation tools

Use the [Galaxy Tab bring-up guide](../TABLET_BRINGUP.md) for the automated APK, instrumentation, precision, battery and thermal checks. The single-backend verifier below also accepts `--threads 4`, `--fp16-activations`, `--coopmat` and `--force-virtual-subgroup16`. GPU options apply only to Vulkan cases.

Run from the repository root with the project Python environment. Keep `--val-only` on all export and replay commands. Corpus and pack files stay local. Use a fresh destination for each run.

## Synthetic parity

```sh
verify=mobile/android_bci/verification
python "$verify/make_android_fixtures.py" --val-only --out /tmp/bci-fixtures
python "$verify/verify_android_parity.py" --val-only --fixtures /tmp/bci-fixtures \
    --backend cpu --self-test --out /tmp/bci-cpu
python "$verify/verify_android_parity.py" --val-only --fixtures /tmp/bci-fixtures \
    --check-reports /tmp/bci-cpu --backend cpu --out /tmp/bci-recheck.json
```

The [workspace release build](../README.md#build-and-test) produces the default host executable, `target/release/bci_replay_rs`. Pass `--replay PATH` to override it.

The default suite includes 44 cases. SIRLOIN checks Greedy, Beam-3, Beam-8, ConfLA-3 and Pass-2 when available. The CPU fast-int8 runs cover both speech pipelines. Studio includes a CPU closed-gate replay, a paired trace and per-arrival comparisons of holds, stability, wake events, window rollovers, refreshes and CTC score bits. Qwen comparisons check packed PyTorch and BF16 scores for tokens and whole candidates across trie and flat decoding. Use `--with-timing` for additional unpaced and paced runs. Those runs disable future perturbations and ILME probes. Dedicated parity runs retain the probes.

Set `BCI_REPLAY` to test a specific local executable with `python -m pytest tests/test_android_bci_exporters.py mobile/android_bci/verification/test_tablet_bringup.py`. Without it the test looks for `bci_replay_rs` in `target/release` and then `target/debug` under `mobile/android_bci`. It skips the native run if neither binary exists.

Regenerate older fixtures before measuring parity. The SIRLOIN checkpoint reference initializes the incremental prefix before folding LoRA and rounds the seeds to FP16 before cache compression. The FETTUCCINE reference preserves the channel-first convolution and GELU layouts. These details can affect near-tie scores even when pack bytes are identical.

## Fitted daily adapters

The recalibration option below preserves the ordinary outputs in `$RESULTS` and saves one dictionary per fitted arm, budget, seed and validation day in `$DAILY`. Set the paths to your local HDF5, training run and empty output directories. Use a checkpoint with earlier-block calibration data on held-out days.

```sh
python scripts/eval_fettuccine_recal.py --val-only --cache "$CACHE" --checkpoint "$RUN/BEST.pt" \
    --out "$RESULTS" --save-android-adapters-dir "$DAILY" --regimes supervised \
    --conditions ortho4x128 shift_scale_ortho4x128 affine so512 latent_so --seeds 42 --budgets 5
python "$verify/export_fettuccine_pack.py" --val-only --checkpoint-dir "$RUN" \
    --quant w8 --out "$BASE_PACK" --verify
python "$verify/export_fettuccine_pack.py" --val-only --checkpoint-dir "$RUN" \
    --adapter "$DAILY/ortho4x128/k5/s42/day$DAY.pt" --quant w8 --out "$FITTED_PACK" --verify
```

Choose an exported day number for `DAY`. Import the base and fitted packs separately. The daily dictionary contains `split`, `checkpoint_sha256`, `val_index_sha256`, `day_id`, `condition`, `pre_adapter` and `latent_adapter`. Both adapter states include their buffers. The recalibration writer handles input and latent arms only. Finetuned, previous-session and LoRA conditions require a full `model_state_dict` in place of those two states. The exporter checks the exact keys and validates the staged pack before publishing it.

## Real validation and reporting

Pass `--sirloin PACK` or `--fettuccine PACK` with `--corpus CORPUS.json` and `--checkpoint-dir RUN` to generate an independent reference. Include `--adapter FILE` for a fitted FETTUCCINE pack. An existing independently generated `--golden FILE` can replace the checkpoint. Reconstructing the speech reference from pack weights requires explicit `--allow-pack-self-reference`. The resulting summary labels the reference `pack_self_reference`. This checks the runtime against its exported weights and cannot establish faithful export from a checkpoint.

Add `--require-full-validation` to require these complete cohorts. Synthetic, unknown and partial cohorts fail.

| Pipeline | Required coverage |
| --- | --- |
| SIRLOIN and FETTUCCINE | 713 T15 or 440 T12 validation trials. FETTUCCINE also requires a trial over 1,500 bins. |
| Qwen3.5 | All 713 pinned T15 N-best trial mappings and every distinct candidate. Use `--corpus soup3_nbest_b16_val.json` with the matching iPhone BF16 `--golden`. |
| Studio | All 771 clips, 51 controls, 42,286 arrivals, and both paired search traces totaling 1,076 arrivals. Supply `--studio-pack`, `--studio-qwen35` and the independent `--golden` alongside `--sirloin`. |

Each summary includes the full-validation flag, reference source, replay executable SHA-256 and pack manifest SHA-256. Each manifest binds the checked weight and sidecar files. Keep the per-case `provenance.json` files with their reports for offline verification.

For a tablet run, [build the arm64 CLI](../README.md#android-arm64) and use `bash "$verify/run_on_tablet.sh" --val-only --fixtures /tmp/bci-fixtures --backend vulkan --serial "$SERIAL" --out "$REPORTS"`. The wrapper and verifier with `--adb-serial` default to `target/aarch64-linux-android/release/bci_replay_rs`. Pass `--replay PATH` for a different Android executable. The wrapper wakes the screen, restores the original timeout on exit and filters serial fields from the captured device properties. Its self-test and timed runs use a private staging directory. Use the Android app for unplugged 5- or 30-minute power measurements.
