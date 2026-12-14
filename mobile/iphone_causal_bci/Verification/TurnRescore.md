# Turn-end rescoring

Only a completed EOS or quiet-tail hold can request a second decision. Studio sends the new scorer the current encoder cross-attention cache and the live words. The scorer has no recording handle, reference, future arrival, partner cue or clip boundary. A length-limit rollover keeps the previous words and continues with the existing short replay. If a later endpoint triggers scoring, only its last window can change.

The toggle starts off. Discovery reads a small header and file sizes. Selecting a different pack while off only changes that selection. Upon activation the inference actor opens the chosen pack, prepares a separate beam and computes one 64-bin zero-input encoding using the earliest training-day transform. Turning the toggle off releases the language model, the saved silence KV, the extra decoder KV and the indirect program.

A denied background command leaves the cursor unchanged. Resume restores only the already published prefix from the last release. If the optional scorer fails for another reason during a release, Studio keeps the live words, labels the affected bubble and unloads the scorer. The rest of the take can continue.

## Scoring

The live decoder stays Greedy or Beam-3. The endpoint search starts again at the Whisper prompt and keeps the best 8 or 16 finished paths separately from the lexical beam. It ranks with the native full-vocabulary softmax and length exponent 0.2. A second normalizer gives the actual path score over allowed IDs through EOS. It excludes the ordinary suppress list and, on the first step, the begin-suppress list below EOS. Scores include EOS, exclude the prompt, and have no length penalty. The beam uses one GPU submission. The teacher uses one more, packing shared prefixes into a causal tree.

For each normalized string, sum the acoustic probabilities of its distinct tokenizations with log-sum-exp. Use the strongest single path for the teacher score. Choose the maximum of `acoustic − γ × background + λ × LM + β × words`. Setting `mbrTemperature` to a positive number instead minimizes posterior expected word edits across the deduplicated strings.

| Base pack | Format | Beam | γ | λ | β |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B | spokenPrompt | 8 | 0.15 | 0.60 | 3 |
| Qwen3.5-2B | sentPeriod | 16 | 0.22 | 0.60 | −1 |

`App/TurnRescorer.swift` owns the interface. The Mac and iOS build scripts enable `QWEN35_METAL` when the Qwen35 engine sources are present. A speech-only checkout can still build and run the lookup verifier. No test lookup or validation score table is part of the app.

## Reproduce on Mac

Use a matching soup3 Metal export in `.inputs/CausalV2d` and the T15 validation conversation pack in `Resources/Conversation`. Keep outputs under `Verification/build`. Captures include validation text, projected features and logits. The two reference files in `$CACHE` must be the pinned `soup3_nbest_b16_val.json` and `soup3_bg_logp.json`. Run from the iPhone kit. On a shared Mac, serialize each GPU or Xcode command through the local queue.

```bash
run_mac_gpu() {
  local submission job rc=0
  submission=$(gq submit --on mac --project bit --name turn-check --gpu --cwd "$PWD" -- "$@") || return
  job=$(printf '%s\n' "$submission" | grep -Eo 'mac:[0-9]+' | head -1)
  [[ -n "$job" ]] || return 1
  gq wait "$job" || rc=$?
  gq log "$job"
  return "$rc"
}
D=Verification/build
run_mac_gpu Verification/build.sh
"$D/ConversationComposerTests" --val-only Resources
"$D/TurnRescoreTests" --val-only
run_mac_gpu "$D/ConversationMetalTests" --val-only --ctc-gated
run_mac_gpu "$D/TurnRescoreTests" --val-only --cache "$CACHE" --capture "$D/turn" \
  --iterations 40 --export-kv --export-logits
python Verification/turn_rescore_parity.py --val-only --cache "$CACHE" --capture "$D/turn" --matched --trace
Verification/check_public_apis.sh "$D"/{Replay,ConversationComposerTests,ConversationMetalTests,TurnRescoreTests}
run_mac_gpu Verification/build_metal_ios.sh
```

Each trial and width gets one untimed pass. The benchmark times the full search with token backtracking, then the teacher on all 8 or 16 paths. GPU timings come from the command buffers. The six offline controls are trials 231, 9, 430, 303, 94 and 712 with the archived 24-bin flush. The separate live trial 231 run ends at the autonomous quiet tail. Only the offline controls receive a flush.

The endpoint decoder has its own short FP32 self-attention cache. It reads the same packed Q8 source pages as the live decoder. For the silence teacher, a compact tree shares each prefix and every row attends only to its ancestors. Long, disjoint paths can require several trees inside the same submission.

The parity script reports agreement with the original unquantized checkpoint on matching token paths. It also teacher-forces the archived paths even when the packed beam differs. `--matched` independently unpacks the deployed W8 matrices into Hugging Face Whisper and gives Python `ProjectedDecoder` the same cross KV. The maximum permitted error is 0.0002 nats per complete path. `--trace` rebuilds the ordered beam, stopping bound and both allowed-vocabulary sums on identical logits from a separate untimed pass. This isolates probability normalization from quantization and matrix arithmetic, with a 0.0001-nat limit. The `live_` rows use the actual quiet-tail endpoint of trial 231. The archived scores come from a different source window and are compared only on the offline controls.

Add `--checkpoint "$SOUP3_RUN"` to the matched comparison to attribute changes on the same 144 archived paths. This CPU control reads the original `FINAL_EMA.pt` and the six prepared FP16 recordings in the phone pack. `fp_replay` compares full-precision CPU replay with the archive. `source_delta` changes only the cross KV to the app’s W8 encoder and Q8 cache. `decoder_delta` then changes to the app’s packed decoder and Metal arithmetic. The absolute differences need not add because their signs can differ.

The future control replays 1,013 identical observed bins twice. Both the unobserved suffix and the previous take’s cached tail change between passes. It requires bitwise equal paths and scores at widths 8 and 16.

## Validate both language models

Use `$REF08` and `$REF2` for the validation-only PyTorch BF16 reference directories produced by `Verification/qwen35_reference.py`. Each contains `candidates.json` and the model's score file. The live replay can propose alternatives missing from the archive. The helper scores just those alternatives with the locally cached model and writes a separate table. If working before the engine merge, put the sibling reference script's directory on `PYTHONPATH` for this helper.

```bash
run_mac_gpu python Verification/turn_rescore_lookup.py --val-only --capture "$D/turn" \
  --reference "$REF08" --beam 8 --out "$D/lm08"
run_mac_gpu python Verification/turn_rescore_lookup.py --val-only --capture "$D/turn" \
  --reference "$REF2" --beam 16 --out "$D/lm2"
for lookup in "$D/lm08" "$D/lm2"; do
  run_mac_gpu "$D/TurnRescoreTests" --val-only --cache "$CACHE" --lookup "$lookup" --replay
done
run_mac_gpu "$D/TurnRescoreTests" --val-only --pack .inputs/Qwen35 --replay
```

The last command needs the actual engine and a staged pack. The mock requires a finite score for every proposed string and the correct format. It cannot fall back to a reference or a default probability. Both “also depletion” and “ozone depletion” are already in the original 9,537-string lookup for each model.

Both replays compare all live arrivals with the toggle off and on, including the exact CTC score bits. To also compare a previous build on the same hardware and SDK, pass `--expect-live` with its SHA-256 digest. The five takes are the four presets and trial 231 followed by 500 bins of same-day rest. The extra rest lets the recovery test advance past a release. After an unload, the test reactivates the scorer and also steps through trial 231 alone, including the final 11-bin packet. Neither run uses a forced release.

The archive check evaluates the fixed app settings and the historical opposite-fold settings separately. The 0.8B settings were the same on both folds. The 2B benchmark used γ = 0.15 when evaluating A and 0.30 when evaluating B. The fixed 0.22 result is a retrospective measurement on the same validation cohort. It does not establish accuracy on unseen recordings.

| Archived Whisper and BF16 LM on 713 trials | Fixed MAP edits | Opposite-fold MAP edits | Opposite-fold MBR edits |
| --- | ---: | ---: | ---: |
| 0.8B, beam 8 | 199 | 199 (4.26%) | 216 |
| 2B, beam 16 | 178 | 185 (3.96%) | 189 |

Each column uses the same 4,675 reference words. These archive checks isolate the scoring rule. Deployed weights and the autonomous Studio gate are evaluated separately.

## Full cued validation control

To measure packed-model effects, capture both beam widths on the 713 flushed validation recordings. The runner records one wall-clock and GPU sample per trial and width, excluding the switch between widths. It separately compares every beam path against the Metal teacher using that trial’s arrived cross KV. The allowed difference is 0.001 nats per path. The final command sends the captured, deduplicated beam to the real engine and uses the app’s fixed MAP settings. Repeat it with either pack. The archived references enter only the evaluation of the completed transcripts.

```bash
run_mac_gpu "$D/TurnRescoreTests" --val-only --cache "$CACHE" --capture "$D/cohort" --all-cued
python Verification/turn_rescore_parity.py --val-only --cache "$CACHE" --capture "$D/cohort"
run_mac_gpu "$D/TurnRescoreTests" --val-only --cache "$CACHE" --score-cued "$D/cohort" --pack .inputs/Qwen35
```

These cued measurements use prepared validation inputs, the known trial boundary and a 24-bin flush subject to model capacity. The separate Studio replay tests autonomous releases without the flush.

## Studio replay on the committed long-hold gate

The independent baseline is `9a70bca` with soup3 W8/Q8, Fixed 0.35 and Long pause hold. Both Greedy and Beam-3 were tested with the 0.8B and 2B W4 packs and with both lookup tables. With either scorer, all 1,076 live arrivals were bit-identical to the baseline across the four presets and trial 231 with a trailing rest. That includes the wake score bits, words, hold counts and endpoint positions. The SHA-256 of the live trace is `f8bcef5ddd5df061218efda70fe91461d4c21fc732fb1b226c6b61291f5390eb`. Both search modes released five preset turns with 0 errors in 25 words.

Solo trial 231 uses exactly 1,947 observed bins. At the quiet endpoint in the final 11-bin packet the live words end in “the also depletion”. Both packs released “are you talking about the acid rain situation or the ozone depletion” (0/12 errors, down from 1/12). When following the clip with same-day rest, the next full arrival instead ends at bin 1,952. No trial boundary signal is sent to the inference actor.

The two strongest Whisper alternatives on the solo trial each had one tokenization. Both LM scores came from the original BF16 lookup. On the full set of live takes the lookup helper added 14 previously unseen strings for 0.8B and 30 for 2B. The final columns include the 12-word term.

| Solo ending | Whisper | Silence | 0.8B LM | 0.8B score | 2B LM | 2B score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| also depletion | −4.321447 | −93.961045 | −68.892189 | 4.437396 | −73.948502 | −40.019118 |
| ozone depletion | −5.103838 | −92.611561 | −52.631298 | 13.209118 | −55.977699 | −30.315914 |

At bin 1,952, comparing the same W8 weights and arrived KV against Python gave maximum absolute differences of 0.0000360 nats for the acoustic scores and 0.0000930 for the background across all 24 paths. The cued trial 231 control, with a flush, shared 8/8 and 15/16 token paths with the unquantized archive.

These are the two leading paths for **cued** trial 231. Both widths gave the same values on these paths. The Python W8 column uses the packed decoder and the same observed Q8 cross KV. All entries are log probabilities in nats, including EOS.

| Ending | Score | FP archive | Python W8 | Metal W8 |
| --- | --- | ---: | ---: | ---: |
| also depletion | Acoustic | −4.558892 | −4.361886 | −4.361869 |
| ozone depletion | Acoustic | −4.653001 | −4.775347 | −4.775343 |
| also depletion | Silence | −94.613953 | −93.961060 | −93.961045 |
| ozone depletion | Silence | −93.066177 | −92.611588 | −92.611561 |

The silence cross-attention cache occupied 2,433,184 bytes. Switching off released the LM, search owner, beam buffer, silence cache and its first page, checked using weak references. Metal’s device-wide allocation reading went from 279,986,176 bytes before enabling to 280,248,320 bytes after disabling in both W4 runs. The residual difference was 256 KiB, also seen with both weightless lookups.

To check the UI with the 0.8B pack, launch the Release app on an iPhone 17 Pro Max simulator with iOS 26.4. Keep cues hidden, search for `val-231`, tap **Solo** and open **…**. Confirm that **Turn-End LM Rescore** starts off and shows the model and 473.9 MB. Enable it, play the trial and open **Replay diagnostics**. Check for a quiet release, one revised turn, live WER 1/12, released WER 0/12 and the separate timing rows. Return to the composer to switch it off. Simulator times are unsuitable for device performance estimates.

## Measured validation results on Apple M5 Pro

We recorded one sample per cued trial at each width. Times are p50 / p95 wall milliseconds, including CPU token backtracking and the synchronization at each stage. The total is measured per trial before computing percentiles. It excludes Qwen, warmup, the initial speech encoding and any wait for a quiet endpoint.

| Beam | Whisper search | 64-bin ILME, all paths | Combined | Within 25 ms |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 12.492 / 18.998 | 3.053 / 3.735 | 15.366 / 22.340 | 703/713 |
| 16 | 16.215 / 23.795 | 3.699 / 5.749 | 20.339 / 29.140 | 591/713 |

After merging alternate tokenizations the median number of paths was 7 at beam 8 and 13 at beam 16. The corresponding silence timings were 2.465 / 3.683 and 3.526 / 5.464 ms. Including search, the deduplicated paths took 15.231 / 22.173 ms and 19.784 / 28.600 ms. No physical iPhone timings were collected for this change.

All 17,112 acoustic paths were checked with the Metal teacher. The largest difference was 0.0000401 nats. For the 144 paths with independent matched-weight Python controls, maximum absolute differences were 0.0000373 nats for search and 0.0000930 for ILME. On the same logits the maxima were 0.0000267 and 0.0000074. The full-precision archive and the W8/Q8 pack shared 16,178/17,112 paths and 1,400/1,426 first choices. On those common paths, mean absolute differences were 0.0937 nats for Whisper and 0.2872 for ILME. Forcing all 17,112 archived paths gave means of 0.0974 and 0.2854 nats. On the six controls, changing only the source changed the acoustic scores by 0.0288 nats on average. Switching the decoder to W8 and Metal arithmetic changed them by a further 0.0988 nats on average. The packed model differs from the full-precision archive.

Repeating the six offline controls 40 times each gave 240 measurements per width. Combined search and ILME took 15.357 / 25.007 ms at beam 8 and 19.294 / 30.206 ms at beam 16. Neither beam reached the 3 ms median goal for all-path ILME on the 713 trials. Beam 16 also exceeded 25 ms at p95. The teacher submitted one command buffer on every trial, splitting into two trees within that buffer on nine beam-16 trials.

### Packed models with the fixed app settings

Both packed Whisper beams made 260 errors in 4,675 words (5.56%) before rescoring. Improved and worsened counts compare each trial’s word errors against the corresponding first path. The LM column measures only Qwen scoring, in p50 / p95 wall milliseconds.

| W4 pack | Beam | Rescored edits | WER | Improved | Worsened | LM ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8B | 8 | 222 | 4.75% | 64 | 34 | 7.846 / 14.540 |
| 2B | 16 | 190 | 4.06% | 80 | 23 | 27.081 / 52.836 |

The 713 cued trials use known end times. The [Studio validation audit](StudioAudit.md) found only 41 autonomous endpoints by the end of the 713 solo recordings with the long hold. The table cannot predict WER across autonomous releases. On the separate 12 releases from both live search modes across the presets and trial 231 with rest, the full extra pass including Qwen took 32.400 / 52.029 ms with 0.8B and 63.419 / 120.731 ms with 2B.
