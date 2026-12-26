use super::*;
use ash::vk;

use crate::support;

mod timing;

#[test]
fn transactional_stream_counters_and_fence_recovery() -> Result<()> {
    let pack = support::speech(2);
    let samples = support::spikes(16);
    let prefix = [27, 28];
    for cfg in test_modes() {
        let mut engine = VulkanSirloinBackend::open(&pack.source(), &cfg)?;
        let first = engine.manifest.prefix_sink_bins;
        engine.reset(8)?;
        for done in [0, 16] {
            let before = engine.ctx.submissions;
            engine.ctx.fault = Some((false, vk::Result::ERROR_OUT_OF_HOST_MEMORY));
            assert!(matches!(
                engine.encode_chunk(&samples[..7 * 128], 7, false),
                Err(BciError::Backend(_))
            ));
            assert_eq!(engine.ctx.submissions, before);
            assert_eq!(engine.live.source.visible, first + done);
            assert_eq!(engine.live.source.reserved, first + done);
            assert_eq!(engine.live.last, done);
            if done == 0 {
                assert!(engine.live.history.halos.is_empty());
                engine.encode_chunk(&samples, 16, false)?;
            }
        }
        let reference = engine.probe_forced(&prefix, false)?;
        engine.reset(8)?;
        engine.encode_chunk(&samples, 16, false)?;
        let retry = engine.probe_forced(&prefix, false)?;
        assert_eq!(retry.logits, reference.logits);
        assert_eq!(retry.encoder_hidden, reference.encoder_hidden);
        engine.ctx.fault = Some((true, vk::Result::ERROR_OUT_OF_HOST_MEMORY));
        assert!(matches!(
            engine.encode_chunk(&samples, 16, false),
            Err(BciError::Backend(_))
        ));
        assert_eq!(engine.live.source.visible, first + 16);
        assert!(engine.decode_live(&prefix, 1, 3, false).is_err());
        engine.reset(8)?;
        engine.encode_chunk(&samples, 16, false)?;
        assert_eq!(
            engine.probe_forced(&prefix, false)?.logits,
            reference.logits
        );
        engine.ctx.fault = Some((false, vk::Result::ERROR_DEVICE_LOST));
        assert!(matches!(
            engine.encode_chunk(&samples, 16, false),
            Err(BciError::DeviceLost(_))
        ));
        assert!(matches!(
            engine.decode_live(&prefix, 1, 3, false),
            Err(BciError::DeviceLost(_))
        ));
        assert!(matches!(engine.reset(8), Err(BciError::DeviceLost(_))));
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn teacher_projects_sixteen_nodes_per_submission() -> Result<()> {
    let pack = support::speech(2);
    let mut engine = VulkanSirloinBackend::open(&pack.source(), &RuntimeConfig::default())?;
    engine.prepare_ilme_background()?;
    // The fixture has a two-token prefix and three decoder layers, which
    // consume two submissions before vocabulary projection starts.
    for (tokens, slices) in [(14, 1), (15, 2), (30, 2), (31, 3)] {
        let before = engine.ctx.submissions;
        let scores = engine.ilme_background_logprobs(&[vec![4; tokens]])?;
        assert_eq!(engine.ctx.submissions - before, 2 + slices);
        assert!(scores[0].is_finite() && scores[0] < 0.);
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn prewarming_steady_state_slices_and_same_day_reset() -> Result<()> {
    let pack = support::speech(2);
    let x = support::spikes(64);
    let prefix = [27, 28];
    let mut reference = None;
    for steps in [1, 2, 3, 4, 0] {
        let cfg = RuntimeConfig {
            steps_per_submission: steps,
            reuse_frontend: true,
            revision_draft: true,
            ..Default::default()
        };
        let mut e = VulkanSirloinBackend::open(&pack.source(), &cfg)?;
        let warmed = e.ctx.resource_counts().0;
        e.reset(8)?;
        let mut counters = None;
        for (tick, chunk) in x.chunks(16 * 128).enumerate() {
            let before = e.ctx.submissions;
            e.encode_chunk(chunk, 16, false)?;
            assert_eq!(e.ctx.submissions - before, 1);
            let before = e.ctx.submissions;
            let out = e.decode_live(&prefix, 1, 9, true)?;
            assert_eq!(out.stop, Some(StopReason::Budget));
            assert_eq!(
                e.ctx.submissions - before,
                u64::from(9u32.div_ceil(if steps == 0 { 4 } else { steps }))
            );
            e.decode_live(&prefix, 3, 5, false)?;
            e.turn_nbest(8, 5)?;
            e.turn_nbest(16, 5)?;
            assert!(e.score_forced_tail(&prefix, &[4, 5])?.is_finite());
            let current = e.ctx.resource_counts();
            assert_eq!(current.0, warmed);
            if tick == 0 {
                let item = (out.token_ids, out.token_logprobs);
                assert_eq!(&item, reference.get_or_insert_with(|| item.clone()));
            }
            if tick >= 2 {
                assert_eq!(counters, Some(current));
            }
            counters = Some(current);
        }
        let before = e.ctx.submissions;
        let normal = e.revise_turn(&[], 64, 8, 1, 9, &[])?;
        let plain = e.ctx.submissions - before;
        assert!(plain >= 3 + 2 + 2);
        let before = e.ctx.submissions;
        let draft = e.revise_turn(&[], 64, 8, 1, 9, &normal.token_ids)?;
        assert!(e.ctx.submissions - before < plain);
        assert_eq!(normal.token_ids, draft.token_ids);
        assert_eq!(normal.token_logprobs, draft.token_logprobs);
        assert_eq!(e.ctx.resource_counts().0, warmed);
        // The earliest exported day (3) is second in the sidecar. Compare
        // the independent teacher against a second 64-zero live stream.
        let paths = vec![vec![4, 5], vec![4, 5, 6], vec![4, 5], vec![]];
        let scores = e.ilme_background_logprobs(&paths)?;
        assert_eq!(scores[0], scores[2]);
        assert_eq!(e.ctx.resource_counts().0, warmed);
        let control = e.probe_forced(&prefix, false)?;
        e.reset(8)?;
        e.set_day_affine_override(&vec![0.; 128 * 128], &vec![0.; 128])?;
        e.reset(8)?;
        for chunk in x.chunks(16 * 128) {
            e.encode_chunk(chunk, 16, false)?;
        }
        assert_eq!(e.probe_forced(&prefix, false)?.logits, control.logits);
        e.reset(3)?;
        for _ in 0..4 {
            e.encode_chunk(&vec![0.; 16 * 128], 16, false)?;
        }
        let source = e.silence.as_ref().unwrap();
        let want = e.whisper.forced(&mut e.ctx, source, &prefix)?;
        assert_eq!(e.probe_forced(&prefix, false)?.logits, want);
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn immediate_wait_or_eos_disarms_the_rest_of_the_slice() -> Result<()> {
    let pack = support::speech(2);
    let m = "bundle_manifest.json";
    let mut manifest = pack::json(&std::fs::read(pack.0.join(m))?)?;
    let mut bytes = std::fs::read(pack.0.join("metal_weights.bin"))?;
    let vocab = &manifest["metal"]["tensors"]["vocab"];
    let bias =
        (vocab["offset"].as_u64().unwrap() + vocab["bytes"].as_u64().unwrap()) as usize - 2 * 32;
    for (token, logit) in [(26, 21.), (29, 27.)] {
        let at = bias + 2 * token;
        bytes[at..at + 2].copy_from_slice(&f16::from_f32(logit).to_le_bytes());
    }
    manifest["metal"]["weight_sha256"] = pack.write("metal_weights.bin", &bytes).into();
    pack.write(m, manifest.to_string().as_bytes());
    for mut cfg in test_modes() {
        cfg.reuse_frontend = true;
        cfg.revision_draft = true;
        let mut e = VulkanSirloinBackend::open(&pack.source(), &cfg)?;
        e.reset(8)?;
        e.encode_chunk(&support::spikes(16), 16, false)?;
        let prefix = [27, 28];
        for beam in [1, 3, 8] {
            for final_arrival in [false, true, false] {
                let before = e.ctx.submissions;
                let result = e.decode_live(&prefix, beam, 96, final_arrival)?;
                assert_eq!(e.ctx.submissions - before, 1);
                assert_eq!(
                    result.stop,
                    Some(if final_arrival {
                        StopReason::Eos
                    } else {
                        StopReason::Wait
                    })
                );
                assert!(result.token_ids.is_empty() && result.token_logprobs.is_empty());
                let drafted =
                    e.decode_live_with_draft(&prefix, beam, 96, final_arrival, &[4; 15])?;
                same_decode(&result, &drafted);
                assert_eq!(e.ctx.submissions - before, 2);
            }
        }
        let committed = e.decode_live(&[27, 28, 5, 6], 1, 96, false)?;
        assert_eq!(committed.stop, Some(StopReason::Wait));
        assert_eq!(committed.token_ids, [5, 6]);
        assert_eq!(committed.token_logprobs, [0.; 2]);
        assert!(e.score_forced_tail(&prefix, &[])?.abs() < 0.005);
        let revision = e.revise_turn(&[], 16, 8, 1, 96, &[4; 15])?;
        assert_eq!(revision.stop, Some(StopReason::Eos));
        assert!(revision.token_ids.is_empty());
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn gate_only_matches_continuous_ctc_across_multiple_fifo_wraps() -> Result<()> {
    let pack = support::speech(2);
    let m = "bundle_manifest.json";
    let mut manifest = pack::json(&std::fs::read(pack.0.join(m))?)?;
    let samples = support::spikes(229);
    for tap in ["adapter", "encoder"] {
        manifest["metal"]["ctc_tap"] = tap.into();
        pack.write(m, manifest.to_string().as_bytes());
        for cfg in test_modes() {
            let mut engine = VulkanSirloinBackend::open(&pack.source(), &cfg)?;
            engine.reset(8)?;
            let mut controls = Vec::new();
            for chunk in samples.chunks(16 * 128) {
                let n = (chunk.len() / 128) as u32;
                controls.push(engine.encode_chunk(chunk, n, false)?.ctc_nonblank_prob_fp32);
            }
            let extended = engine.probe_forced(&[27, 28], false)?;
            assert_eq!(engine.live.source.visible, 4 + 229);
            assert_eq!(engine.live.source.reserved, 4 + 240);
            engine.reset(8)?;
            for (chunk, expected) in samples.chunks(16 * 128).zip(controls) {
                let n = (chunk.len() / 128) as u32;
                let out = engine.encode_chunk_gate_only(chunk, n, false)?;
                assert_eq!(out.ctc_nonblank_prob_fp32, expected);
            }
            assert!(engine.probe_forced(&[27, 28], false).is_err());
            assert!(engine.can_defer_gate_encode());
            let before = engine.ctx.submissions;
            assert!(engine.finish_gate_encode()? >= 0.);
            assert_eq!(engine.finish_gate_encode()?, 0.);
            assert_eq!(engine.ctx.submissions, before + 1);
            let resumed = engine.probe_forced(&[27, 28], false)?;
            same_floats(&extended.encoder_hidden, &resumed.encoder_hidden);
            same_floats(&extended.logits, &resumed.logits);
            engine.reset(8)?;
            for chunk in samples.chunks(16 * 128) {
                engine.encode_chunk(chunk, (chunk.len() / 128) as u32, false)?;
            }
            let replay = engine.probe_forced(&[27, 28], false)?;
            assert_eq!(extended.encoder_hidden, replay.encoder_hidden);
            assert_eq!(extended.logits, replay.logits);
        }
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

fn same_floats(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "float {i}: {a} vs {b}");
    }
}
fn same_decode(a: &DecodeOutput, b: &DecodeOutput) {
    assert_eq!(a.stop, b.stop);
    assert_eq!(a.token_ids, b.token_ids);
    assert_eq!(a.text, b.text);
    assert_eq!(a.gate_open, b.gate_open);
    assert_eq!(a.mean_logprob.to_bits(), b.mean_logprob.to_bits());
    same_floats(&a.token_logprobs, &b.token_logprobs);
}

fn packed(e: &mut VulkanSirloinBackend) -> Result<[Vec<u32>; 2]> {
    let n = e.live.source.visible;
    Ok([
        e.live.encoder.packed_rows(&mut e.ctx, n)?,
        e.live.source.kv.packed_rows(&mut e.ctx, n)?,
    ])
}

#[test]
fn deferred_wake_preserves_packed_rings_partial_quanta_and_continuation() -> Result<()> {
    let pack = support::speech(2);
    let file = "bundle_manifest.json";
    let mut manifest = pack::json(&std::fs::read(pack.0.join(file))?)?;
    let samples = support::spikes(160);
    let prompt = [27, 28, 4];
    for tap in ["adapter", "encoder"] {
        manifest["metal"]["ctc_tap"] = tap.into();
        pack.write(file, manifest.to_string().as_bytes());
        for mode in [
            KvCacheMode::Fp16,
            KvCacheMode::Q8_0,
            KvCacheMode::Q11_0,
            KvCacheMode::Q8CrossBlocks,
        ] {
            let cfg = RuntimeConfig {
                kv_cache_override: Some(mode),
                reuse_frontend: true,
                ..Default::default()
            };
            let mut e = VulkanSirloinBackend::open(&pack.source(), &cfg)?;
            for count in [3, 35, 64, 144] {
                let run = |e: &mut VulkanSirloinBackend, gate, batch| -> Result<_> {
                    e.reset(8)?;
                    assert_eq!(e.finish_gate_encode()?, 0.);
                    let mut ctc = vec![];
                    let mut winners = vec![];
                    let before = e.ctx.submissions;
                    let step = if batch { count } else { 16 };
                    for x in samples[..count * 128].chunks(step * 128) {
                        let n = (x.len() / 128) as u32;
                        let enc = if gate {
                            e.encode_chunk_gate_only(x, n, false)?
                        } else {
                            e.encode_chunk(x, n, false)?
                        };
                        for (blank, nonblank) in enc
                            .ctc_blank_prob_fp16
                            .into_iter()
                            .zip(enc.ctc_nonblank_prob_fp32)
                        {
                            ctc.extend([blank, nonblank]);
                        }
                        winners.extend_from_slice(e.ctc_blank_winners());
                    }
                    assert_eq!(e.ctx.submissions - before, count.div_ceil(step) as u64);
                    assert!(e
                        .encode_chunk_gate_only(&samples[..32 * 128], 32, false)
                        .is_err());
                    let before = e.ctx.submissions;
                    if gate {
                        assert!(e.decode_live(&prompt, 1, 2, false).is_err());
                        e.finish_gate_encode()?;
                        assert_eq!(e.ctx.submissions, before + 1);
                    }
                    let kv = packed(e)?;
                    let p = e.probe_forced(&prompt, false)?;
                    let out = e.decode_live(&prompt, 3, 6, false)?;
                    if count == 64 {
                        e.revise_turn(&[], 64, 8, 1, 4, &[])?;
                        ctc.extend(e.probe_forced(&prompt, true)?.logits);
                    }
                    if count % 16 == 0 {
                        e.encode_chunk(&samples[count * 128..(count + 16) * 128], 16, false)?;
                        ctc.extend(e.probe_forced(&prompt, false)?.logits);
                    }
                    Ok((kv, p, out, ctc, winners))
                };
                let a = run(&mut e, false, false)?;
                for batch in [false, true] {
                    let b = run(&mut e, true, batch)?;
                    assert!(
                        a.0 == b.0,
                        "packed KV mismatch for {tap}, {mode:?}, {count}, batch={batch}"
                    );
                    same_floats(&a.1.logits, &b.1.logits);
                    same_floats(&a.1.encoder_hidden, &b.1.encoder_hidden);
                    same_decode(&a.2, &b.2);
                    same_floats(&a.3, &b.3);
                    assert_eq!(a.4, b.4);
                }
            }
        }
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn deferred_gate_failure_retries_only_before_submission() -> Result<()> {
    let pack = support::speech(2);
    let mut e = VulkanSirloinBackend::open(&pack.source(), &RuntimeConfig::default())?;
    let x = support::spikes(16);
    e.reset(8)?;
    let over = support::spikes(145);
    assert!(e.encode_chunk_gate_only(&over, 145, false).is_err());
    assert!(e.encode_chunk(&over[..144 * 128], 144, false).is_err());
    e.encode_chunk_gate_only(&x, 16, false)?;
    e.ctx.fault = Some((false, vk::Result::ERROR_OUT_OF_HOST_MEMORY));
    assert!(e.finish_gate_encode().is_err());
    assert_eq!(e.live.deferred, 16);
    e.finish_gate_encode()?;
    e.encode_chunk_gate_only(&x, 16, false)?;
    e.ctx.fault = Some((true, vk::Result::ERROR_OUT_OF_HOST_MEMORY));
    assert!(e.finish_gate_encode().is_err());
    assert!(e.finish_gate_encode().is_err());
    assert!(e.probe_forced(&[27, 28], false).is_err());
    e.reset(8)?;
    e.encode_chunk(&x, 16, false)?;
    e.probe_forced(&[27, 28], false)?;
    assert_eq!(validation_counts().0, 0);
    Ok(())
}
fn same_candidates(a: &[LiveBeamCandidate], b: &[LiveBeamCandidate]) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        same_decode(&a.hypothesis, &b.hypothesis);
        assert_eq!(a.acoustic_tail_sum.to_bits(), b.acoustic_tail_sum.to_bits());
    }
}

#[test]
fn pass_two_union_teacher_retains_both_sources_and_chunks_beam_sixteen() -> Result<()> {
    let pack = support::speech(2);
    let x = support::spikes(48);
    let prompt = [27, 28];
    let mut e = VulkanSirloinBackend::open(
        &pack.source(),
        &RuntimeConfig {
            reuse_frontend: true,
            ..Default::default()
        },
    )?;
    e.reset(8)?;
    assert!(e.score_live_paths(&[vec![4]]).is_err());
    for chunk in x.chunks(16 * 128) {
        e.encode_chunk(chunk, 16, false)?;
    }
    let causal = e.probe_forced(&prompt, false)?;
    assert!(e.score_revision_paths(&[vec![4]]).is_err());
    assert!(e.turn_nbest_revision(&[], 48, 8, 5, 6).is_err());
    assert!(e.turn_nbest_revision(&[], 48, 3, 8, 6).is_err());
    assert!(e.turn_nbest_revision(&[], 49, 8, 8, 6).is_err());
    for beam in [8, 16] {
        let live = e.turn_nbest(beam, 6)?;
        let fresh = e.turn_nbest_revision(&x, 48, 8, beam, 6)?;
        let revision = e.probe_forced(&prompt, true)?;
        let saved = e.turn_nbest_revision(&[], 48, 8, beam, 6)?;
        let cached = e.probe_forced(&prompt, true)?;
        assert_eq!(saved.len(), beam as usize);
        assert_eq!(fresh.len(), saved.len());
        for (a, b) in fresh.iter().zip(&saved) {
            assert_eq!(a.tokens, b.tokens);
            assert_eq!(a.text, b.text);
            assert_eq!(a.raw_logprob.to_bits(), b.raw_logprob.to_bits());
        }
        same_floats(&revision.encoder_hidden, &cached.encoder_hidden);
        same_floats(&revision.logits, &cached.logits);
        let union = live
            .iter()
            .chain(&fresh)
            .map(|c| c.tokens.clone())
            .collect::<Vec<_>>();
        assert_eq!(union.len(), beam as usize * 2);
        let a = e.score_live_paths(&union)?;
        let b = e.score_revision_paths(&union)?;
        assert_eq!((a.len(), b.len()), (union.len(), union.len()));
        assert!(a.iter().zip(&b).any(|(x, y)| (x - y).abs() > 1e-6));
        for (i, path) in live.iter().enumerate() {
            assert!((a[i] - path.raw_logprob).abs() < 0.001);
        }
        for (i, path) in fresh.iter().enumerate() {
            assert!((b[i + live.len()] - path.raw_logprob).abs() < 0.001);
        }
        assert_eq!(a, e.score_live_paths(&union)?);
        assert_eq!(b, e.score_revision_paths(&union)?);
        assert!(e.score_live_paths(&[vec![1]]).is_err());
        assert!(e.score_revision_paths(&[vec![-1]]).is_err());
        same_floats(&causal.logits, &e.probe_forced(&prompt, false)?.logits);
    }
    e.encode_chunk(&x[..16 * 128], 16, false)?;
    assert!(e.score_revision_paths(&[vec![4]]).is_err());
    e.discard_turn()?;
    assert!(e.score_live_paths(&[vec![4]]).is_err());
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn wider_live_beams_preserve_winners_and_rank_all_stopped_paths() -> Result<()> {
    let pack = support::speech(2);
    let samples = support::spikes(16);
    let prompt = [27, 28, 6, 8];
    let mut e = VulkanSirloinBackend::open(&pack.source(), &RuntimeConfig::default())?;
    e.reset(8)?;
    e.encode_chunk(&samples, 16, false)?;
    for beam in [3, 5, 8] {
        for end in [false, true] {
            e.set_capture_live_nbest(false);
            let winner = e.decode_live(&prompt, beam, 7, end)?;
            assert!(e.last_live_candidates().is_empty());
            let greedy = e.decode_live(&prompt, 1, 7, end)?;
            e.set_capture_live_nbest(true);
            let captured = e.decode_live(&prompt, beam, 7, end)?;
            same_decode(&winner, &captured);
            let paths = e.last_live_candidates();
            e.set_capture_live_nbest(false);
            assert!(e.last_live_candidates().is_empty());
            same_decode(&greedy, &e.decode_live(&prompt, 1, 7, end)?);
            e.set_capture_live_nbest(true);
            assert_eq!(paths.len(), beam as usize);
            let mut previous = f64::INFINITY;
            for path in &paths {
                let h = &path.hypothesis;
                assert_eq!(&h.token_ids[..2], &prompt[2..]);
                assert_eq!(&h.token_logprobs[..2], &[0., 0.]);
                let stop = match h.stop {
                    Some(StopReason::Wait) if !end => 29,
                    Some(StopReason::Eos) => 26,
                    _ => panic!("unexpected terminal {:?}", h.stop),
                };
                let tail = &h.token_ids[2..];
                let probe = e.probe_forced(&[&prompt[..], tail].concat(), false)?;
                let mut total = 0.;
                for (&id, row) in tail.iter().chain([stop].iter()).zip(
                    probe
                        .logits
                        .as_chunks::<32>()
                        .0
                        .iter()
                        .skip(prompt.len() - 1),
                ) {
                    let peak = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    total += f64::from(row[id as usize] - peak)
                        - row
                            .iter()
                            .map(|&v| f64::from(v - peak).exp())
                            .sum::<f64>()
                            .ln();
                }
                assert!((total - path.acoustic_tail_sum).abs() < 1e-4);
                let rank = total / ((tail.len() + 1) as f64).powf(0.2);
                assert!(rank <= previous + 1e-5);
                previous = rank;
            }
            let drafted = e.decode_live_with_draft(&prompt, beam, 7, end, &[-1])?;
            same_decode(&winner, &drafted);
            same_candidates(&paths, &e.last_live_candidates());
            e.decode_live(&prompt, beam, 1, end)?;
            assert_eq!(e.last_live_candidates().len(), 1);
        }
    }
    e.decode_live(&prompt, 1, 3, true)?;
    assert!(e.last_live_candidates().is_empty());
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn live_draft_verifies_only_a_greedy_prefix_and_stops_at_the_first_miss() -> Result<()> {
    let pack = support::speech(2);
    let samples = support::spikes(16);
    let prompt = [27, 28, 6, 8];
    for steps in [1, 4] {
        let cfg = RuntimeConfig {
            steps_per_submission: steps,
            ..Default::default()
        };
        let mut e = VulkanSirloinBackend::open(&pack.source(), &cfg)?;
        e.reset(8)?;
        e.encode_chunk(&samples, 16, false)?;
        e.set_capture_live_nbest(true);
        let beam = e.decode_live(&prompt, 3, 7, false)?;
        let terminals = e.last_live_candidates();
        assert!(!terminals.is_empty());
        let fallback = e.decode_live_with_draft(&prompt, 3, 7, false, &[-1])?;
        same_decode(&beam, &fallback);
        same_candidates(&terminals, &e.last_live_candidates());
        let before = e.ctx.submissions;
        let plain = e.decode_live(&prompt, 1, 16, false)?;
        assert_eq!(e.ctx.submissions - before, u64::from(16 / steps));
        assert_eq!(plain.stop, Some(StopReason::Budget));
        assert!(e.last_live_candidates().is_empty());
        let mut tail = plain.token_ids[2..].to_vec();
        tail[15] = -1; // never inspect more than 15 proposals
        let before = e.ctx.submissions;
        let drafted = e.decode_live_with_draft(&prompt, 1, 16, false, &tail)?;
        assert_eq!(e.ctx.submissions - before, 1);
        same_decode(&plain, &drafted);
        for pos in [0, 3, 14] {
            let mut miss = tail.clone();
            miss[pos] = 5;
            let before = e.ctx.submissions;
            let drafted = e.decode_live_with_draft(&prompt, 1, 16, false, &miss)?;
            same_decode(&plain, &drafted);
            assert_eq!(
                e.ctx.submissions - before,
                u64::from((16 - pos as u32).div_ceil(steps))
            );
        }
        for budget in [0, 1, 2, 8, 19] {
            let normal = e.decode_live(&prompt, 1, budget, true)?;
            same_decode(
                &normal,
                &e.decode_live_with_draft(&prompt, 1, budget, true, &tail)?,
            );
        }
        assert!(e
            .decode_live_with_draft(&prompt, 1, 16, false, &[-1])
            .is_err());
        e.beam_draft = false;
        let before = e.ctx.submissions;
        same_decode(
            &plain,
            &e.decode_live_with_draft(&prompt, 1, 16, false, &[-1])?,
        );
        assert_eq!(e.ctx.submissions - before, u64::from(16 / steps));
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn chained_arrivals_save_one_fence_and_preserve_ctc_paths_and_revision() -> Result<()> {
    let pack = support::speech(2);
    let x = support::spikes(135);
    let mut long = vec![27, 28];
    long.extend([6; 18]);
    for steps in [1, 4] {
        let cfg = RuntimeConfig {
            reuse_frontend: true,
            steps_per_submission: steps,
            ..Default::default()
        };
        let mut a = VulkanSirloinBackend::open(&pack.source(), &cfg)?;
        let mut b = VulkanSirloinBackend::open(&pack.source(), &cfg)?;
        for e in [&mut a, &mut b] {
            e.reset(8)?;
            e.set_capture_live_nbest(true);
        }
        for (i, chunk) in x.chunks(16 * 128).enumerate() {
            let n = chunk.len() as u32 / 128;
            let (beam, budget, draft): (_, _, &[i32]) = match i {
                0 => (1, 16, &[4; 15]),
                1 => (3, 7, &[-1]),
                2 => (1, 10, &[4, 4, 5, 4]),
                3 => (1, 0, &[]),
                4 => (8, 3, &[]),
                5 => (1, 1, &[]),
                6 => (1, 9, &[]),
                7 => (5, 4, &[4]),
                _ => (1, 7, &[4; 6]),
            };
            let prompt = if i == 0 || i == 6 {
                &long[..]
            } else {
                &[27, 28]
            };
            let flush = i == 5;
            let before = a.ctx.submissions;
            let enc = a.encode_chunk(chunk, n, flush)?;
            let dec = a.decode_live_with_draft(prompt, beam, budget, n < 16, draft)?;
            let separate = a.ctx.submissions - before;
            let before = b.ctx.submissions;
            let (joined, out) =
                b.encode_and_decode_live(chunk, n, flush, prompt, beam, budget, n < 16, draft)?;
            assert_eq!(
                b.ctx.submissions - before,
                separate - u64::from(!flush && budget != 0)
            );
            assert!(
                joined.encode_ms > 0.
                    && out.decode_ms >= 0.
                    && joined.gpu_ms >= 0.
                    && out.gpu_ms >= 0.
            );
            same_floats(&enc.ctc_nonblank_prob_fp32, &joined.ctc_nonblank_prob_fp32);
            same_floats(&enc.ctc_blank_prob_fp16, &joined.ctc_blank_prob_fp16);
            assert_eq!(a.ctc_blank_winners(), b.ctc_blank_winners());
            same_decode(&dec, &out);
            same_candidates(&a.last_live_candidates(), &b.last_live_candidates());
            assert_eq!(a.live.source.visible, b.live.source.visible);
            assert_eq!(a.live.source.reserved, b.live.source.reserved);
            if i == 3 {
                same_decode(
                    &a.revise_turn(&[], 64, 8, 1, 7, &[])?,
                    &b.revise_turn(&[], 64, 8, 1, 7, &[])?,
                );
            }
        }
        let pa = a.probe_forced(&long, false)?;
        let pb = b.probe_forced(&long, false)?;
        same_floats(&pa.encoder_hidden, &pb.encoder_hidden);
        same_floats(&pa.logits, &pb.logits);
        assert!(b
            .encode_and_decode_live(&x[..2048], 16, false, &long, 1, 1, false, &[])
            .is_err());
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn chained_rejection_is_retryable_but_a_failed_fence_requires_reset() -> Result<()> {
    let pack = support::speech(2);
    let x = support::spikes(16);
    let mut e = VulkanSirloinBackend::open(&pack.source(), &RuntimeConfig::default())?;
    let append = |e: &mut VulkanSirloinBackend| {
        e.encode_and_decode_live(&x, 16, false, &[27, 28], 1, 7, false, &[4; 6])
    };
    e.reset(8)?;
    let before = e.ctx.submissions;
    let sink = e.live.source.visible;
    assert!(e
        .encode_and_decode_live(&x, 16, false, &[-1], 1, 7, false, &[])
        .is_err());
    assert!(e.live.history.halos.is_empty());
    e.ctx.fault = Some((false, vk::Result::ERROR_OUT_OF_HOST_MEMORY));
    assert!(matches!(append(&mut e), Err(BciError::Backend(_))));
    assert!(e.active && e.live.history.halos.is_empty());
    assert_eq!(e.ctx.submissions, before);
    assert_eq!(e.live.source.visible, sink);
    let (enc, dec) = append(&mut e)?;
    assert_eq!(e.ctx.submissions - before, 1);
    e.ctx.fault = Some((true, vk::Result::ERROR_OUT_OF_HOST_MEMORY));
    assert!(matches!(append(&mut e), Err(BciError::Backend(_))));
    assert!(!e.active);
    assert_eq!(e.live.source.visible, sink + 16);
    assert!(append(&mut e).is_err());
    e.reset(8)?;
    let (retry, out) = append(&mut e)?;
    same_floats(&enc.ctc_nonblank_prob_fp32, &retry.ctc_nonblank_prob_fp32);
    same_decode(&dec, &out);
    e.reset(8)?;
    e.encode_chunk_gate_only(&x, 16, false)?;
    assert!(append(&mut e).is_err());
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn fused_residual_norm_matches_whisper_encoder_decoder_and_pass_two() -> Result<()> {
    let pack = support::speech(2);
    let samples = support::spikes(31);
    let mut prompt = vec![27, 28];
    prompt.extend([9, 5].repeat(9));
    let mut e = VulkanSirloinBackend::open(&pack.source(), &RuntimeConfig::default())?;
    let mut replay = |enabled| -> Result<_> {
        e.whisper.set_fused_norm(enabled);
        e.reset(8)?;
        e.encode_chunk(&samples[..2048], 16, false)?;
        e.encode_chunk(&samples[2048..], 15, false)?;
        let live = e.probe_forced(&prompt, false)?;
        let result = e.decode_live_with_draft(&prompt, 1, 10, false, &[4; 9])?;
        let beam = e.decode_live(&prompt, 3, 7, true)?;
        let revision = e.revise_turn(&samples, 31, 8, 1, 8, &[])?;
        let full = e.probe_forced(&prompt, true)?;
        Ok((live, result, beam, revision, full))
    };
    let a = replay(false)?;
    let b = replay(true)?;
    same_floats(&a.0.encoder_hidden, &b.0.encoder_hidden);
    same_floats(&a.0.logits, &b.0.logits);
    same_decode(&a.1, &b.1);
    same_decode(&a.2, &b.2);
    same_decode(&a.3, &b.3);
    same_floats(&a.4.encoder_hidden, &b.4.encoder_hidden);
    same_floats(&a.4.logits, &b.4.logits);
    assert_eq!(validation_counts().0, 0);
    Ok(())
}
