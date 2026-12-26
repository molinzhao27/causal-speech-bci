use super::*;
use ash::vk;

use crate::support;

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
