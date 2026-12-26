#![forbid(unsafe_code)]
use crate::scripted::*;
use bci_core::*;

#[test]
fn prevalidation_poison_and_independent_wake() {
    let (mut engine, s) = session(
        2048,
        RuntimeConfig {
            wake_mode: WakeMode::Gated,
            ..Default::default()
        },
    );
    engine.reset(3).unwrap();
    for x in [
        70_000.,
        65_504.,
        -65_504.,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        assert!(engine.append(&[x; 16], 16, false).is_err());
    }
    assert!(!engine.is_poisoned());
    assert!(s.lock().unwrap().packets.is_empty());
    engine.append(&[0.; 16], 16, false).unwrap();
    s.lock().unwrap().fail_next = true;
    assert!(engine.append(&[0.; 16], 16, false).is_err());
    assert!(matches!(
        engine.append(&[0.; 16], 16, false),
        Err(BciError::SessionPoisoned(_))
    ));
    assert!(engine.activate().is_err());
    assert_eq!(s.lock().unwrap().packets.len(), 2);
    engine.reset(3).unwrap();
    engine.append(&[0.; 16], 16, false).unwrap();
    let skipped = engine.decode(&[], 1, 4, false).unwrap();
    assert!(!skipped.gate_open && skipped.token_ids.is_empty());
    assert_eq!(skipped.mean_logprob, -1e30);
    engine.bind_recording_day(8).unwrap();
    engine.set_day_affine_override(&[], &[]).unwrap();
    assert!(!engine.gate_open());
    assert!(!engine.decode(&[], 1, 4, true).unwrap().gate_open);
    assert!(!engine.gate_open());
    assert_eq!(s.lock().unwrap().finishes, 1);
    engine.append(&[1.; 16], 16, false).unwrap();
    assert!(engine.gate_open());
}

#[test]
fn separate_idle_backend_replays_all_arrivals_and_flush_without_a_fake_wake() {
    let (main, active) = Scripted::new(128);
    let (idle, closed) = Scripted::new(128);
    let config = RuntimeConfig {
        wake_mode: WakeMode::Gated,
        backend: BackendKind::Vulkan,
        closed_gate_backend: BackendKind::Cpu,
        ..Default::default()
    };
    let mut engine =
        StreamingSession::with_closed_backend(Box::new(main), Box::new(idle), tokenizer(), config)
            .unwrap();
    engine.reset(3).unwrap();
    engine.append(&[0.; 16], 16, false).unwrap();
    engine.append(&[0.25; 7], 7, true).unwrap();
    assert!(engine.using_closed_backend());
    assert!(active.lock().unwrap().packets.is_empty());
    assert_eq!(closed.lock().unwrap().gates, 2);
    assert!(engine.append(&[0.; 1], 1, false).is_err());
    assert!(!engine.is_poisoned());
    assert_eq!(engine.arrived_bins(), 23);
    let final_output = engine.decode(&[], 1, 4, true).unwrap();
    assert!(!final_output.gate_open && !engine.using_closed_backend());
    assert_eq!(final_output.encode_ms, 2.);
    assert_eq!(active.lock().unwrap().flush, [false, true]);
    assert_eq!(
        active.lock().unwrap().packets,
        closed.lock().unwrap().packets
    );
    engine.reset(8).unwrap();
    let result = engine.append(&[1.; 16], 16, false).unwrap();
    assert!(engine.gate_open());
    assert_eq!(result.encode_ms, 2.);
    assert_eq!(active.lock().unwrap().day, 8);
    engine.discard_turn().unwrap();
    assert!(!engine.is_ready());
    assert_eq!(engine.arrived_bins(), 0);

    let (main, _) = Scripted::new(128);
    let (mut idle, _) = Scripted::new(128);
    idle.m.weight_sha256 = sha256(b"different pack");
    assert!(StreamingSession::with_closed_backend(
        Box::new(main),
        Box::new(idle),
        tokenizer(),
        RuntimeConfig::default()
    )
    .is_err());
}

#[test]
fn revision_and_same_day_reset() {
    for reuse in [false, true] {
        for draft in [false, true] {
            let (mut engine, s) = session(
                128,
                RuntimeConfig {
                    reuse_frontend: reuse,
                    revision_draft: draft,
                    ..Default::default()
                },
            );
            engine.reset(3).unwrap();
            engine.set_day_affine_override(&[1.; 128], &[0.2]).unwrap();
            assert_eq!(s.lock().unwrap().day_override.len(), 129);
            engine.reset(3).unwrap();
            assert!(s.lock().unwrap().day_override.is_empty());
            engine.append(&[0.; 16], 16, false).unwrap();
            assert!(engine.revise(&[0.; 17], 17, 3, 1, 4, &[]).is_err());
            if !reuse {
                assert!(engine.revise(&[], 16, 3, 1, 4, &[]).is_err());
            }
            let input: &[f32] = if reuse { &[] } else { &[0.; 16] };
            engine.revise(input, 16, 3, 3, 4, &[1, 2]).unwrap();
            assert_eq!(
                s.lock().unwrap().revision,
                Some((input.len(), 16, if draft { vec![1, 2] } else { vec![] }))
            );
        }
    }
}
#[test]
fn live_binding_uses_packed_rows_without_reset() {
    let (model, state) = Scripted::new(128);
    let mut engine = StreamingSession::new(Box::new(model), tokenizer(), RuntimeConfig::default())
        .unwrap()
        .with_day_affines([vec![8.; 129], vec![3.; 129]].concat())
        .unwrap();
    engine.reset(3).unwrap();
    engine.append(&[0.; 16], 16, false).unwrap();
    engine.bind_recording_day(8).unwrap();
    assert_eq!(state.lock().unwrap().day_override, [8.; 129]);
    engine.bind_recording_day(-1).unwrap();
    assert_eq!(state.lock().unwrap().day_override[0], 1.);
    engine.bind_recording_day(3).unwrap();
    assert!(state.lock().unwrap().day_override.is_empty());
    assert_eq!(state.lock().unwrap().resets, 1);
    assert_eq!(engine.arrived_bins(), 16);
}

#[test]
fn runtime_pre_adapter_never_bypasses_recording_day() {
    use FettuccinePreAdapterKind as Kind;
    let (model, s) = Offline::new(Some(3));
    let mut session = FettuccineSession::new(Box::new(model));
    assert!(session.decode(&[0.; 16], 16, 8, 0, 3).is_err());
    assert!(session.probe(&[0.; 16], 16, 8, &[3]).is_err());
    assert_eq!(s.lock().unwrap().calls, 0);
    assert!(session
        .set_pre_adapter(Kind::None, &[0.], &[], &[])
        .is_err());
    assert!(session
        .set_pre_adapter(Kind::BlockDiagonal128, &[1.], &[], &[])
        .is_err());
    session
        .set_pre_adapter(Kind::BlockDiagonal128, &[1.; 128], &[0.], &[1.])
        .unwrap();
    assert_eq!(s.lock().unwrap().day_override.len(), 130);
    session
        .set_pre_adapter(Kind::Dense, &[1.], &[], &[])
        .unwrap();
    assert!(session.decode(&[0.; 16], 16, -1, 0, 3).is_err());
    for beam in [1, 3, 8, 16] {
        session.decode(&[0.; 16], 16, 3, 0, beam).unwrap();
        assert_eq!(s.lock().unwrap().verified, beam as usize);
        assert_eq!(s.lock().unwrap().proposal, 96);
    }
    session.clear_pre_adapter().unwrap();
    assert!(s.lock().unwrap().day_override.is_empty());
    assert!(session.decode(&[0.; 16], 16, 8, 0, 3).is_err());
}

#[test]
fn asymmetric_pooling_and_strongest_single_path() {
    let mut paths = vec![
        path(1, -2., "Okay!"),
        path(2, -2., "okay"),
        path(3, -1.9, "OKAY"),
        path(1, -1., "okay"),
        path(4, -2.7, "Another."),
        path(5, -0.1, "..."),
        path(7, -0.2, "123"),
    ];
    let pooled = TurnRescorer::deduplicate(&paths).unwrap();
    assert_eq!(pooled.len(), 2);
    assert_eq!(pooled[0].tokens, [3]);
    assert_eq!(pooled[1].text, "another");
    assert!((pooled[0].raw_logprob - ((-1.9f64).exp() + 2. * (-2f64).exp()).ln()).abs() < 1e-12);
    let (mut backend, state) = Scripted::new(512);
    state.lock().unwrap().candidates = paths.clone();
    let mut lm = Lm::new();
    lm.m.val_index_sha256 = Some(sha256(b"wrong validation"));
    assert!(TurnRescorer::new(&mut backend, &lm, TurnRescoreConfig::qwen08b()).is_err());
    assert_eq!(state.lock().unwrap().backgrounds, 0);
    lm.m.val_index_sha256 = None;
    let scorer = TurnRescorer::new(&mut backend, &lm, TurnRescoreConfig::qwen08b()).unwrap();
    assert_eq!(scorer.background(), SilenceBackground { day: 3, bins: 64 });
    assert!(state.lock().unwrap().packets.is_empty());
    let (mut background, s) = Scripted::new(512);
    scorer.background().encode_into(&mut background).unwrap();
    assert_eq!(s.lock().unwrap().packets, vec![vec![0.; 16]; 4]);
    assert_eq!(s.lock().unwrap().day, 3);
    let output = scorer
        .rescore(&mut backend, &mut lm, "ok")
        .unwrap()
        .unwrap();
    assert_eq!(state.lock().unwrap().paths, [vec![3], vec![4]]);
    assert_eq!(output.whisper_top1, "okay");
    assert_eq!(output.winning_text, "another");
    assert_eq!(
        lm.calls[0],
        (
            vec!["okay".into(), "another".into()],
            Qwen35Format::SpokenPrompt,
            false
        )
    );
    paths[0].raw_logprob = f64::NAN;
    assert!(TurnRescorer::deduplicate(&paths).is_err());
}

#[test]
fn turn_score_ties_keep_first_path_with_separately_rounded_products() {
    // The reference uses -ffp-contract=off. A fused subtraction would
    // incorrectly award a tiny positive bonus to the second tokenization.
    let mut config = TurnRescoreConfig::qwen08b();
    config.beta = 0.;
    let raw = -0.44999999999999996;
    assert!(config.gamma.mul_add(3., raw) > 0.);
    let choices = [path(1, 0., "first"), path(2, raw, "second")];
    let bg = [0., -3.];
    for temperature in [None, Some(1.)] {
        config.mbr_temperature = temperature;
        assert_eq!(
            TurnRescorer::winner(&choices, &bg, &[0.; 2], &config).unwrap(),
            0
        );
    }
}

#[test]
fn map_mbr_and_pre_normalized_word_bonus() {
    let mut config = TurnRescoreConfig::qwen08b();
    config.beta = 1.;
    let normalized = [path(1, -0.5, "a - b"), path(2, 0., "a b")];
    assert_eq!(
        TurnRescorer::winner(&normalized, &[0.; 2], &[0.; 2], &config).unwrap(),
        0
    );
    config.beta = 0.;
    let choices = [
        path(1, 0.4f64.ln(), "a"),
        path(2, 0.35f64.ln(), "a b"),
        path(3, 0.25f64.ln(), "a b c"),
    ];
    let pick =
        |config: &TurnRescoreConfig| TurnRescorer::winner(&choices, &[0.; 3], &[0.; 3], config);
    assert_eq!(pick(&config).unwrap(), 0);
    config.mbr_temperature = Some(1.);
    assert_eq!(pick(&config).unwrap(), 1);
    config.mbr_temperature = Some(0.);
    assert!(pick(&config).is_err());
}

#[test]
fn short_arrival_reserves_a_complete_quantum_before_the_backend_runs() {
    for slots in [1, 15, 16] {
        let (mut model, state) = Scripted::new(128);
        // Give the FIFO counter only a few slots without replaying billions
        // of frames. A one-bin packet still reserves sixteen positions.
        model.m.prefix_sink_bins = u32::MAX - slots;
        let mut engine =
            StreamingSession::new(Box::new(model), tokenizer(), RuntimeConfig::default()).unwrap();
        engine.reset(3).unwrap();
        let result = engine.append(&[0.], 1, false);
        assert_eq!(result.is_ok(), slots == 16);
        assert_eq!(
            state.lock().unwrap().packets.len(),
            usize::from(slots == 16)
        );
        assert_eq!(engine.arrived_bins(), u32::from(slots == 16));
        assert!(!engine.is_poisoned());
    }
}

#[test]
fn shadow_runs_the_decoder_and_only_counts_the_last_32_evidence_bins() {
    let (mut engine, state) = session(
        128,
        RuntimeConfig {
            wake_mode: WakeMode::Shadow,
            ctc_threshold: 0.5,
            ctc_min_frames: 2,
            ..Default::default()
        },
    );
    let mut first = [0.; 16];
    first[0] = 0.5;
    let mut last = [0.; 16];
    last[15] = 0.5;
    engine.reset(3).unwrap();
    engine.append(&first, 16, false).unwrap();
    assert!(!engine.decode(&[], 1, 4, false).unwrap().gate_open);
    assert_eq!(state.lock().unwrap().calls, 1);
    engine.append(&last, 16, false).unwrap();
    assert!(engine.gate_open());
    engine.reset(3).unwrap();
    engine.append(&first, 16, false).unwrap();
    engine.append(&[0.; 16], 16, false).unwrap();
    engine.append(&first, 16, false).unwrap();
    assert!(!engine.gate_open());
    assert_eq!(state.lock().unwrap().gates, 0);
}

#[test]
fn failed_idle_to_live_replay_does_not_publish_a_wake_or_allow_retry() {
    let (main, active) = Scripted::new(128);
    let (idle, closed) = Scripted::new(128);
    let mut engine = StreamingSession::with_closed_backend(
        Box::new(main),
        Box::new(idle),
        tokenizer(),
        RuntimeConfig {
            wake_mode: WakeMode::Gated,
            ..Default::default()
        },
    )
    .unwrap();
    engine.reset(3).unwrap();
    engine.append(&[0.; 16], 16, false).unwrap();
    active.lock().unwrap().fail_next = true;
    assert!(matches!(
        engine.append(&[1.; 16], 16, false),
        Err(BciError::Backend(_))
    ));
    assert!(!engine.gate_open() && engine.is_poisoned());
    assert!(matches!(
        engine.decode(&[], 1, 5, true),
        Err(BciError::SessionPoisoned(_))
    ));
    assert_eq!(closed.lock().unwrap().packets.len(), 2);
    assert_eq!(active.lock().unwrap().packets.len(), 1);
    engine.reset(8).unwrap();
    engine.append(&[1.; 16], 16, false).unwrap();
    assert!(engine.gate_open());
    assert_eq!(active.lock().unwrap().packets, [[1.; 16]]);
}

#[test]
fn generic_gate_deferral_finishes_once_before_wake_for_all_backend_wrappers() {
    for wrapper in 0..3 {
        let (model, state) = Scripted::new(512);
        state.lock().unwrap().generic_deferral = true;
        let main = match wrapper {
            0 => StreamingBackend::Standard(Box::new(model)),
            1 => StreamingBackend::with_ctc_probe(model, Scripted::blank_rows),
            _ => StreamingBackend::Extended(Box::new(model)),
        };
        let mut engine =
            StreamingSession::with_backends(main, None, tokenizer(), RuntimeConfig::default())
                .unwrap();
        engine.reset_with_options(3, true, false, false).unwrap();
        for _ in 0..4 {
            engine.append(&[0.; 16], 16, false).unwrap();
        }
        assert_eq!(state.lock().unwrap().finishes, 0);
        assert_eq!(engine.activate().unwrap().gpu_ms, 0.125);
        assert_eq!(engine.activate().unwrap().gpu_ms, 0.);
        engine.append(&[1.; 16], 16, false).unwrap();
        engine.decode(&[], 1, 4, false).unwrap();
        let s = state.lock().unwrap();
        assert_eq!((s.gates, s.finishes, s.packets.len()), (4, 1, 5));
    }
}
