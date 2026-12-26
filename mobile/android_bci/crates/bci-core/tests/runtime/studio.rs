#![forbid(unsafe_code)]
use crate::scripted::*;
use bci_core::*;

#[test]
fn trims_only_multisegment_same_day_silence() {
    assert_eq!(
        playback_slices("silence", 3, 273, &[104, 49, 120]).unwrap(),
        [(0, 64), (153, 80)]
    );
    for kind in ["speech", "silence"] {
        assert_eq!(
            playback_slices(kind, -1, 200, &[100, 100]).unwrap(),
            [(0, 200)]
        );
    }
    assert_eq!(
        playback_slices("silence", 8, 128, &[128]).unwrap(),
        [(0, 128)]
    );
    assert_eq!(
        playback_slices("silence", 3, 111, &[55, 56]).unwrap(),
        [(55, 16)]
    );
    assert!(playback_slices("silence", 3, 111, &[56, 56]).is_err());
    assert!(playback_slices("silence", 3, 111, &[55, 55]).is_err());
}

#[test]
fn trailing_second_highest_and_lone_word_hold() {
    let mut history = [0.; 33];
    history[0] = 0.99;
    history[30] = 0.6;
    history[32] = 0.349999;
    assert_eq!(ConversationGate::score(&history).unwrap(), history[32]);
    history[32] = f32::NAN;
    assert!(ConversationGate::score(&history).is_err());
    let (mut h, state) = studio(2048);
    let mut single = [0.; 16];
    single[0] = 0.7;
    assert!(!h.consume(&single, 3).unwrap().awake);
    assert!(h.consume(&single, 3).unwrap().woke);
    for n in 1..=48 {
        let p = h.consume(&[0.; 16], 3).unwrap();
        assert_eq!((p.hold_goal, p.hold), (48, n));
        assert_eq!(p.endpoint == Endpoint::Quiet, n == 48);
    }
    assert_eq!(h.history_size(), 8);
    assert!(!h.speaking());
    h.consume(&[0.; 16], 3).unwrap();
    assert_eq!(h.encoded_bins(), 144);
    h.rewind(false);
    state.lock().unwrap().eos = true;
    for i in 0..=12 {
        let p = h.consume(&[0.9; 16], 3).unwrap();
        assert_eq!(p.endpoint == Endpoint::Eos, i == 12);
    }
    assert_eq!(h.history_size(), 0);
    let mut gate = ConversationGate::new(false);
    let words = ["yes".to_owned()];
    for n in 0..=8 {
        let p = gate.observe(Observation {
            score: if n == 0 { 1. } else { 0. },
            threshold: 0.35,
            words: &words,
            stable: 0,
            stop: StopReason::Wait,
            display: &words,
            verified: StopReason::None,
        });
        assert_eq!(p.endpoint == Endpoint::Quiet, n == 8);
    }
}

#[test]
fn dropped_frames_survive_same_day_and_do_not_leak_across_days() {
    let (mut h, s) = studio(2048);
    h.reset(3).unwrap();
    assert!(h.reset(4).is_err());
    assert_eq!(h.bound_day(), Some(3));
    assert!(!h.consume(&[0.34999; 16], 3).unwrap().awake);
    for bad in [
        70_000.,
        65_504.,
        -65_504.,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
    ] {
        assert!(h.consume(&[bad; 16], 3).is_err());
    }
    assert_eq!(s.lock().unwrap().packets.len(), 1);
    let mut data = [0.; 16];
    data[0] = -100.;
    assert!(!h.consume(&data, 3).unwrap().awake);
    assert_eq!(h.history_size(), 2);
    data[1] = -100.;
    assert!(!h.consume(&data, 8).unwrap().awake);
    assert_eq!(h.bound_day(), Some(8));
    assert_eq!(h.history_size(), 1);
    assert_eq!(s.lock().unwrap().packets.len(), 1);
    assert!(h.consume(&[0.35; 16], 8).unwrap().woke);
    assert!(h.consume_mixed(&data, 8, 16).is_err());
    assert!(!h.poisoned());
    // A wholly masked packet remains an ordinary packet, even on a new day.
    h.reset(3).unwrap();
    assert!(h.consume(&[-100.; 16], 8).unwrap().woke);
}

#[test]
fn failed_packet_never_enters_history_and_cannot_be_retried() {
    let (mut h, s) = studio(2048);
    h.consume(&[0.; 16], 3).unwrap();
    s.lock().unwrap().fail_next = true;
    assert!(h.consume(&[0.; 16], 3).is_err());
    assert_eq!(h.history_size(), 1);
    assert!(h.poisoned());
    assert!(matches!(
        h.consume(&[0.; 16], 3),
        Err(BciError::SessionPoisoned(_))
    ));
    assert_eq!(s.lock().unwrap().packets.len(), 2);
    h.reset(8).unwrap();
    assert!(!h.poisoned());
    assert_eq!(h.history_size(), 0);
    assert!(!h.consume(&[0.; 16], 8).unwrap().awake);
}

#[test]
fn rejected_rewrite_must_verify_visible_stop_and_cap_cannot_release() {
    let (mut h, s) = studio(2048);
    h.consume(&[0.9; 16], 3).unwrap();
    h.consume(&[0.; 16], 3).unwrap();
    s.lock().unwrap().proposal = 1;
    for i in 1..=24 {
        let p = h.consume(&[0.; 16], 3).unwrap();
        assert_eq!(p.endpoint == Endpoint::Quiet, i == 24);
        assert_eq!(p.words, ["yes"]);
    }
    assert_eq!(s.lock().unwrap().verified, 24);
    h.rewind(true);
    assert_eq!(h.history_size(), 8);
    let (mut h, s) = studio(2048);
    h.consume(&[1.; 16], 3).unwrap();
    s.lock().unwrap().proposal = 1;
    s.lock().unwrap().block_stop = true;
    for _ in 0..51 {
        assert_eq!(h.consume(&[0.; 16], 3).unwrap().endpoint, Endpoint::None);
    }
    s.lock().unwrap().capped = true;
    let before = s.lock().unwrap().verified;
    h.consume(&[0.; 16], 3).unwrap();
    assert_eq!(s.lock().unwrap().verified, before);
}

#[test]
fn idle_preroll_is_bounded_and_never_decodes() {
    for batch in [false, true] {
        let (mut h, s) = studio(2048);
        s.lock().unwrap().batch = batch;
        for _ in 0..20 {
            h.consume(&[0.; 16], 3).unwrap();
        }
        assert_eq!(h.encoded_bins(), 144);
        assert_eq!(s.lock().unwrap().packets.len(), if batch { 1 } else { 9 });
        assert_eq!(s.lock().unwrap().gates, if batch { 20 } else { 9 + 11 * 9 });
        assert_eq!(s.lock().unwrap().calls, 0);
        let masked = h.consume_mixed(&[0.; 16], 8, 5).unwrap();
        assert!(!masked.awake && masked.score == 0.);
        assert_eq!(h.encoded_bins(), 16);
        assert_eq!(h.history_size(), 1);
        let first = s.lock().unwrap().packets[0].clone();
        assert_eq!(&first[..5], &[-100.; 5]);
        assert_eq!(first[5], 0.);
        h.consume(&[0.; 16], 3).unwrap();
        h.consume(&[0.; 16], 8).unwrap();
        assert_eq!(s.lock().unwrap().packets.len(), 1);
        assert_eq!(h.encoded_bins(), 16);
    }
}

#[test]
fn separate_and_chained_studio_keep_identical_search_and_gate_decisions() {
    for beam in [1, 3] {
        let replay = |enabled| {
            let (mut engine, state) = session(512, RuntimeConfig::default());
            engine.set_live_chaining(enabled);
            let mut studio = StudioController::new(
                &mut engine,
                StudioOptions {
                    beam,
                    ..Default::default()
                },
            )
            .unwrap();
            let mut rows = vec![];
            for sample in [0., 1., 0.25, 1., 0., 0.] {
                let row = studio.consume(&[sample; 16], 3).unwrap();
                rows.push((
                    row.score.to_bits(),
                    row.words,
                    row.stable,
                    row.woke,
                    row.hold,
                    row.endpoint,
                ));
            }
            drop(studio);
            let state = state.lock().unwrap();
            assert_eq!(engine.chained_arrivals(), state.chains as u64);
            assert_eq!(state.chains > 0, enabled);
            (rows, state.drafts.clone())
        };
        assert_eq!(replay(false), replay(true));
    }
}

#[test]
fn studio_chains_only_ordinary_awake_packets_and_drafts_only_greedy_tails() {
    for (beam, enabled) in [(1, true), (1, false), (3, true)] {
        let (engine, s) = session(
            512,
            RuntimeConfig {
                beam_draft: enabled,
                ..Default::default()
            },
        );
        let mut h = StudioController::new(
            engine,
            StudioOptions {
                beam,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!h.consume(&[0.; 16], 3).unwrap().awake);
        assert!(h.consume(&[1.; 16], 3).unwrap().woke);
        let ordinary = h.consume(&[0.25; 16], 3).unwrap();
        assert_eq!(ordinary.words, ["yes"]);
        assert_eq!((ordinary.encode_ms, ordinary.decode_ms), (1., 0.25));
        let expected = if enabled && beam == 1 {
            vec![0]
        } else {
            vec![]
        };
        {
            let state = s.lock().unwrap();
            assert_eq!(state.chains, 1);
            assert_eq!(state.drafts, [(beam, vec![]), (beam, expected)]);
        }
        s.lock().unwrap().fail_next = true;
        assert!(h.consume(&[1.; 16], 3).is_err());
        assert!(h.poisoned());
        assert_eq!(s.lock().unwrap().chains, 2);
        assert_eq!(h.history_size(), 3);
    }
}

#[test]
fn mixed_speech_keeps_outgoing_context_then_rebinds_without_reset() {
    let (mut h, s) = studio(2048);
    h.consume(&[1.; 16], 3).unwrap();
    let resets = s.lock().unwrap().resets;
    h.consume_mixed(&[0.5; 16], 8, 7).unwrap();
    assert_eq!(h.bound_day(), Some(3));
    assert_eq!(s.lock().unwrap().packets.last().unwrap()[0], 0.5);
    h.consume(&[0.; 16], 8).unwrap();
    assert_eq!(h.bound_day(), Some(8));
    assert_eq!(s.lock().unwrap().binds, 1);
    assert_eq!(s.lock().unwrap().chains, 0);
    assert_eq!(s.lock().unwrap().resets, resets);
    for _ in 0..7 {
        h.consume(&[0.; 16], 8).unwrap();
    }
    s.lock().unwrap().proposal = 1;
    let refreshed = h.consume(&[1.; 16], 8).unwrap();
    assert!(refreshed.refreshed);
    assert_eq!(refreshed.words, ["yes", "no"]);
    assert!(h.encoded_bins() <= 144);
}

#[test]
fn refresh_at_half_capacity_and_limit_rollover_to_quiet_suffix() {
    let (mut h, s) = studio(512);
    for _ in 0..8 {
        h.consume(&[1.; 16], 3).unwrap();
    }
    for _ in 0..8 {
        h.consume(&[0.; 16], 3).unwrap();
    }
    let before = s.lock().unwrap().chains;
    assert!(before > 0);
    assert!(h.consume(&[1.; 16], 3).unwrap().refreshed);
    assert_eq!(s.lock().unwrap().chains, before);
    assert_eq!(h.encoded_bins(), 144);
    let (mut h, s) = studio(320);
    for _ in 0..14 {
        h.consume(&[1.; 16], 3).unwrap();
    }
    for _ in 0..5 {
        h.consume(&[0.; 16], 3).unwrap();
    }
    let before = s.lock().unwrap().chains;
    let p = h.consume(&[0.; 16], 3).unwrap();
    assert!(p.rolled && p.awake);
    assert_eq!(s.lock().unwrap().chains, before);
    assert_eq!(p.words, ["yes"]);
    assert_eq!(h.encoded_bins(), 80);
    assert!(h.consume(&[1.; 16], 4).is_err());
    assert!(h.consume_mixed(&[1.; 16], 3, 16).is_err());
    assert!(!h.poisoned());
}

#[test]
fn window_drops_overlap_and_keeps_later_repetitions() {
    use bci_core::tokenizer::split_words as words;
    let mut window = ConversationWindow::default();
    assert_eq!(
        window.roll(&words("one two"), &words("fragment two three")),
        words("one two three")
    );
    assert_eq!(
        window.merge(&words("two three four"), 2).unwrap(),
        (words("one two three four"), 3)
    );
    window.roll(&words("yes"), &words("yes"));
    assert_eq!(
        window.merge(&words("yes yes"), 2).unwrap().0,
        words("yes yes")
    );
    window.merge(&[], 0).unwrap();
    assert_eq!(window.merge(&words("yes"), 0).unwrap().0, words("yes yes"));
}

#[test]
fn optional_language_model_failure_keeps_live_endpoint() {
    let (mut h, s) = studio(2048);
    s.lock().unwrap().eos = true;
    let mut lm = Lm::new();
    let scorer =
        TurnRescorer::new(h.engine_mut().backend(), &lm, TurnRescoreConfig::qwen08b()).unwrap();
    lm.fail = true;
    for i in 0..=12 {
        let output = h
            .consume_with_rescorer(&[1.; 16], 3, None, Some((&scorer, &mut lm)))
            .unwrap();
        if i == 12 {
            assert_eq!(output.endpoint, Endpoint::Eos);
            assert_eq!(output.words, ["yes"]);
            assert!(output.rescore.is_none());
            assert!(output.rescore_error.contains("unavailable"));
        }
    }
    assert!(!h.poisoned() && h.rescore_disabled());
    assert_eq!(lm.calls.len(), 1);
}

/// Use exported FP32 CTC traces to isolate controller parity from numerical
/// differences in network implementations. The fixture's decoder says "yes".
#[test]
fn independent_studio_oracle() {
    let Some(dir) = std::env::var_os("BCI_CORE_FIXTURES") else {
        return;
    };
    let dir = std::path::Path::new(&dir).join("studio");
    let traces = npz::read_npz(&std::fs::read(dir.join("golden.npz")).unwrap()).unwrap();
    let library = replay::read_corpus(&dir.join("conversation_pack.json"), None).unwrap();
    let hash = library["val_index_sha256"].as_str().unwrap();
    let expected = replay::read_corpus(&dir.join("golden.json"), Some(hash)).unwrap();
    let mut count = 0;
    for (index, clip) in expected["clips"].as_array().unwrap().iter().enumerate() {
        let (mut h, _) = studio(1024);
        let day = library["clips"][index]["day"].as_i64().unwrap() as i32;
        let trace = traces[&format!("clip_{index}_ctc_nonblank")]
            .floats()
            .unwrap();
        let arrivals = clip["arrivals"].as_array().unwrap();
        assert_eq!(trace.len().div_ceil(16), arrivals.len());
        let (mut wakes, mut rolls) = (0u64, 0u64);
        for (i, (chunk, row)) in trace.chunks(16).zip(arrivals).enumerate() {
            let p = h.consume(chunk, day).unwrap();
            let end = match p.endpoint {
                Endpoint::Quiet => "quiet",
                Endpoint::Eos => "eos",
                Endpoint::None => "",
            };
            assert_eq!(row["awake"], p.awake, "clip {index}, packet {i}");
            assert_eq!(row["hold_goal"], p.hold_goal, "clip {index}, packet {i}");
            assert_eq!(row["endpoint"], end, "clip {index}, packet {i}");
            assert_eq!(row["text"], p.words.join(" "), "clip {index}, packet {i}");
            // The current exporter includes the full arrival trace. Older
            // fixtures have only the four fields above and a separate FP32
            // array, which also lets us check score bits on every arrival.
            let end = ((i + 1) * 16).min(trace.len());
            let mut window = trace[end.saturating_sub(32)..end].to_vec();
            window.sort_unstable_by(|a, b| b.total_cmp(a));
            assert_eq!(
                p.score.to_bits(),
                window[1].to_bits(),
                "clip {index}, packet {i}"
            );
            if row.get("score_bits").is_some() {
                assert_eq!(row["score_bits"], p.score.to_bits());
                assert_eq!(row["hold"], p.hold);
                assert_eq!(row["stable"], p.stable);
                assert_eq!(row["woke"], p.woke);
                assert_eq!(row["rolled"], p.rolled);
                assert_eq!(row["refreshed"], p.refreshed);
            }
            rolls += u64::from(p.rolled);
            wakes += u64::from(p.woke);
            count += 1;
        }
        assert_eq!(clip["wakes"], wakes);
        assert_eq!(clip["rollovers"], rolls);
    }
    eprintln!("Verified {count} Studio arrivals against the Python FP32 CTC traces");
}
