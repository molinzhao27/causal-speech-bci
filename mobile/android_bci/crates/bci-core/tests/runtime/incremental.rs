//! Exercise autonomous holds and live joint decisions on controlled proposals.
#![forbid(unsafe_code)]
use crate::scripted::{Cache, Lm, Scripted, Shared};
use bci_core::*;

fn tokenizer() -> WhisperTokenizer {
    WhisperTokenizer {
        prefix_tokens: vec![9],
        bytes: [
            " the", " green", " car", " red", " van", " now", "s", " THE", "!", "", "", "",
        ]
        .map(|s| s.as_bytes().to_vec())
        .to_vec(),
        suppress_tokens: vec![],
        begin_suppress_tokens: vec![],
        eos_id: 10,
        wait_id: 11,
        cleanup: true,
    }
}

fn beam(ids: &[i32], acoustic: f64) -> LiveBeamCandidate {
    LiveBeamCandidate {
        acoustic_tail_sum: acoustic,
        hypothesis: DecodeOutput {
            token_ids: ids.to_vec(),
            token_logprobs: vec![-0.1; ids.len()],
            stop: Some(StopReason::Wait),
            ..Default::default()
        },
    }
}

struct Rig {
    controller: StudioController,
    speech: Shared,
    scorer: TurnRescorer,
    lm: Lm,
    cache: Cache,
}

impl Rig {
    fn new(capacity: u32, policy: DecodePolicy) -> Self {
        let (mut model, speech) = Scripted::new(capacity);
        model.m.vocab_size = 12;
        let paths = vec![beam(&[0, 1, 2], -2.), beam(&[0, 3, 2], -2.2)];
        {
            let mut state = speech.lock().unwrap();
            state.candidates = paths
                .iter()
                .map(|p| TurnCandidate {
                    tokens: p.hypothesis.token_ids.clone(),
                    raw_logprob: p.acoustic_tail_sum,
                    text: tokenizer().text(&p.hypothesis.token_ids).unwrap(),
                })
                .collect();
            state.live_paths = paths;
        }
        let mut engine = StreamingSession::with_backends(
            StreamingBackend::Extended(Box::new(model)),
            None,
            tokenizer(),
            RuntimeConfig::default(),
        )
        .unwrap();
        let mut lm = Lm::new();
        lm.scores = vec![0., -2.];
        let cache = lm.enable_cache();
        let scorer =
            TurnRescorer::new(engine.backend(), &lm, TurnRescoreConfig::qwen08b()).unwrap();
        let mut controller = StudioController::new(
            engine,
            StudioOptions {
                beam: 3,
                long_hold: false,
                policy,
                ..Default::default()
            },
        )
        .unwrap();
        controller.set_rescorer(Some(&scorer));
        controller.reset(3).unwrap();
        Self {
            controller,
            speech,
            scorer,
            lm,
            cache,
        }
    }
    fn turn(&mut self, enable: bool) {
        self.controller
            .set_incremental_qwen(enable, Some(&mut self.lm))
            .unwrap();
    }
    fn live(&mut self, config: LiveRescoreConfig) {
        self.controller
            .set_live_qwen_rescore(Some(config), Some(&mut self.lm))
            .unwrap();
    }
    fn stop(&self, stop: StopReason) {
        for path in &mut self.speech.lock().unwrap().live_paths {
            path.hypothesis.stop = Some(stop);
        }
    }
    fn packet(&mut self, score: f32) -> Result<ConversationPrediction> {
        self.controller.consume_with_rescorer(
            &[score; 16],
            3,
            None,
            Some((&self.scorer, &mut self.lm)),
        )
    }
    fn send(&mut self) -> ConversationPrediction {
        self.packet(1.).unwrap()
    }
    fn approach_release(&mut self) {
        self.stop(StopReason::Eos);
        for i in 0..5 {
            let p = self.send();
            assert_eq!(p.hold, i);
            assert!(p.rescore.is_none());
            assert_eq!(p.endpoint, Endpoint::None);
        }
    }
}

impl Default for Rig {
    fn default() -> Self {
        Self::new(1024, DecodePolicy::ConfLa3)
    }
}

#[test]
fn hold_prefill_is_invisible_once_per_turn_even_after_a_broken_hold() {
    let (mut control, mut warm) = (Rig::default(), Rig::default());
    warm.turn(true);
    warm.stop(StopReason::Eos);
    control.stop(StopReason::Eos);
    for i in 0..5 {
        let mut a = replay::prediction_json(&control.send());
        let mut b = replay::prediction_json(&warm.send());
        for row in [&mut a, &mut b] {
            row.as_object_mut().unwrap().remove("thermal_headroom");
            assert!(row.get("live_qwen_ms").is_none());
        }
        assert_eq!(a, b);
        assert_eq!(
            warm.cache.lock().unwrap().prefills.len(),
            usize::from(i == 4)
        );
    }
    assert_eq!(control.cache.lock().unwrap().sessions, 0);
    assert!(!control.speech.lock().unwrap().capture);
    assert_eq!(
        warm.cache.lock().unwrap().prefills,
        [(
            vec!["the".to_owned(), "green".to_owned()],
            Qwen35Format::SpokenPrompt
        )]
    );
    let baseline = replay::prediction_json(&control.send());
    assert_eq!(control.lm.calls.len(), 1);
    assert!(baseline["rescore"].get("cache_hit_tokens").is_none());
    warm.stop(StopReason::Wait);
    assert_eq!(warm.send().hold, 0);
    warm.stop(StopReason::Eos);
    for _ in 0..4 {
        warm.send();
    }
    let end = warm.send();
    let row = replay::prediction_json(&end);
    let score = end.rescore.as_ref().unwrap();
    assert_eq!(replay::score_json(score), row["rescore"]);
    assert!(replay::score_json(&score.result)
        .get("cache_hit_tokens")
        .is_none());
    assert_eq!(end.endpoint, Endpoint::Eos);
    assert_eq!(
        row["rescore"]["winning_text"],
        baseline["rescore"]["winning_text"]
    );
    assert_eq!(row["rescore"]["cache_hit_tokens"], 7);
    assert_eq!(row["rescore"]["live_qwen_ms"], 0.);
    assert!(row.get("cache_hit_tokens").is_none());
    assert!(warm.lm.calls.is_empty());
    let cache = warm.cache.lock().unwrap();
    assert_eq!(
        (
            cache.sessions,
            cache.prefills.len(),
            cache.cached,
            cache.releases
        ),
        (1, 1, 0, 1)
    );
}

#[test]
fn rewind_explicit_reset_and_end_clear_the_latch_and_prefix() {
    let mut rig = Rig::default();
    rig.turn(true);
    rig.approach_release();
    assert_eq!(rig.cache.lock().unwrap().cached, 7);
    rig.controller.rewind(false);
    assert_eq!(rig.cache.lock().unwrap().cached, 0);
    rig.approach_release();
    rig.controller.reset(3).unwrap();
    assert_eq!(rig.cache.lock().unwrap().cached, 0);
    rig.approach_release();
    assert_eq!(rig.send().endpoint, Endpoint::Eos);
    rig.approach_release();
    assert_eq!(rig.cache.lock().unwrap().prefills.len(), 4);
}

#[test]
fn four_empty_proposals_cancel_the_turn_without_an_endpoint_score() {
    let mut rig = Rig::default();
    rig.turn(true);
    rig.live(LiveRescoreConfig::default());
    rig.stop(StopReason::Budget);
    assert!(rig.send().woke);
    let resets = rig.cache.lock().unwrap().resets;
    for _ in 0..2 {
        assert!(rig.send().awake);
        assert_eq!(rig.cache.lock().unwrap().resets, resets);
    }
    let cancelled = rig.send();
    assert!(!cancelled.awake && cancelled.rescore.is_none());
    assert_eq!(cancelled.endpoint, Endpoint::None);
    {
        let cache = rig.cache.lock().unwrap();
        assert_eq!((cache.resets, cache.releases), (resets + 1, 0));
    }
    rig.stop(StopReason::Wait);
    let next = rig.send();
    assert!(next.woke && next.qwen.qwen_scored);
    assert_eq!(next.qwen.cache_hit_tokens, 0);
}

#[test]
fn failed_release_clears_the_shared_prefix_and_disables_capture() {
    let mut rig = Rig::default();
    rig.turn(true);
    // The repeated EOS proposal skips live scoring, so the error occurs
    // in the turn-end pass over the already warm prefix.
    rig.live(LiveRescoreConfig {
        word_boundary_only: true,
        ..Default::default()
    });
    rig.approach_release();
    assert_eq!(rig.cache.lock().unwrap().cached, 5);
    rig.cache.lock().unwrap().score_error = Some(BciError::LanguageModel("release failed".into()));
    let end = rig.send();
    assert_eq!(end.endpoint, Endpoint::Eos);
    assert_eq!(end.rescore_error, "release failed");
    assert!(end.rescore.is_none() && end.live_qwen_error.is_empty());
    assert!(rig.controller.rescore_disabled() && !rig.controller.live_qwen_enabled());
    assert!(!rig.speech.lock().unwrap().capture);
    assert_eq!(rig.cache.lock().unwrap().cached, 0);
    rig.approach_release();
    assert!(rig.send().rescore.is_none());
    assert_eq!(rig.cache.lock().unwrap().releases, 1);
}

#[test]
fn quiet_prefill_uses_only_committed_words_on_the_penultimate_hold() {
    let mut rig = Rig::default();
    rig.turn(true);
    rig.send();
    rig.packet(0.).unwrap(); // Previous active quantum remains in the 32-bin gate.
    for i in 1..=7 {
        let p = rig.packet(0.).unwrap();
        assert_eq!((p.hold, p.hold_goal), (i, 8));
        assert_eq!(
            rig.cache.lock().unwrap().prefills.len(),
            usize::from(i == 7)
        );
    }
    let last = rig.packet(0.).unwrap();
    assert_eq!(last.endpoint, Endpoint::Quiet);
    assert_eq!(last.rescore.unwrap().qwen.cache_hit_tokens, 7);
    assert_eq!(rig.cache.lock().unwrap().cached, 0);

    let mut uncommitted = Rig::new(1024, DecodePolicy::Unconstrained);
    uncommitted.turn(true);
    uncommitted.approach_release();
    assert!(uncommitted.cache.lock().unwrap().prefills.is_empty());
    assert_eq!(uncommitted.send().rescore.unwrap().qwen.cache_hit_tokens, 0);
}

#[test]
fn failed_prefill_recovers_cold_but_device_loss_requires_reset() {
    let mut rig = Rig::default();
    rig.turn(true);
    rig.cache.lock().unwrap().prefill_error =
        Some(BciError::LanguageModel("partial prefill".into()));
    rig.approach_release();
    assert_eq!(rig.cache.lock().unwrap().cached, 0);
    rig.stop(StopReason::Wait);
    rig.send();
    rig.stop(StopReason::Eos);
    for _ in 0..4 {
        rig.send();
    }
    assert_eq!(rig.cache.lock().unwrap().prefills.len(), 1);
    let end = rig.send();
    assert_eq!(end.rescore.unwrap().qwen.cache_hit_tokens, 0);
    assert!(end.rescore_error.is_empty());
    rig.cache.lock().unwrap().prefill_error = Some(BciError::DeviceLost("queue".into()));
    for _ in 0..4 {
        rig.send();
    }
    assert!(matches!(rig.packet(1.), Err(BciError::DeviceLost(_))));
    assert!(rig.controller.poisoned());
    assert!(matches!(rig.packet(1.), Err(BciError::SessionPoisoned(_))));
    rig.controller.reset(3).unwrap();
    assert_eq!(rig.cache.lock().unwrap().cached, 0);
    assert!(rig.send().woke);
}

#[test]
fn acoustic_margin_ignores_aliases_skips_at_equality_and_reopens_close_contests() {
    let mut rig = Rig::new(1024, DecodePolicy::Unconstrained);
    rig.live(LiveRescoreConfig {
        margin_threshold: 1.5,
        word_boundary_only: true,
        ..Default::default()
    });
    let first = beam(&[0, 1, 2], -2.);
    let alias = beam(&[7, 1, 2, 8], -2.05);
    let mut other = beam(&[0, 3, 2], -3.499);
    rig.speech.lock().unwrap().live_paths = vec![first.clone(), alias.clone(), other.clone()];
    rig.cache.lock().unwrap().scores = vec![-8., 0.];
    let close = rig.send();
    assert_eq!(close.words, ["the", "red", "car"]);
    assert_eq!(close.qwen.live_qwen_calls, 1);
    assert_eq!(replay::prediction_json(&close)["live_qwen_calls"], 1);
    assert_eq!(close.qwen.live_qwen_skipped_margin, 0);
    // Even with an old divergent display, neither the forced Whisper
    // comparator nor Qwen is needed for a clear acoustic decision.
    other.acoustic_tail_sum = -3.5;
    rig.speech.lock().unwrap().live_paths[2] = other;
    let clear = rig.send();
    assert_eq!(clear.words, ["the", "green", "car"]);
    assert_eq!(clear.qwen.live_qwen_calls, 0);
    assert!(!clear.qwen.qwen_scored && !clear.qwen.memo_hit);
    let json = replay::prediction_json(&clear);
    assert_eq!(json["live_qwen_skipped_margin"], 1);
    assert!(json.get("cache_hit_tokens").is_none());
    assert!(json.get("live_qwen_ms").is_none());
    rig.speech.lock().unwrap().live_paths[2].acoustic_tail_sum = -2.1;
    assert_eq!(rig.send().words, ["the", "red", "car"]);
    rig.speech.lock().unwrap().live_paths = vec![first, alias];
    let identical = rig.send();
    assert_eq!(identical.words, ["the", "green", "car"]);
    assert_eq!(identical.qwen.live_qwen_skipped_margin, 1);
    assert_eq!(rig.speech.lock().unwrap().forced, 0);
    assert_eq!(rig.cache.lock().unwrap().live, 2);
}

#[test]
fn live_scoring_cannot_replace_an_empty_acoustic_winner_with_words() {
    // One false wake, then silence. Whisper prefers "no words yet" in both
    // cases, by a wide lead or by less than the 1.5 nat margin.
    for (margin, blank, word) in [(0., -0.05, -6.), (1.5, -0.4, -1.3)] {
        let mut rig = Rig::default();
        rig.live(LiveRescoreConfig {
            margin_threshold: margin,
            ..Default::default()
        });
        rig.speech.lock().unwrap().live_paths =
            vec![beam(&[], blank), beam(&[0], word), beam(&[1], -7.)];
        for i in 0..4 {
            let p = rig.packet(if i == 0 { 1. } else { 0. }).unwrap();
            assert!(p.words.is_empty() && p.endpoint == Endpoint::None);
            assert_eq!(p.awake, i < 3, "four empty proposals cancel the wake");
        }
        assert_eq!(rig.cache.lock().unwrap().live, 0);
    }
}

#[test]
fn an_empty_rival_blocks_confidence_from_agreement_between_words() {
    let mut rig = Rig::default();
    rig.live(LiveRescoreConfig::default());
    let mut paths = vec![beam(&[0, 1], -1.3), beam(&[], -1.35), beam(&[0, 3], -1.7)];
    for path in &mut paths {
        path.hypothesis.token_logprobs.fill(-0.6);
    }
    rig.speech.lock().unwrap().live_paths = paths;
    for _ in 0..4 {
        // exp(-0.6) is below the 0.75 commitment threshold.
        let p = rig.send();
        assert_eq!((p.words.len(), p.stable), (2, 0));
    }
}

#[test]
fn a_margin_skip_still_compares_the_winner_with_the_display() {
    let mut rig = Rig::default();
    rig.live(LiveRescoreConfig {
        margin_threshold: 1.5,
        ..Default::default()
    });
    rig.cache.lock().unwrap().scores = vec![0.];
    assert_eq!(rig.send().words, ["the", "green", "car"]);
    // The displayed text left the beam, so no finished path contradicts
    // the new one. Forced Whisper scores do not favor the rewrite.
    rig.speech.lock().unwrap().live_paths =
        vec![beam(&[0, 3, 2], -2.3), beam(&[7, 3, 2, 8], -2.35)];
    let p = rig.send();
    assert_eq!(p.qwen.live_qwen_skipped_margin, 1);
    assert_eq!(p.words, ["the", "green", "car"]);
    assert_eq!(rig.speech.lock().unwrap().forced, 2);
}

#[test]
fn zero_margin_preserves_live_scoring_and_invalid_thresholds_are_rejected() {
    for threshold in [-0.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(LiveIncrementalRescorer::new(LiveRescoreConfig {
            margin_threshold: threshold,
            ..Default::default()
        })
        .is_err());
    }
    let mut rig = Rig::default();
    rig.live(LiveRescoreConfig::default());
    rig.speech.lock().unwrap().live_paths[1].acoustic_tail_sum = -20.;
    let ungated = rig.send();
    assert_eq!(ungated.qwen.live_qwen_calls, 1);
    assert_eq!(ungated.qwen.live_qwen_skipped_margin, 0);
    assert_eq!(rig.cache.lock().unwrap().live, 1);
}

#[test]
fn live_rewrites_use_joint_per_token_margin_and_rejection_cannot_vote_for_eos() {
    let mut rig = Rig::default();
    rig.turn(true);
    rig.live(LiveRescoreConfig::default());
    let first = rig.send();
    assert_eq!(first.words, ["the", "green", "car"]);
    assert_eq!(first.qwen.advanced_tokens, 5);
    assert!(rig.speech.lock().unwrap().capture);
    rig.stop(StopReason::Eos);
    // The score gain is 0.4 over three tail tokens and a stop, less than 0.15 each.
    rig.cache.lock().unwrap().scores = vec![-1., 0.];
    let rejected = rig.send();
    assert_eq!(rejected.words, first.words);
    assert_eq!(rejected.hold, 0);
    {
        let mut c = rig.cache.lock().unwrap();
        c.scores = vec![-2., 0.];
        c.memo = true;
    }
    let accepted = rig.send();
    assert_eq!(accepted.words, ["the", "red", "car"]);
    assert_eq!(rig.speech.lock().unwrap().forced, 0);
    let json = replay::prediction_json(&accepted);
    assert_eq!(json["memo_hit"], true);
    assert_eq!(json["cache_hit_tokens"], 5);
    assert!(json["live_qwen_ms"].is_number());
    rig.live(LiveRescoreConfig {
        hysteresis_delta: 1.5,
        ..Default::default()
    });
    rig.cache.lock().unwrap().scores = vec![0., -2.];
    assert_eq!(rig.send().words, accepted.words);
    rig.speech.lock().unwrap().live_paths.truncate(1);
    rig.cache.lock().unwrap().scores = vec![-2., 0.];
    assert_eq!(rig.send().words, accepted.words);
    assert_eq!(rig.speech.lock().unwrap().forced, 1);
    let c = rig.cache.lock().unwrap();
    assert_eq!(c.texts, ["the green car", "the red car"]);
    assert_eq!(c.sessions, 1);
}

#[test]
fn completed_word_throttle_ignores_reordering_and_unfinished_suffixes_until_eos() {
    let mut rig = Rig::new(1024, DecodePolicy::Unconstrained);
    rig.live(LiveRescoreConfig {
        word_boundary_only: true,
        ..Default::default()
    });
    rig.cache.lock().unwrap().scores = vec![-4., 0.];
    let first = rig.send();
    assert_eq!(first.words, ["the", "red", "car"]);
    {
        let mut s = rig.speech.lock().unwrap();
        s.live_paths.swap(0, 1);
        s.live_paths[1] = beam(&[0, 1, 2, 6], -2.);
    }
    let repeated = rig.send();
    assert!(!repeated.qwen.qwen_scored);
    assert_eq!(repeated.words, first.words);
    assert_eq!(rig.cache.lock().unwrap().live, 1);
    rig.speech.lock().unwrap().live_paths[0] = beam(&[0, 3, 2, 5], -2.);
    rig.cache.lock().unwrap().rollback = true;
    assert!(rig.send().qwen.rolled_back);
    rig.speech.lock().unwrap().live_paths[0] = beam(&[0, 3, 4, 5], -2.);
    rig.send();
    assert_eq!(rig.cache.lock().unwrap().live, 3);
    rig.stop(StopReason::Eos);
    rig.send();
    rig.send();
    assert_eq!(rig.cache.lock().unwrap().live, 4);
    rig.controller.rewind(true);
    rig.send();
    assert_eq!(rig.cache.lock().unwrap().live, 5);
}

#[test]
fn rollover_scoring_sums_both_proposals_and_drops_the_old_commit() {
    let mut rig = Rig::new(64, DecodePolicy::ConfLa3);
    rig.turn(true);
    rig.live(LiveRescoreConfig::default());
    for i in 0..3 {
        assert_eq!(rig.send().stable, if i == 2 { 2 } else { 0 });
    }
    let resets = rig.cache.lock().unwrap().resets;
    let rolled = rig.send();
    assert!(rolled.rolled);
    assert_eq!(
        (rolled.qwen.cache_hit_tokens, rolled.qwen.advanced_tokens),
        (5, 5)
    );
    let c = rig.cache.lock().unwrap();
    assert_eq!((c.resets, c.live), (resets + 1, 5));
    assert!(c.prefix.is_empty());
}

#[test]
fn live_and_turn_share_one_cache_while_live_only_keeps_the_stateless_endpoint() {
    let mut rig = Rig::default();
    rig.live(LiveRescoreConfig::default());
    rig.turn(true);
    rig.approach_release();
    assert_eq!(rig.cache.lock().unwrap().prefix, ["the", "green"]);
    let p = rig.send();
    let score = p.rescore.unwrap();
    assert_eq!(score.qwen.cache_hit_tokens, 5);
    assert_eq!(score.qwen.live_qwen_ms, p.qwen.live_qwen_ms);
    {
        let c = rig.cache.lock().unwrap();
        assert!(c.prefills.is_empty());
        assert_eq!((c.sessions, c.live, c.releases, c.cached), (1, 6, 1, 0));
    }
    rig.turn(false);
    rig.approach_release();
    let row = replay::prediction_json(&rig.send());
    assert!(row.get("cache_hit_tokens").is_some());
    assert!(row["rescore"].get("cache_hit_tokens").is_none());
    assert_eq!(rig.lm.calls.len(), 1);
    assert_eq!(rig.cache.lock().unwrap().cached, 0);
    rig.controller.set_rescorer(None);
    assert!(!rig.speech.lock().unwrap().capture);
}

#[test]
fn auxiliary_failure_disables_only_live_scoring_and_loss_of_device_poisons() {
    let mut rig = Rig::default();
    rig.turn(true);
    rig.live(LiveRescoreConfig::default());
    rig.cache.lock().unwrap().score_error =
        Some(BciError::LanguageModel("simulated LM fault".into()));
    let p = rig.send();
    assert_eq!(p.words, ["the", "green", "car"]);
    assert!(!rig.controller.live_qwen_enabled() && !rig.controller.poisoned());
    assert!(!rig.speech.lock().unwrap().capture);
    assert!(p.rescore_error.is_empty() && !p.qwen.qwen_scored);
    assert_eq!(
        replay::prediction_json(&p)["live_qwen_error"],
        "simulated LM fault"
    );
    rig.stop(StopReason::Eos);
    for _ in 0..4 {
        rig.send();
    }
    assert!(rig.send().rescore.is_some());
    assert_eq!(rig.cache.lock().unwrap().live, 1);
    rig.live(LiveRescoreConfig::default());
    rig.cache.lock().unwrap().score_error = Some(BciError::Backend("VK_ERROR_DEVICE_LOST".into()));
    assert!(matches!(rig.packet(1.), Err(BciError::DeviceLost(_))));
    assert!(rig.controller.poisoned());
}

#[test]
fn nonfinite_live_scores_fall_back_but_whisper_failures_invalidate_the_stream() {
    let mut rig = Rig::default();
    rig.live(LiveRescoreConfig {
        lambda: 0.,
        ..Default::default()
    });
    rig.cache.lock().unwrap().scores = vec![-100., 0.];
    let top = rig.send();
    assert_eq!(top.words, ["the", "green", "car"]);
    rig.cache.lock().unwrap().scores = vec![f64::NAN, 0.];
    let bad = rig.send();
    assert_eq!(bad.words, top.words);
    assert!(!bad.live_qwen_error.is_empty() && !bad.qwen.qwen_scored);
    assert!(!rig.controller.live_qwen_enabled() && !rig.controller.poisoned());
    rig.live(LiveRescoreConfig::default());
    {
        let mut s = rig.speech.lock().unwrap();
        s.live_paths = vec![beam(&[0, 3, 2], -2.)];
        s.fail_forced = true;
    }
    assert!(rig
        .packet(1.)
        .unwrap_err()
        .to_string()
        .contains("Whisper continuation failed"));
    assert!(rig.controller.poisoned());
}

#[test]
fn pooled_wordings_keep_the_strongest_path_and_divergent_paths_never_rejoin() {
    let mut rig = Rig::default();
    let mut live = LiveIncrementalRescorer::new(LiveRescoreConfig::default()).unwrap();
    let mut session = make_incremental_session(&mut rig.lm).unwrap();
    let mut rows = [
        beam(&[0, 1, 2], -2.),
        beam(&[0, 1, 2], 1.),
        beam(&[7, 1, 2], -1.9),
        beam(&[7, 3, 2], -1.8),
        beam(&[7, 4], 1.),
    ];
    rows[4].hypothesis.stop = Some(StopReason::Budget);
    for p in &mut rows {
        p.hypothesis.token_logprobs.fill(-5.);
    }
    rig.cache.lock().unwrap().scores = vec![0., 0.];
    let mut select = |candidates: &[LiveBeamCandidate]| {
        live.select(
            session.as_mut(),
            candidates,
            &tokenizer(),
            &SearchPolicy::default(),
            None,
            &mut QwenTelemetry::default(),
        )
    };
    let pick = select(&rows).unwrap().unwrap().hypothesis;
    assert_eq!(pick.token_ids, [7, 1, 2]);
    assert_eq!(
        rig.cache.lock().unwrap().texts,
        ["the green car", "the red car"]
    );
    let mass = (-2.0_f64).exp() + (-1.9_f64).exp();
    let log_prob = (mass / (mass + (-1.8_f64).exp())).ln() as f32;
    assert_eq!(pick.token_logprobs, [0., log_prob, log_prob]);
    assert!(
        !select(&rows[..1])
            .unwrap()
            .unwrap()
            .bypass_acoustic_hysteresis
    );
    assert!(select(&rows[4..]).unwrap().is_none());
    assert_eq!(rig.cache.lock().unwrap().live, 1);
    rows[0].hypothesis.token_logprobs[0] = f32::INFINITY;
    assert!(select(&rows).is_err());
    rows[0].hypothesis.token_logprobs.clear();
    assert!(select(&rows).is_err());
}

#[test]
fn unsupported_incremental_lm_and_invalid_config_do_not_break_stateless_scoring() {
    let mut rig = Rig::default();
    rig.lm.cache = None;
    assert!(rig
        .controller
        .set_incremental_qwen(true, Some(&mut rig.lm))
        .is_err());
    assert!(rig
        .controller
        .set_live_qwen_rescore(Some(LiveRescoreConfig::default()), Some(&mut rig.lm))
        .is_err());
    assert!(!rig.speech.lock().unwrap().capture);
    rig.approach_release();
    assert!(rig.send().rescore.is_some());
    assert_eq!(rig.lm.calls.len(), 1);
    for (lambda, hysteresis_delta) in [(f64::NAN, 0.), (0., -1.), (-1., 0.), (0., f64::INFINITY)] {
        assert!(LiveIncrementalRescorer::new(LiveRescoreConfig {
            lambda,
            hysteresis_delta,
            ..Default::default()
        })
        .is_err());
    }
}

impl Rig {
    fn extras(&mut self, extras: TurnRescoreExtras) {
        self.scorer = TurnRescorer::new_with_extras(
            self.controller.engine_mut().backend(),
            &self.lm,
            TurnRescoreConfig::qwen08b(),
            extras,
        )
        .unwrap();
        self.controller.set_rescorer(Some(&self.scorer));
    }
}

#[test]
fn adaptive_drafts_reuse_one_encode_and_escalate_only_low_confidence_tails() {
    for width in [3, 5, 8] {
        for chain in [false, true] {
            let mut rig = Rig::new(1024, DecodePolicy::Unconstrained);
            rig.controller.engine_mut().set_live_chaining(chain);
            rig.live(LiveRescoreConfig {
                escalation_beam: width,
                escalation_margin: 1.5,
                delay_terminal_collection: true,
                ..Default::default()
            });
            rig.cache.lock().unwrap().scores = vec![-8., 0.];
            assert!(!rig.packet(0.).unwrap().awake);
            assert!(rig.speech.lock().unwrap().capture_log.is_empty());
            rig.speech.lock().unwrap().live_paths[0]
                .hypothesis
                .token_logprobs[2] = -1.5;
            let fast = rig.send();
            assert_eq!(fast.words, ["the", "green", "car"]);
            assert_eq!(fast.qwen.live_greedy_fast_paths, 1);
            assert_eq!(fast.qwen.live_escalations, 0);
            assert_eq!(rig.cache.lock().unwrap().live, 0);
            rig.speech.lock().unwrap().live_paths[0]
                .hypothesis
                .token_logprobs[2] = -1.51;
            let escalated = rig.send();
            assert_eq!(escalated.words, ["the", "red", "car"]);
            assert_eq!(escalated.qwen.live_qwen_calls, 1);
            assert_eq!(replay::prediction_json(&escalated)["live_escalations"], 1);
            assert_eq!(escalated.qwen.live_greedy_fast_paths, 0);
            rig.speech.lock().unwrap().live_paths[0]
                .hypothesis
                .token_logprobs[2] = -0.1;
            let next = rig.send();
            assert_eq!(next.qwen.live_greedy_fast_paths, 1);
            let state = rig.speech.lock().unwrap();
            assert!(!state.capture);
            assert_eq!(
                state.capture_log,
                [(1, false), (1, false), (width, true), (1, false)]
            );
            assert_eq!(state.packets.len(), 4);
            assert_eq!(state.drafts[1], (1, vec![0, 1, 2]));
            assert_eq!(state.drafts[2], (width, vec![]));
            assert_eq!(state.chains, if chain { 2 } else { 0 });
        }
    }
}

#[test]
fn delayed_capture_starts_on_the_first_nonempty_winner_and_resets_at_release() {
    let mut rig = Rig::default();
    rig.live(LiveRescoreConfig {
        delay_terminal_collection: true,
        ..Default::default()
    });
    rig.cache.lock().unwrap().scores = vec![-8., 0.];
    let first = rig.speech.lock().unwrap().live_paths[0].clone();
    rig.speech.lock().unwrap().live_paths[0] = beam(&[], 0.);
    for _ in 0..3 {
        assert!(rig.send().words.is_empty());
    }
    assert_eq!(rig.cache.lock().unwrap().live, 0);
    rig.speech.lock().unwrap().live_paths[0] = first;
    assert_eq!(rig.send().words, ["the", "red", "car"]);
    assert_eq!(
        rig.speech.lock().unwrap().capture_log,
        [(3, false), (3, false), (3, false), (3, false), (3, true)]
    );
    rig.stop(StopReason::Eos);
    let mut released = false;
    for _ in 0..8 {
        if rig.send().endpoint == Endpoint::Eos {
            released = true;
            break;
        }
    }
    assert!(released);
    assert!(!rig.speech.lock().unwrap().capture);
    rig.speech.lock().unwrap().live_paths[0] = beam(&[], 0.);
    assert!(rig.send().words.is_empty());
    assert_eq!(
        rig.speech.lock().unwrap().capture_log.last(),
        Some(&(3, false))
    );
}

#[test]
fn finalized_text_only_enters_the_two_turn_ring_and_rewind_clears_it() {
    let mut rig = Rig::default();
    rig.extras(TurnRescoreExtras {
        truecase_and_question: true,
        cross_turn_context_turns: 2,
        user_lexicon: vec!["Green Car".into(), "Red Car".into()],
        ..Default::default()
    });
    rig.live(LiveRescoreConfig {
        truecase_and_question: true,
        cross_turn_context_turns: 2,
        ..Default::default()
    });
    for i in 0..4 {
        rig.cache.lock().unwrap().scores = if i % 2 == 0 {
            vec![-6., 0.]
        } else {
            vec![0., -6.]
        };
        rig.approach_release();
        let prediction = rig.send();
        assert_eq!(prediction.endpoint, Endpoint::Eos);
        let score = prediction.rescore.unwrap();
        assert_eq!(score.qwen.cross_turn_context_turns, Some(i.min(2)));
        assert_eq!(replay::score_json(&score)["question_scoring"], true);
        assert_eq!(
            score.winning_text,
            if i % 2 == 0 {
                "the red car"
            } else {
                "the green car"
            }
        );
    }
    {
        let cache = rig.cache.lock().unwrap();
        assert_eq!(cache.prior.len(), 4);
        assert!(cache.prior[0].0.is_empty());
        assert_eq!(cache.prior[1].0, ["the Red Car"]);
        assert_eq!(cache.prior[2].0, ["the Red Car", "the Green Car"]);
        assert_eq!(cache.prior[3].0, ["the Green Car", "the Red Car"]);
        assert_eq!(cache.texts, ["the Green Car", "the Red Car"]);
        assert!(cache.punct.contains(&(false, true)));
        assert!(cache.punct.contains(&(true, true)));
    }
    rig.controller.reset(3).unwrap();
    rig.send();
    assert!(rig.cache.lock().unwrap().prior.last().unwrap().0.is_empty());
}

#[test]
fn pass2_studio_uses_full_preroll_and_chained_packets_once() {
    let mut rig = Rig::default();
    rig.extras(TurnRescoreExtras {
        pass2_union_beam: 8,
        ..Default::default()
    });
    {
        let mut s = rig.speech.lock().unwrap();
        s.revision_candidates = s.candidates.clone();
    }
    assert!(!rig.packet(0.).unwrap().awake);
    rig.approach_release();
    let p = rig.send();
    let score = p.rescore.unwrap();
    assert_eq!(replay::score_json(&score)["pass2_union_candidates"], 2);
    let state = rig.speech.lock().unwrap();
    assert_eq!(state.pass2_search.len(), 1);
    assert_eq!(state.pass2_search[0], (state.packets.concat(), 112, 3, 8));
    assert!(state.forced_live.is_empty() && state.forced_revision.is_empty());
}

#[test]
fn history_is_primed_on_wake_even_without_live_scoring_or_an_escalation() {
    for adaptive in [false, true] {
        let mut rig = Rig::default();
        rig.extras(TurnRescoreExtras {
            cross_turn_context_turns: 1,
            ..Default::default()
        });
        if adaptive {
            rig.live(LiveRescoreConfig {
                escalation_beam: 8,
                escalation_margin: 10.,
                cross_turn_context_turns: 1,
                ..Default::default()
            });
        }
        for _ in 0..11 {
            assert!(!rig.packet(0.).unwrap().awake);
        }
        assert!(rig.cache.lock().unwrap().prior.is_empty());
        rig.cache.lock().unwrap().scores = vec![0., -6.];
        rig.approach_release();
        assert_eq!(rig.cache.lock().unwrap().prior.len(), 1);
        let endpoint = rig.send();
        assert_eq!(endpoint.endpoint, Endpoint::Eos);
        let prior = endpoint.rescore.unwrap().result.winning_text;
        rig.send();
        let trace = rig.cache.lock().unwrap();
        assert_eq!(trace.prior.len(), 2);
        assert_eq!(trace.prior[1].0, [prior]);
        assert_eq!(trace.live, 0);
    }
}
