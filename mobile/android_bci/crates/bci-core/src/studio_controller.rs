//! Autonomous Studio conversation state. EOF is metadata. A turn is only
//! released by an EOS hold or a verified quiet stop.
#![forbid(unsafe_code)]
mod gate;
mod window;
pub use gate::{ConversationGate, Observation};
pub use window::ConversationWindow;

use crate::tokenizer::{candidate_words, join_words, Words};
use crate::{
    invalid, require, validate_spikes, BciError, DecodeOutput, DecodePolicy, EncoderChunkResult,
    LiveIncrementalRescorer, LiveRescoreConfig, LiveRescoreDecision, Qwen35Backend, Qwen35Format,
    QwenTelemetry, Result, RevisionInput, SearchPolicy, StopReason, StreamingSession,
    TurnRescoreOutput, TurnRescorer,
};
use std::borrow::BorrowMut;
use std::collections::VecDeque;
use std::time::Instant;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum Endpoint {
    #[default]
    None,
    Eos,
    Quiet,
}
#[derive(Debug, Default, Clone)]
pub struct ConversationPrediction {
    pub score: f32,
    pub fired: bool,
    pub awake: bool,
    pub gate_only_calls: u64,
    pub woke: bool,
    pub rolled: bool,
    pub refreshed: bool,
    pub words: Words,
    pub stable: usize,
    pub hold: usize,
    pub hold_goal: usize,
    pub endpoint: Endpoint,
    pub rescore: Option<TurnRescoreOutput>,
    pub rescore_error: String,
    pub qwen: QwenTelemetry,
    pub live_qwen_error: String,
    pub encode_ms: f64,
    pub decode_ms: f64,
    pub gpu_ms: f64,
}
impl ConversationPrediction {
    fn account_encoder(&mut self, chunk: &EncoderChunkResult) {
        self.encode_ms += chunk.encode_ms;
        self.gpu_ms += chunk.gpu_ms;
    }
    fn account_decoder(&mut self, output: &DecodeOutput) {
        self.decode_ms += output.decode_ms;
        self.encode_ms += output.encode_ms;
        self.gpu_ms += output.gpu_ms;
    }
}

#[derive(Debug, Clone)]
pub struct StudioOptions {
    pub beam: u32,
    pub max_tokens: u32,
    pub threshold: f32,
    pub long_hold: bool,
    pub policy: DecodePolicy,
    pub allow_unseen_days: bool,
}
impl Default for StudioOptions {
    fn default() -> Self {
        Self {
            beam: 1,
            max_tokens: 48,
            threshold: 0.35,
            long_hold: true,
            policy: DecodePolicy::ConfLa3,
            allow_unseen_days: false,
        }
    }
}

/// Half-open playback slices, represented as (start, count) pairs. Only
/// multi-donor same-day silence loses its final 40 bins per segment.
pub fn playback_slices(
    kind: &str,
    day: i32,
    bins: usize,
    segments: &[usize],
) -> Result<Vec<(usize, usize)>> {
    if bins == 0 || day < -1 {
        return Err(invalid("invalid Studio clip"));
    }
    let trim = kind == "silence" && day >= 0 && segments.len() > 1;
    let mut result = Vec::new();
    let mut start = 0;
    for &count in segments {
        if count == 0 || count > bins - start {
            return Err(invalid("bad Studio segment boundary"));
        }
        if trim && count >= 56 {
            result.push((start, count - 40));
        }
        start += count;
    }
    if !segments.is_empty() && start != bins {
        return Err(invalid("incomplete Studio segment table"));
    }
    if !trim {
        result.push((0, bins));
    }
    Ok(result)
}

fn stopped(reason: StopReason) -> bool {
    matches!(reason, StopReason::Wait | StopReason::Eos)
}

// A backend can pass a Vulkan error through its LM wrapper. Preserve the
// typed fatal error across the C and JNI boundaries in that case as well.
fn classify_auxiliary(error: BciError) -> BciError {
    match error {
        BciError::Backend(s) | BciError::LanguageModel(s) if s.contains("VK_ERROR_DEVICE_LOST") => {
            BciError::DeviceLost(s)
        }
        other => other,
    }
}

fn auxiliary_error(error: BciError) -> String {
    match error {
        BciError::InvalidArgument(s)
        | BciError::PackValidation(s)
        | BciError::Backend(s)
        | BciError::LanguageModel(s) => s,
        other => other.to_string(),
    }
}

struct RecordingPart {
    day: i32,
    spikes: Vec<f32>,
    day_start: usize,
}

struct Proposal {
    words: Words,
    stable: usize,
    stop: StopReason,
    capped: bool,
}

#[derive(Default)]
struct Context {
    encoded: usize,
    nonblank: Vec<f32>,
    // Keep exactly the current window, including masked/batched preroll.
    // With retained frontend activations no neural copy is needed.
    recording: Option<Vec<f32>>,
    mixed_calibration: bool,
}
impl Context {
    fn clear(&mut self) {
        self.encoded = 0;
        self.nonblank.clear();
        self.mixed_calibration = false;
        if let Some(recording) = &mut self.recording {
            recording.clear();
        }
    }
    fn append(
        &mut self,
        engine: &mut StreamingSession,
        spikes: &[f32],
        day_start: usize,
        timing: &mut ConversationPrediction,
    ) -> Result<()> {
        let count = (spikes.len() / engine.manifest().in_channels as usize) as u32;
        let output = if count > 16 {
            engine.append_preroll(spikes, count)?
        } else {
            engine.append(spikes, count, false)?
        };
        self.record(&output, spikes, day_start, timing);
        Ok(())
    }

    fn record(
        &mut self,
        output: &EncoderChunkResult,
        spikes: &[f32],
        day_start: usize,
        timing: &mut ConversationPrediction,
    ) {
        timing.account_encoder(output);
        if let Some(recording) = &mut self.recording {
            recording.extend_from_slice(spikes);
        }
        self.encoded += output.ctc_nonblank_prob_fp32.len();
        self.nonblank
            .extend_from_slice(&output.ctc_nonblank_prob_fp32[day_start..]);
        if self.nonblank.len() > 32 {
            self.nonblank.drain(..self.nonblank.len() - 32);
        }
    }
}

/// The engine can be owned by an Android handle or borrowed by a replay.
/// The language model is supplied for each step so it can be replaced or
/// dropped mid-stream without moving or resetting the live engine.
pub struct StudioController<E: BorrowMut<StreamingSession> = StreamingSession> {
    // Taken only by into_engine, after disabling any active capture.
    engine: Option<E>,
    options: StudioOptions,
    capacity: usize,
    overlap: usize,
    budget: u32,
    context: Context,
    gate: ConversationGate,
    history: VecDeque<RecordingPart>,
    preroll: Vec<f32>,
    display: SearchPolicy,
    day: Option<i32>,
    bound_day: Option<i32>,
    window: ConversationWindow,
    poisoned: bool,
    rescore_disabled: bool,
    rescorer: Option<TurnRescorer>,
    live: Option<LiveIncrementalRescorer>,
    prefetched_hold: bool,
    preserve_digits: bool,
    terminal_ready: bool,
    finalized: VecDeque<String>,
    applied_context: Option<(u32, Qwen35Format)>,
}
pub type RescoreContext<'a> = (&'a TurnRescorer, &'a mut dyn Qwen35Backend);

impl<E: BorrowMut<StreamingSession>> Drop for StudioController<E> {
    fn drop(&mut self) {
        // A replay can reuse the engine for an acoustic control and reuse
        // the prefix allocation for its next scored clip.
        if self.live.is_some() {
            self.engine_mut().set_capture_live_nbest(false);
        }
    }
}

impl<E: BorrowMut<StreamingSession>> StudioController<E> {
    pub fn new(engine: E, options: StudioOptions) -> Result<Self> {
        let model = engine.borrow();
        let capacity = model.manifest().neural_capacity as usize / 16 * 16;
        let available = model.manifest().cache_size - model.tokenizer().prefix_tokens.len() as u32;
        let budget = options.max_tokens.min(available);
        if capacity < 16
            || budget == 0
            || !(1..=16).contains(&options.beam)
            || !(0.0..=1.0).contains(&options.threshold)
        {
            return Err(invalid("invalid Studio options"));
        }
        Ok(Self {
            engine: Some(engine),
            capacity,
            overlap: (capacity / 16 - 1).min(12),
            budget,
            gate: ConversationGate::new(options.long_hold),
            context: Context::default(),
            history: VecDeque::new(),
            preroll: Vec::new(),
            display: SearchPolicy::new(options.policy),
            options,
            day: None,
            bound_day: None,
            window: ConversationWindow::default(),
            poisoned: false,
            rescore_disabled: false,
            rescorer: None,
            live: None,
            prefetched_hold: false,
            preserve_digits: false,
            terminal_ready: false,
            finalized: VecDeque::new(),
            applied_context: None,
        })
    }
    pub fn engine(&self) -> &StreamingSession {
        self.engine.as_ref().unwrap().borrow()
    }
    pub fn engine_mut(&mut self) -> &mut StreamingSession {
        self.engine.as_mut().unwrap().borrow_mut()
    }
    pub fn into_engine(mut self) -> E {
        self.disable_live();
        self.engine.take().unwrap()
    }
    pub fn poisoned(&self) -> bool {
        self.poisoned
    }
    pub fn poison(&mut self) {
        self.poisoned = true;
    }
    pub fn speaking(&self) -> bool {
        self.gate.speaking()
    }
    pub fn encoded_bins(&self) -> usize {
        self.context.encoded
    }
    pub fn history_size(&self) -> usize {
        self.history.len()
    }
    pub fn bound_day(&self) -> Option<i32> {
        self.bound_day
    }
    pub fn rescore_disabled(&self) -> bool {
        self.rescore_disabled
    }
    pub fn enable_rescore(&mut self) {
        self.rescore_disabled = false;
    }
    pub fn set_preserve_digits(&mut self, enabled: bool) {
        self.preserve_digits = enabled;
    }

    pub fn set_rescorer(&mut self, scorer: Option<&TurnRescorer>) {
        if let (Some(current), Some(next)) = (&self.rescorer, scorer) {
            if current.same_session(next) {
                return;
            }
        }
        self.disable_live();
        self.prefetched_hold = false;
        self.finalized.clear();
        self.applied_context = None;
        self.preserve_digits = scorer.is_some_and(TurnRescorer::preserve_digits);
        let retain = scorer.is_some_and(|s| s.extras().pass2_union_beam > 0)
            && !self.engine().config().reuse_frontend;
        if !retain {
            self.context.recording = None;
        } else {
            self.context.recording.get_or_insert_with(Vec::new);
        }
        self.rescorer = scorer.cloned();
        if scorer.is_some() {
            self.enable_rescore();
        }
    }

    pub fn set_incremental_qwen(
        &mut self,
        enabled: bool,
        lm: Option<&mut dyn Qwen35Backend>,
    ) -> Result<()> {
        if let Some(scorer) = &self.rescorer {
            if enabled != scorer.incremental_enabled() {
                let lm =
                    lm.ok_or_else(|| invalid("Enable a Qwen model before incremental scoring"))?;
                scorer.configure_incremental(lm, enabled, self.live.is_some())?;
                self.prefetched_hold = false;
            } else if let Some(lm) = lm {
                scorer.ensure_session(lm)?;
            }
        } else if enabled {
            return Err(invalid("Enable a Qwen model before incremental scoring"));
        }
        Ok(())
    }

    pub fn live_qwen_enabled(&self) -> bool {
        self.live.is_some()
    }

    fn disable_live(&mut self) {
        if self.live.take().is_some() {
            self.engine_mut().set_capture_live_nbest(false);
            if let Some(scorer) = &self.rescorer {
                scorer.disable_live();
            }
        }
    }

    pub fn set_live_qwen_rescore(
        &mut self,
        config: Option<LiveRescoreConfig>,
        lm: Option<&mut dyn Qwen35Backend>,
    ) -> Result<()> {
        let Some(config) = config else {
            self.disable_live();
            return Ok(());
        };
        let (Some(scorer), Some(lm)) = (&self.rescorer, lm) else {
            return Err(invalid("Live Qwen requires an active Qwen model"));
        };
        let next = self.prepare_live(config, scorer)?;
        scorer.configure_incremental(lm, scorer.incremental_enabled(), true)?;
        self.live = Some(next);
        self.reset_capture();
        Ok(())
    }

    fn prepare_live(
        &self,
        config: LiveRescoreConfig,
        scorer: &TurnRescorer,
    ) -> Result<LiveIncrementalRescorer> {
        if !(matches!(self.options.beam, 3 | 5 | 8)
            || (self.options.beam == 1 && config.escalation_beam > 0))
        {
            return Err(invalid(
                "Live Qwen requires Beam-3, 5, 8 or adaptive greedy",
            ));
        }
        Ok(LiveIncrementalRescorer::new(config)?
            .with_language_options(&scorer.extras().user_lexicon, scorer.preserve_digits()))
    }

    /// Install a new set of options on the same model. Complete validation
    /// and all fallible cache allocation before detaching the old settings.
    pub fn install_rescorer(
        &mut self,
        scorer: &TurnRescorer,
        lm: &mut dyn Qwen35Backend,
        incremental: bool,
        config: Option<LiveRescoreConfig>,
    ) -> Result<()> {
        let next = config.map(|c| self.prepare_live(c, scorer)).transpose()?;
        scorer.configure_incremental(lm, incremental, next.is_some())?;
        self.set_rescorer(Some(scorer));
        self.live = next;
        self.reset_capture();
        Ok(())
    }

    fn draft_beam(&self) -> u32 {
        if self
            .live
            .as_ref()
            .is_some_and(|live| live.config().escalation_beam > 0)
        {
            1
        } else {
            self.options.beam
        }
    }

    fn reset_capture(&mut self) {
        if let Some(live) = &self.live {
            let config = live.config();
            self.terminal_ready = !config.delay_terminal_collection;
            let capture = self.terminal_ready && config.escalation_beam == 0;
            self.engine_mut().set_capture_live_nbest(capture);
        }
    }

    fn context_limit(&self) -> u32 {
        self.live
            .as_ref()
            .map_or(0, |s| s.config().cross_turn_context_turns)
            .max(
                self.rescorer
                    .as_ref()
                    .map_or(0, |s| s.extras().cross_turn_context_turns),
            )
    }

    fn apply_context(&mut self, count: u32, format: Qwen35Format) -> Result<()> {
        let Some(scorer) = &self.rescorer else {
            return Ok(());
        };
        if count == 0 {
            if self.applied_context.take().is_some() {
                scorer.reset_turn();
            }
            return Ok(());
        }
        if self.applied_context == Some((count, format)) {
            return Ok(());
        }
        let previous: Vec<_> = self
            .finalized
            .iter()
            .skip(self.finalized.len().saturating_sub(count as usize))
            .cloned()
            .collect();
        scorer.set_conversation_context(&previous, format)?;
        self.applied_context = Some((count, format));
        Ok(())
    }

    /// Prime only on an awake proposal, including the first one after
    /// rollover. Idle gate restarts must never replay language-model work.
    fn prime_context(&mut self, timing: &mut ConversationPrediction) -> Result<()> {
        let Some(scorer) = &self.rescorer else {
            return Ok(());
        };
        let (count, format) = if let Some(live) = &self.live {
            (live.config().cross_turn_context_turns, live.config().format)
        } else {
            (
                scorer.extras().cross_turn_context_turns,
                scorer.config().format,
            )
        };
        if count == 0 {
            return Ok(());
        }
        match self
            .apply_context(count, format)
            .map_err(classify_auxiliary)
        {
            Ok(()) => {
                if self.live.is_some() {
                    timing.qwen.cross_turn_context_turns =
                        Some(self.finalized.len().min(count as usize) as u32);
                }
            }
            Err(error @ BciError::DeviceLost(_)) => return Err(error),
            Err(error) => {
                // An auxiliary prefill failure cannot invalidate the
                // acoustic draft. Turn-end scoring gets an independent retry.
                self.reset_incremental_turn();
                if self.live.is_some() {
                    timing.live_qwen_error = auxiliary_error(error);
                    self.disable_live();
                }
            }
        }
        Ok(())
    }

    fn remember_endpoint(&mut self, result: &ConversationPrediction) {
        let n = self.context_limit() as usize;
        if n == 0 || result.endpoint == Endpoint::None {
            return;
        }
        let text = result
            .rescore
            .as_ref()
            .map_or_else(|| join_words(&result.words), |s| s.winning_text.clone());
        if !text.is_empty() {
            self.finalized.push_back(text);
            while self.finalized.len() > n {
                self.finalized.pop_front();
            }
        }
    }

    fn reset_incremental_turn(&mut self) {
        self.applied_context = None;
        self.prefetched_hold = false;
        if let Some(live) = &mut self.live {
            live.reset_turn();
        }
        if let Some(scorer) = &self.rescorer {
            scorer.reset_turn();
        }
    }

    fn known_day(&self, day: i32) -> bool {
        day == -1
            || day >= 0
                && (self.options.allow_unseen_days
                    || self.engine().manifest().day_affines.day_ids.contains(&day))
    }
    pub fn rewind(&mut self, preserve_quiet_context: bool) {
        self.reset_incremental_turn();
        self.finalized.clear();
        self.reset_capture();
        if !preserve_quiet_context || self.day.is_some() || self.speaking() {
            self.history.clear();
        }
        self.day = None;
        self.bound_day = None;
        self.context.clear();
        self.display.reset();
        self.gate = ConversationGate::new(self.options.long_hold);
        self.window = ConversationWindow::default();
    }
    pub fn reset(&mut self, day: i32) -> Result<()> {
        if !self.known_day(day) {
            return Err(invalid("unknown Studio day"));
        }
        self.poisoned = true;
        self.rewind(false);
        self.engine_mut()
            .reset_with_options(day, true, false, false)?;
        self.day = Some(day);
        self.bound_day = Some(day);
        self.poisoned = false;
        Ok(())
    }

    fn restart(
        &mut self,
        day: i32,
        mut limit: usize,
        timing: &mut ConversationPrediction,
        incoming: Option<&RecordingPart>,
    ) -> Result<()> {
        self.reset_incremental_turn();
        let engine = self.engine.as_mut().unwrap().borrow_mut();
        engine.reset_with_options(day, true, self.gate.speaking(), false)?;
        self.day = Some(day);
        self.bound_day = Some(day);
        self.context.clear();
        self.display.reset();
        if let Some(packet) = incoming {
            limit = if packet.day_start > 0 {
                0
            } else {
                limit.saturating_sub(1)
            };
        }
        // Only the contiguous suffix belongs to the new context. In
        // particular A-B-A must not concatenate two disjoint recordings of A.
        let retained = self
            .history
            .iter()
            .rev()
            .take(limit)
            .take_while(|p| p.day == day)
            .count();
        let first = self.history.len() - retained;
        if let Some(packet) = incoming.filter(|_| retained > 0 && engine.can_batch_preroll()) {
            let c = engine.manifest().in_channels as usize;
            self.preroll.clear();
            self.preroll.reserve(144 * c);
            for previous in self.history.range(first..) {
                if previous.spikes.len() != 16 * c {
                    return Err(invalid("cannot continue a partial Studio quantum"));
                }
                self.preroll.extend_from_slice(&previous.spikes);
            }
            self.preroll.extend_from_slice(&packet.spikes);
            return self.context.append(
                engine,
                &self.preroll,
                self.history[first].day_start,
                timing,
            );
        }
        for previous in self.history.range(first..) {
            self.context
                .append(engine, &previous.spikes, previous.day_start, timing)?;
        }
        if let Some(packet) = incoming {
            self.context
                .append(engine, &packet.spikes, packet.day_start, timing)?;
        }
        Ok(())
    }

    fn prefill_during_hold(&mut self, result: &ConversationPrediction) -> Result<()> {
        let Some(scorer) = &self.rescorer else {
            return Ok(());
        };
        if self.live.is_some()
            || self.prefetched_hold
            || !self.speaking()
            || result.endpoint != Endpoint::None
            || result.hold_goal == 0
            || result.hold != result.hold_goal - 1
            || !scorer.incremental_enabled()
        {
            return Ok(());
        }
        let words = candidate_words(
            &self.engine().tokenizer().text(&self.display.committed)?,
            self.preserve_digits,
        );
        if !words.is_empty() {
            let (limit, format) = (
                scorer.extras().cross_turn_context_turns,
                scorer.config().format,
            );
            if let Err(error) = self
                .apply_context(limit, format)
                .map_err(classify_auxiliary)
            {
                if matches!(error, BciError::DeviceLost(_)) {
                    return Err(error);
                }
                self.reset_incremental_turn();
                return Ok(());
            }
            let scorer = self.rescorer.as_ref().expect("checked above");
            // Latch the attempt, including a broken hold or failed speculation.
            self.prefetched_hold = true;
            match scorer.prefill_prefix(&words).map_err(classify_auxiliary) {
                Err(error @ BciError::DeviceLost(_)) => return Err(error),
                Err(_) => {
                    scorer.reset_turn();
                    self.applied_context = None;
                }
                Ok(()) => {}
            }
        }
        Ok(())
    }

    fn live_decision(
        &mut self,
        timing: &mut ConversationPrediction,
    ) -> Result<Option<LiveRescoreDecision>> {
        let Some(live) = &mut self.live else {
            return Ok(None);
        };
        let scorer = self
            .rescorer
            .as_ref()
            .expect("live scoring requires a model");
        let engine = self.engine.as_mut().unwrap().borrow_mut();
        let tokenizer = engine.shared_tokenizer();
        let candidates = engine.last_live_candidates();
        let display = &self.display;
        let mut score_previous = || {
            let tail = display.uncommitted();
            let start = Instant::now();
            let mean = engine.score_tail(&display.committed, tail)?;
            timing.decode_ms += start.elapsed().as_secs_f64() * 1000.;
            Ok(mean * (tail.len() + 1) as f64)
        };
        let result = scorer.with_session(|session| {
            live.select(
                session,
                &candidates,
                &tokenizer,
                display,
                Some(&mut score_previous),
                &mut timing.qwen,
            )
        });
        match result.map_err(classify_auxiliary) {
            Ok(decision) => Ok(decision),
            // Forced Whisper lookups can mutate acoustic state. Only an
            // auxiliary failure may fall back to the original hypothesis.
            Err(error @ BciError::DeviceLost(_)) => Err(error),
            Err(error) if !engine.is_ready() => Err(error),
            Err(error) => {
                timing.live_qwen_error = auxiliary_error(error);
                scorer.reset_turn();
                self.applied_context = None;
                self.disable_live();
                Ok(None)
            }
        }
    }

    /// The first nonempty ordinary beam is repeated once with capture so
    /// delaying terminal collection cannot change that arrival's LM decision.
    /// Adaptive mode always drafts without capture and reuses the same source.
    fn select_proposal(
        &mut self,
        hyp: &mut DecodeOutput,
        timing: &mut ConversationPrediction,
    ) -> Result<Option<LiveRescoreDecision>> {
        let Some(config) = self.live.as_ref().map(|s| s.config()) else {
            return Ok(None);
        };
        let adaptive = config.escalation_beam > 0;
        let opening = !self.terminal_ready;
        if opening {
            let text = self.engine().tokenizer().text(&hyp.token_ids)?;
            self.terminal_ready = !candidate_words(&text, self.preserve_digits).is_empty();
        }
        if adaptive {
            require(
                hyp.token_ids.starts_with(&self.display.committed)
                    && hyp.token_ids.len() == hyp.token_logprobs.len()
                    && hyp.token_logprobs.iter().all(|x| x.is_finite()),
                "Invalid greedy prefix or confidence",
            )?;
            // Positive margin is a surprisal threshold. Already committed
            // tokens cannot trigger another expensive search.
            let low = hyp.token_logprobs[self.display.committed.len()..]
                .iter()
                .any(|&lp| -f64::from(lp) > config.escalation_margin)
                || hyp.stop == Some(StopReason::Budget);
            if !self.terminal_ready || !low {
                timing.qwen.live_greedy_fast_paths += 1;
                // A greedy choice can change the displayed text without
                // refreshing the live LM's word-boundary memo.
                self.live.as_mut().unwrap().reset_turn();
                return Ok(None);
            }
            timing.qwen.live_escalations += 1;
        } else if !self.terminal_ready {
            return Ok(None);
        }
        let decision = (|| {
            if opening || adaptive {
                let width = if adaptive {
                    config.escalation_beam
                } else {
                    self.options.beam
                };
                let engine = self.engine.as_mut().unwrap().borrow_mut();
                engine.set_capture_live_nbest(true);
                *hyp = engine.decode(&self.display.committed, width, self.budget, false)?;
                timing.account_decoder(hyp);
            }
            self.live_decision(timing)
        })();
        // Some backends release their terminal storage when capture stops.
        // Always copy/consume candidates first, even after a chained draft.
        if adaptive || decision.is_err() {
            self.engine_mut().set_capture_live_nbest(false);
        }
        decision
    }

    fn propose(
        &mut self,
        timing: &mut ConversationPrediction,
        chained: Option<DecodeOutput>,
    ) -> Result<Proposal> {
        self.prime_context(timing)?;
        let beam = self.draft_beam();
        let mut hyp = match chained {
            Some(hyp) => hyp,
            None => self
                .engine
                .as_mut()
                .unwrap()
                .borrow_mut()
                .decode_with_draft(
                    &self.display.committed,
                    beam,
                    self.budget,
                    false,
                    self.display.uncommitted(),
                )?,
        };
        timing.account_decoder(&hyp);
        let (mut accepted, mut bypass) = (true, false);
        if let Some(decision) = self.select_proposal(&mut hyp, timing)? {
            hyp = decision.hypothesis;
            accepted = decision.accepted_rewrite;
            bypass = decision.bypass_acoustic_hysteresis;
        }
        let engine = self.engine.as_mut().unwrap().borrow_mut();
        let stop = hyp.stop.unwrap_or(StopReason::None);
        let capped = !stopped(stop) || hyp.token_ids.len() >= self.budget as usize;
        if accepted && !capped && bypass {
            self.display
                .update_with_scorer(&hyp, false, engine.tokenizer(), None)?;
        } else if accepted && !capped {
            let committed = self.display.committed.clone();
            let tokenizer = engine.shared_tokenizer();
            self.display.update(&hyp, false, &tokenizer, |tail| {
                let start = Instant::now();
                let score = engine.score_tail(&committed, tail)?;
                timing.decode_ms += start.elapsed().as_secs_f64() * 1000.;
                Ok(score)
            })?;
        }
        let words = candidate_words(
            &engine.tokenizer().text(&self.display.display)?,
            self.preserve_digits,
        );
        let stable = candidate_words(
            &engine.tokenizer().text(&self.display.committed)?,
            self.preserve_digits,
        )
        .len();
        Ok(Proposal {
            words,
            stable,
            stop: if accepted && !capped && self.display.display == hyp.token_ids {
                stop
            } else {
                StopReason::None
            },
            capped,
        })
    }

    fn verify_quiet_stop(&mut self, timing: &mut ConversationPrediction) -> Result<StopReason> {
        if self.display.display.is_empty() {
            return Ok(StopReason::None);
        }
        let beam = self.draft_beam();
        let check = self.engine.as_mut().unwrap().borrow_mut().decode(
            &self.display.display,
            beam,
            self.budget,
            false,
        )?;
        timing.account_decoder(&check);
        Ok(if check.token_ids == self.display.display {
            check.stop.unwrap_or(StopReason::None)
        } else {
            StopReason::None
        })
    }

    fn rescore(
        &mut self,
        (scorer, lm): RescoreContext<'_>,
        words: &[String],
        result: &mut ConversationPrediction,
    ) -> Result<()> {
        let outcome = (|| {
            self.apply_context(
                scorer.extras().cross_turn_context_turns,
                scorer.config().format,
            )?;
            let engine = self.engine.as_mut().unwrap().borrow_mut();
            // A raw replay has only one day affine. Never run Pass 2
            // under the wrong calibration or with a partial recording
            // (for example if a model was attached mid-turn).
            let incomplete = self.context.recording.as_ref().is_some_and(|raw| {
                self.context.mixed_calibration
                    || raw.len() != self.context.encoded * engine.manifest().in_channels as usize
            });
            if scorer.extras().pass2_union_beam > 0
                && (incomplete || self.context.encoded > engine.manifest().pass2_max_bins as usize)
            {
                return scorer.rescore_causal_fallback(engine.backend(), lm, join_words(words));
            }
            let revision = (scorer.extras().pass2_union_beam > 0).then(|| RevisionInput {
                spikes: self.context.recording.as_deref().unwrap_or_default(),
                bins: self.context.encoded as u32,
                day: self.day.expect("active window has a recording day"),
            });
            scorer.rescore_with_revision(engine.backend(), lm, join_words(words), revision)
        })();
        match outcome.map_err(classify_auxiliary) {
            Ok(Some(mut score)) => {
                if !self.window.carry().is_empty() {
                    let with_carry = |text: &str| -> Result<String> {
                        Ok(join_words(
                            &self
                                .window
                                .clone()
                                .merge(&candidate_words(text, self.preserve_digits), 0)?
                                .0,
                        ))
                    };
                    score.live_text = join_words(&result.words);
                    score.whisper_top1 = with_carry(&score.whisper_top1)?;
                    score.winning_text = with_carry(&score.winning_text)?;
                }
                result.rescore = Some(score);
            }
            Ok(None) => {}
            Err(error @ BciError::DeviceLost(_)) => return Err(error),
            Err(error) => {
                self.reset_incremental_turn();
                self.set_rescorer(None);
                self.rescore_disabled = true;
                result.rescore_error = auxiliary_error(error);
            }
        }
        Ok(())
    }

    pub fn consume(&mut self, spikes: &[f32], day: i32) -> Result<ConversationPrediction> {
        self.consume_with_rescorer(spikes, day, None, None)
    }
    pub fn consume_mixed(
        &mut self,
        spikes: &[f32],
        day: i32,
        day_start: u32,
    ) -> Result<ConversationPrediction> {
        self.consume_with_rescorer(spikes, day, Some(day_start), None)
    }
    pub fn consume_with_rescorer(
        &mut self,
        spikes: &[f32],
        day: i32,
        first: Option<u32>,
        mut rescorer: Option<RescoreContext<'_>>,
    ) -> Result<ConversationPrediction> {
        if self.poisoned {
            return Err(BciError::SessionPoisoned(
                "Studio step failed after state changed".into(),
            ));
        }
        let c = self.engine().manifest().in_channels as usize;
        let count = spikes.len() / c;
        if !(1..=16).contains(&count) || spikes.len() != count * c || !self.known_day(day) {
            return Err(invalid("unexpected Studio recording day or quantum"));
        }
        validate_spikes(spikes)?;
        let mut day_start = first.unwrap_or_default() as usize;
        // Legacy callers may have masked the outgoing prefix themselves.
        // Dropped samples on the same day cannot establish a day boundary.
        if first.is_none() && !self.speaking() && self.bound_day.is_some_and(|id| id != day) {
            day_start = spikes
                .chunks_exact(c)
                .take_while(|row| row.iter().all(|&v| v == -100.))
                .count();
            if day_start == count {
                day_start = 0;
            }
        }
        if day_start >= count {
            return Err(invalid("invalid mixed-day prefix"));
        }
        let mut preroll = RecordingPart {
            day,
            spikes: spikes.to_vec(),
            day_start,
        };
        preroll.spikes[..day_start * c].fill(-100.);
        self.poisoned = true;
        if !self.rescore_disabled {
            if let Some((scorer, lm)) = &mut rescorer {
                self.set_rescorer(Some(scorer));
                scorer.ensure_session(*lm)?;
            } else if self.rescorer.is_some() {
                self.set_rescorer(None);
            }
        }
        let before = self.engine().gate_only_calls();
        let mut result = self.advance(spikes, preroll, rescorer)?;
        result.gate_only_calls = self.engine().gate_only_calls() - before;
        self.poisoned = false;
        Ok(result)
    }

    fn advance(
        &mut self,
        spikes: &[f32],
        preroll: RecordingPart,
        rescorer: Option<RescoreContext<'_>>,
    ) -> Result<ConversationPrediction> {
        let day = preroll.day;
        let count = spikes.len() / self.engine().manifest().in_channels as usize;
        let mut timing = ConversationPrediction::default();
        let mut chained = None;
        // A fired CTC score can restart the window *before* the proposal.
        // Keep the fence whenever that decision depends on this packet.
        let next_bins = self.context.encoded + count;
        let may_refresh = (self.day != Some(day) || next_bins >= self.capacity / 2)
            && self.gate.gap_carry().is_some();
        if !self.speaking()
            && (preroll.day_start > 0
                || self.day != Some(day)
                || self.context.encoded + count > 144)
        {
            self.restart(day, 9, &mut timing, Some(&preroll))?;
        } else if self.speaking()
            && count == 16
            && preroll.day_start == 0
            && self.bound_day == Some(day)
            && self.day == Some(day)
            && !may_refresh
            && next_bins < self.capacity
            && self.display.committed.len() < self.budget.saturating_sub(4).max(1) as usize
            && self.engine().can_chain_live()
        {
            let beam = self.draft_beam();
            let (chunk, hyp) = self
                .engine
                .as_mut()
                .unwrap()
                .borrow_mut()
                .encode_and_decode_live(
                    spikes,
                    count as u32,
                    false,
                    &self.display.committed,
                    beam,
                    self.budget,
                    false,
                    self.display.uncommitted(),
                )?;
            self.context.record(&chunk, spikes, 0, &mut timing);
            chained = Some(hyp);
        } else {
            // During speech a mixed packet uses the outgoing calibration.
            // The first complete packet of the new day changes the binding.
            if self.speaking() && self.bound_day != Some(day) && preroll.day_start == 0 {
                self.engine_mut().bind_recording_day(day)?;
                self.context.mixed_calibration = true;
                self.bound_day = Some(day);
            }
            self.context.append(
                self.engine.as_mut().unwrap().borrow_mut(),
                spikes,
                0,
                &mut timing,
            )?;
        }
        if preroll.day_start > 0 {
            self.history.clear();
        }
        self.history.push_back(preroll);
        if self.history.len() > 9.max(self.overlap) {
            self.history.pop_front();
        }
        let score = ConversationGate::score(&self.context.nonblank)?;
        if !self.speaking() && score < self.options.threshold {
            timing.score = score;
            return Ok(timing);
        }
        if chained.is_none() {
            timing.account_encoder(&self.engine_mut().activate()?);
        }
        let mut refreshed = false;
        if score >= self.options.threshold
            && (self.day != Some(day) || self.context.encoded >= self.capacity / 2)
        {
            if let Some(visible) = self.gate.gap_carry().map(<[String]>::to_vec) {
                self.restart(day, 9, &mut timing, None)?;
                self.window.roll(&visible, &[]);
                self.gate.rollover(&[], &visible);
                refreshed = true;
            }
        }
        let proposal = self.propose(&mut timing, chained)?;
        let verify = self.gate.extended()
            && self.speaking()
            && score < self.options.threshold
            && proposal.stop == StopReason::None
            && !proposal.capped;
        let verified = if verify {
            self.verify_quiet_stop(&mut timing)?
        } else {
            StopReason::None
        };
        let (display, stable) = self.window.merge(&proposal.words, proposal.stable)?;
        let mut result = self.gate.observe(Observation {
            score,
            threshold: self.options.threshold,
            words: &proposal.words,
            stable,
            stop: proposal.stop,
            display: &display,
            verified,
        });
        result.refreshed = refreshed;
        if !self.speaking() {
            if result.endpoint != Endpoint::None && !self.rescore_disabled {
                if let Some(pair) = rescorer {
                    self.rescore(pair, &proposal.words, &mut result)?;
                }
            }
            // Release sees the warm cache. Four empty proposals also end a turn.
            self.remember_endpoint(&result);
            self.reset_incremental_turn();
            self.reset_capture();
            self.day = None;
            if result.endpoint == Endpoint::Quiet {
                while self.history.len() > 8 {
                    self.history.pop_front();
                }
            } else if result.endpoint != Endpoint::None {
                self.history.clear();
            }
            self.window = ConversationWindow::default();
        } else if count == 16
            && (self.context.encoded >= self.capacity
                || (self.context.encoded > self.overlap * 16
                    && (proposal.capped
                        || self.display.committed.len()
                            >= self.budget.saturating_sub(4).max(1) as usize)))
        {
            self.restart(day, self.gate.replay_limit(self.overlap), &mut timing, None)?;
            let replay = self.propose(&mut timing, None)?.words;
            result.rolled = true;
            result.stable = result.words.len();
            result.words = self.window.roll(&result.words, &replay);
            self.gate.rollover(&replay, &result.words);
            self.gate.update_hold(&mut result);
        }
        self.prefill_during_hold(&result)?;
        result.qwen = timing.qwen;
        result.live_qwen_error = timing.live_qwen_error;
        if let Some(score) = &mut result.rescore {
            score.qwen.live_qwen_ms = timing.qwen.live_qwen_ms;
        }
        result.encode_ms = timing.encode_ms;
        result.decode_ms = timing.decode_ms;
        result.gpu_ms = timing.gpu_ms;
        Ok(result)
    }
}
