//! Turn-end fusion. Search scores pool equivalent surface strings, but
//! silence-conditioned teacher forcing follows one real token sequence.
#![forbid(unsafe_code)]
use crate::tokenizer::{candidate_words, join_words, split_words, Truecaser};
use crate::{
    invalid, require, word_edits, Qwen35Backend, Qwen35Format, Qwen35IncrementalRun,
    Qwen35IncrementalSession, Result, SirloinBackend, SirloinManifest, TurnCandidate,
    TurnRescoreConfig, TurnRescoreExtras, TurnRescoreResult,
};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

mod live;
mod union;
pub use live::{LiveIncrementalRescorer, LiveRescoreDecision};
pub use union::RevisionInput;

pub fn make_incremental_session<T: Qwen35Backend + ?Sized>(
    lm: &mut T,
) -> Result<Box<dyn Qwen35IncrementalSession>> {
    lm.create_incremental_session()?
        .ok_or_else(|| invalid("Qwen backend does not support incremental scoring"))
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct QwenTelemetry {
    pub cache_hit_tokens: u32,
    pub advanced_tokens: u32,
    pub rolled_back: bool,
    pub memo_hit: bool,
    pub qwen_scored: bool,
    /// Count proposals, since a rollover can produce two in one arrival.
    pub live_qwen_calls: u32,
    pub live_qwen_skipped_margin: u32,
    pub live_qwen_ms: f64,
    pub live_escalations: u32,
    pub live_greedy_fast_paths: u32,
    pub pass2_union_candidates: u32,
    pub pass2_ms: f64,
    pub pass2_skipped: bool,
    pub cross_turn_context_turns: Option<u32>,
    pub question_scoring: bool,
    pub preserve_digits: bool,
}

impl QwenTelemetry {
    pub fn record(&mut self, run: &Qwen35IncrementalRun, live_ms: f64) {
        // A window rollover can score two proposals in a single arrival.
        self.cache_hit_tokens += run.cache_hit_tokens;
        self.advanced_tokens += run.advanced_tokens;
        self.rolled_back |= run.rolled_back;
        self.memo_hit |= run.memo_hit;
        self.live_qwen_ms += live_ms;
        self.qwen_scored = true;
    }
}

/// Keep the device-independent result intact and add optional runtime metrics.
#[derive(Debug, Default, Clone)]
pub struct TurnRescoreOutput {
    pub result: TurnRescoreResult,
    pub qwen: QwenTelemetry,
}

impl std::ops::Deref for TurnRescoreOutput {
    type Target = TurnRescoreResult;
    fn deref(&self) -> &Self::Target {
        &self.result
    }
}
impl std::ops::DerefMut for TurnRescoreOutput {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.result
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SilenceBackground {
    pub day: i32,
    pub bins: u32,
}
impl SilenceBackground {
    pub fn for_manifest(m: &SirloinManifest) -> Result<Self> {
        let day = *m
            .day_affines
            .day_ids
            .iter()
            .min()
            .ok_or_else(|| invalid("ILME needs a calibrated day"))?;
        Ok(Self { day, bins: 64 })
    }
    /// For backend implementations with a dedicated background stream. The
    /// caller supplies separate storage so no live state enters the baseline.
    pub fn encode_into(&self, background: &mut dyn SirloinBackend) -> Result<()> {
        if *self != Self::for_manifest(background.manifest())? {
            return Err(invalid(
                "ILME requires 64 silent bins on the minimum pack day",
            ));
        }
        let zeros = vec![0.; 16 * background.manifest().in_channels as usize];
        background.reset(self.day)?;
        for _ in 0..self.bins / 16 {
            background.encode_chunk(&zeros, 16, false)?;
        }
        Ok(())
    }
}

#[derive(Default)]
struct PrefixState {
    session: Option<Box<dyn Qwen35IncrementalSession>>,
    turn_end: bool,
    prior_turns: u32,
}
impl std::fmt::Debug for PrefixState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrefixState")
            .field("has_session", &self.session.is_some())
            .field("turn_end", &self.turn_end)
            .finish()
    }
}

/// Clones refer to the same turn. Studio retains a handle so reset and rewind
/// can clear the cache even between calls that temporarily lend it the LM.
#[derive(Debug, Clone)]
pub struct TurnRescorer {
    config: TurnRescoreConfig,
    extras: TurnRescoreExtras,
    truecaser: Option<Arc<Truecaser>>,
    preserve_digits: bool,
    background: SilenceBackground,
    index: String,
    weight_sha256: String,
    prefix: Arc<Mutex<PrefixState>>,
}

fn validate(c: &TurnRescoreConfig) -> Result<()> {
    if !matches!(c.beam, 8 | 16)
        || !c.gamma.is_finite()
        || !c.lambda.is_finite()
        || !c.beta.is_finite()
        || c.mbr_temperature.is_some_and(|v| !v.is_finite() || v <= 0.)
    {
        return Err(invalid("invalid turn-end scoring settings"));
    }
    Ok(())
}

fn check_index(index: &str, lm: &dyn Qwen35Backend) -> Result<()> {
    if let Some(expected) = &lm.manifest().val_index_sha256 {
        require(index == expected, "Qwen validation index mismatch")?;
    }
    Ok(())
}

impl TurnRescorer {
    /// Preparing ILME must not reset an active stream. The device owns a
    /// separate 64-bin background cache and the live decoder's search tree.
    pub fn new(
        whisper: &mut dyn SirloinBackend,
        lm: &dyn Qwen35Backend,
        config: TurnRescoreConfig,
    ) -> Result<Self> {
        Self::new_with_extras(whisper, lm, config, TurnRescoreExtras::default())
    }

    pub fn new_with_extras(
        whisper: &mut dyn SirloinBackend,
        lm: &dyn Qwen35Backend,
        config: TurnRescoreConfig,
        extras: TurnRescoreExtras,
    ) -> Result<Self> {
        validate(&config)?;
        Self::validate_extras(&extras)?;
        require(
            extras.pass2_union_beam == 0 || whisper.manifest().pass2_max_bins > 0,
            "Pass-2 union requires a dual-mode pack",
        )?;
        let index = whisper.manifest().val_index_sha256.clone();
        check_index(&index, lm)?;
        let background = SilenceBackground::for_manifest(whisper.manifest())?;
        let weight_sha256 = whisper.manifest().weight_sha256.clone();
        whisper.prepare_ilme_background()?;
        Ok(Self {
            config,
            truecaser: (extras.truecase_and_question || !extras.user_lexicon.is_empty())
                .then(|| Arc::new(Truecaser::new(&extras.user_lexicon))),
            extras,
            preserve_digits: false,
            background,
            index,
            weight_sha256,
            prefix: Arc::default(),
        })
    }
    pub fn validate_extras(extras: &TurnRescoreExtras) -> Result<()> {
        if !matches!(extras.pass2_union_beam, 0 | 8 | 16)
            || !(0.0..=1.0).contains(&extras.pass2_weight)
            || extras.cross_turn_context_turns > 2
        {
            return Err(invalid(
                "Invalid Pass-2 union beam, weight or conversation length",
            ));
        }
        if extras.user_lexicon.len() > 4096
            || extras
                .user_lexicon
                .iter()
                .any(|s| s.len() > 256 || s.trim().is_empty() || s.chars().any(char::is_control))
        {
            return Err(invalid(
                "Expected up to 4096 nonempty proper names of at most 256 UTF-8 bytes each",
            ));
        }
        Ok(())
    }

    pub fn with_preserve_digits(mut self, enabled: bool) -> Self {
        self.preserve_digits = enabled;
        self
    }
    pub fn preserve_digits(&self) -> bool {
        self.preserve_digits
    }
    pub fn extras(&self) -> &TurnRescoreExtras {
        &self.extras
    }
    pub fn config(&self) -> &TurnRescoreConfig {
        &self.config
    }
    pub fn background(&self) -> SilenceBackground {
        self.background
    }

    fn prefix(&self) -> MutexGuard<'_, PrefixState> {
        // The outer handle poisons the stream on panic. Its explicit reset
        // must still be able to clear partially advanced backend state.
        self.prefix.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn same_session(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.prefix, &other.prefix)
    }

    pub fn configure_incremental(
        &self,
        lm: &mut dyn Qwen35Backend,
        turn_end: bool,
        live: bool,
    ) -> Result<()> {
        let mut state = self.prefix();
        if !turn_end && !live && !self.needs_session() {
            state.session = None;
            state.prior_turns = 0;
        } else if state.session.is_none() {
            check_index(&self.index, lm)?;
            state.session = Some(make_incremental_session(lm)?);
        }
        state.turn_end = turn_end;
        Ok(())
    }

    fn needs_session(&self) -> bool {
        self.extras.truecase_and_question || self.extras.cross_turn_context_turns > 0
    }

    pub(crate) fn ensure_session(&self, lm: &mut dyn Qwen35Backend) -> Result<()> {
        if self.needs_session() && self.prefix().session.is_none() {
            self.configure_incremental(lm, self.incremental_enabled(), false)?;
        }
        Ok(())
    }

    fn lm_text(&self, text: &str) -> String {
        self.truecaser
            .as_ref()
            .map_or_else(|| text.to_owned(), |names| names.apply(text))
    }

    pub fn set_conversation_context(&self, turns: &[String], format: Qwen35Format) -> Result<()> {
        require(turns.len() <= 2, "At most two prior turns are supported")?;
        let turns = turns.iter().map(|s| self.lm_text(s)).collect::<Vec<_>>();
        let mut state = self.prefix();
        state
            .session
            .as_deref_mut()
            .ok_or_else(|| invalid("Qwen session unavailable for context"))?
            .set_conversation_context(&turns, format)?;
        state.prior_turns = turns.len() as u32;
        Ok(())
    }

    pub fn incremental_enabled(&self) -> bool {
        self.prefix().turn_end
    }

    pub(crate) fn disable_live(&self) {
        let mut state = self.prefix();
        if !state.turn_end && !self.needs_session() {
            state.session = None;
            state.prior_turns = 0;
        }
    }

    pub(crate) fn with_session<T>(
        &self,
        action: impl FnOnce(&mut dyn Qwen35IncrementalSession) -> Result<T>,
    ) -> Result<T> {
        let mut state = self.prefix();
        action(
            state
                .session
                .as_deref_mut()
                .ok_or_else(|| invalid("Live Qwen prefix session unavailable"))?,
        )
    }

    pub fn prefill_prefix(&self, committed_words: &[String]) -> Result<()> {
        let mut state = self.prefix();
        if state.turn_end {
            if let Some(session) = &mut state.session {
                if let Some(names) = &self.truecaser {
                    session.prefill_prefix(
                        &split_words(&names.apply(&join_words(committed_words))),
                        self.config.format,
                    )?;
                } else {
                    session.prefill_prefix(committed_words, self.config.format)?;
                }
            }
        }
        Ok(())
    }

    pub fn reset_turn(&self) {
        let mut state = self.prefix();
        state.prior_turns = 0;
        if let Some(session) = &mut state.session {
            session.reset_turn();
        }
    }

    pub fn deduplicate(paths: &[TurnCandidate]) -> Result<Vec<TurnCandidate>> {
        Self::deduplicate_with_digits(paths, false)
    }

    fn deduplicate_with_digits(
        paths: &[TurnCandidate],
        preserve_digits: bool,
    ) -> Result<Vec<TurnCandidate>> {
        let mut index = HashMap::<String, usize>::new();
        let mut seen = HashSet::new();
        let mut result = Vec::<TurnCandidate>::new();
        let mut strongest = Vec::new();
        for path in paths {
            let b = path.raw_logprob;
            if !b.is_finite() {
                return Err(invalid("invalid Whisper score"));
            }
            if !seen.insert(&path.tokens) {
                continue;
            }
            let text = join_words(&candidate_words(&path.text, preserve_digits));
            if text.is_empty() {
                continue;
            }
            if let Some(&i) = index.get(&text) {
                let previous = &mut result[i];
                let a = previous.raw_logprob;
                previous.raw_logprob = a.max(b) + (-(a - b).abs()).exp().ln_1p();
                if b > strongest[i] {
                    strongest[i] = b;
                    previous.tokens.clone_from(&path.tokens);
                }
            } else {
                index.insert(text.clone(), result.len());
                result.push(TurnCandidate {
                    text,
                    tokens: path.tokens.clone(),
                    raw_logprob: b,
                });
                strongest.push(b);
            }
        }
        Ok(result)
    }

    /// Choose the first best MAP or minimum-risk candidate. Keep products
    /// and additions separate, as in the reference build with FP contraction
    /// disabled. Fusing them can change tie-breaking at the last bit.
    pub fn winner(
        candidates: &[TurnCandidate],
        bg: &[f64],
        lm: &[f64],
        config: &TurnRescoreConfig,
    ) -> Result<usize> {
        validate(config)?;
        let n = candidates.len();
        if n == 0 || n != bg.len() || n != lm.len() {
            return Err(invalid("incomplete turn-end scores"));
        }
        let mut words = Vec::with_capacity(n);
        let mut scores = Vec::with_capacity(n);
        let mut top = 0;
        for (i, candidate) in candidates.iter().enumerate() {
            // Re-normalizing here would drop standalone punctuation in
            // already normalized text, changing both the bonus and the risk.
            let row = split_words(&candidate.text);
            let value = candidate.raw_logprob - config.gamma * bg[i]
                + config.lambda * lm[i]
                + config.beta * row.len() as f64;
            if !value.is_finite() {
                return Err(invalid("nonfinite turn-end score"));
            }
            words.push(row);
            scores.push(value);
            if value > scores[top] {
                top = i;
            }
        }
        let Some(temperature) = config.mbr_temperature else {
            return Ok(top);
        };
        let peak = scores[top];
        for score in &mut scores {
            *score = ((*score - peak) / temperature).exp();
        }
        let mut risk = vec![0.; n];
        for i in 0..n {
            for j in 0..i {
                let edits = word_edits(&words[i], &words[j]) as f64;
                risk[i] += edits * scores[j];
                risk[j] += edits * scores[i];
            }
        }
        Ok((1..n).fold(0, |best, i| if risk[i] < risk[best] { i } else { best }))
    }

    pub fn rescore(
        &self,
        whisper: &mut dyn SirloinBackend,
        lm: &mut dyn Qwen35Backend,
        live_text: impl Into<String>,
    ) -> Result<Option<TurnRescoreOutput>> {
        self.rescore_with_revision(whisper, lm, live_text, None)
    }

    pub(crate) fn rescore_causal_fallback(
        &self,
        whisper: &mut dyn SirloinBackend,
        lm: &mut dyn Qwen35Backend,
        live_text: String,
    ) -> Result<Option<TurnRescoreOutput>> {
        let mut causal = self.clone();
        causal.extras.pass2_union_beam = 0;
        let mut output = causal.rescore(whisper, lm, live_text)?;
        if let Some(score) = &mut output {
            score.qwen.pass2_skipped = true;
        }
        Ok(output)
    }

    pub fn rescore_with_revision(
        &self,
        whisper: &mut dyn SirloinBackend,
        lm: &mut dyn Qwen35Backend,
        live_text: impl Into<String>,
        revision: Option<RevisionInput<'_>>,
    ) -> Result<Option<TurnRescoreOutput>> {
        check_index(&self.index, lm)?;
        let m = whisper.manifest();
        require(
            m.val_index_sha256 == self.index
                && m.weight_sha256 == self.weight_sha256
                && SilenceBackground::for_manifest(m)? == self.background,
            "turn-end model mismatch",
        )?;
        let start = Instant::now();
        let mut candidates = Self::deduplicate_with_digits(
            &whisper.turn_nbest(self.config.beam, 48)?,
            self.preserve_digits,
        )?;
        let whisper_top1 = candidates
            .first()
            .map(|c| c.text.clone())
            .unwrap_or_default();
        let mut qwen = QwenTelemetry {
            preserve_digits: self.preserve_digits,
            ..QwenTelemetry::default()
        };
        if self.extras.pass2_union_beam > 0 {
            let pass2_start = Instant::now();
            let input =
                revision.ok_or_else(|| invalid("Pass-2 union requires a recording prefix"))?;
            self.union(whisper, input, &mut candidates)?;
            qwen.pass2_ms = pass2_start.elapsed().as_secs_f64() * 1000.;
            qwen.pass2_union_candidates = candidates.len() as u32;
        }
        if candidates.is_empty() {
            return Ok(None);
        }
        let searched = Instant::now();
        let paths: Vec<_> = candidates.iter().map(|p| p.tokens.clone()).collect();
        let texts: Vec<_> = candidates.iter().map(|p| self.lm_text(&p.text)).collect();
        let background = whisper.ilme_background_logprobs(&paths)?;
        let subtracted = Instant::now();
        let scores = if self.incremental_enabled() || self.needs_session() {
            self.ensure_session(lm)?;
            qwen.question_scoring =
                self.extras.truecase_and_question && self.config.format != Qwen35Format::RawLower;
            if self.extras.cross_turn_context_turns > 0 {
                qwen.cross_turn_context_turns = Some(self.prefix().prior_turns);
            }
            let run = self.with_session(|session| {
                session.score_incremental_with_punct(
                    &texts,
                    self.config.format,
                    true,
                    self.extras.truecase_and_question,
                    None,
                )
            })?;
            qwen.record(&run, 0.);
            run.scores
        } else {
            lm.score_candidates(&texts, self.config.format, false)?
        };
        let scored = Instant::now();
        let index = Self::winner(&candidates, &background, &scores, &self.config)?;
        let result = TurnRescoreResult {
            live_text: live_text.into(),
            whisper_top1,
            winning_text: candidates[index].text.clone(),
            candidate_count: texts.len() as u32,
            nbest_ms: (searched - start).as_secs_f64() * 1000.,
            ilme_ms: (subtracted - searched).as_secs_f64() * 1000.,
            lm_ms: (scored - subtracted).as_secs_f64() * 1000.,
            total_ms: start.elapsed().as_secs_f64() * 1000.,
        };
        Ok(Some(TurnRescoreOutput { result, qwen }))
    }
}
