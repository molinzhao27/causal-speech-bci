//! Validation-only replay. A caller must explicitly set val_only, including
//! for synthetic runs. All cohort and model indices are checked before work.
#![forbid(unsafe_code)]
mod corpus;
mod probes;
mod report;
mod speech;
mod studio;
pub use corpus::read_corpus;
pub use report::{
    backend_name, decode_json, prediction_json, score_json, write_report, ReplayTimings,
    ReportWriter, TimingSeries, TurnScore,
};
pub use speech::{speech, speech_with_rescorer};
pub use studio::{studio, studio_soak};

use crate::json::{field, optional};
use crate::telemetry::monotonic_ms;
use crate::{
    invalid, make_incremental_session, require, require_adapter_day, split_words, BciError,
    DecodePolicy, FettuccineSession, LiveRescoreConfig, Qwen35Backend, Qwen35Format,
    Qwen35IncrementalSession, QwenTelemetry, Result, TurnRescoreConfig, TurnRescoreExtras,
    TurnRescorer,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

#[derive(Debug, Clone)]
pub struct ReplayOptions {
    pub val_only: bool,
    pub allow_unseen_days: bool,
    pub modes: String,
    pub probes: Option<PathBuf>,
    pub policy: DecodePolicy,
    pub paired: bool,
    pub paced: bool,
    pub long_hold: bool,
    pub run_probes: Option<bool>,
    pub max_tokens: Option<u32>,
    pub turn_config: Option<TurnRescoreConfig>,
    pub turn_extras: TurnRescoreExtras,
    pub preserve_digits: bool,
    pub incremental_qwen: bool,
    pub live_qwen: Option<LiveRescoreConfig>,
    pub cancel: Option<Arc<AtomicBool>>,
}
pub type Options = ReplayOptions;
impl Default for ReplayOptions {
    fn default() -> Self {
        Self {
            val_only: false,
            allow_unseen_days: false,
            modes: "greedy".into(),
            probes: None,
            policy: DecodePolicy::Unconstrained,
            paired: false,
            paced: false,
            long_hold: true,
            run_probes: None,
            max_tokens: None,
            turn_config: None,
            turn_extras: TurnRescoreExtras::default(),
            preserve_digits: false,
            incremental_qwen: false,
            live_qwen: None,
            cancel: None,
        }
    }
}
impl ReplayOptions {
    pub fn validation() -> Self {
        Self {
            val_only: true,
            ..Default::default()
        }
    }
    pub fn probes_enabled(&self) -> bool {
        self.run_probes
            .unwrap_or(!self.paced || self.probes.is_some())
    }
    pub fn check_cancel(&self) -> Result<()> {
        if self
            .cancel
            .as_ref()
            .is_some_and(|v| v.load(Ordering::Relaxed))
        {
            Err(BciError::Cancelled)
        } else {
            Ok(())
        }
    }
    pub fn validate(&self) -> Result<()> {
        if !self.val_only {
            return Err(invalid("--val-only is required. BIT-test is locked."));
        }
        TurnRescorer::validate_extras(&self.turn_extras)?;
        if self.probes.is_some() && !self.probes_enabled() {
            return Err(invalid("--no-probes conflicts with --probe-out"));
        }
        if self
            .probes
            .as_ref()
            .is_some_and(|p| p.as_os_str().is_empty())
        {
            return Err(invalid("empty probe directory"));
        }
        if self.max_tokens.is_some_and(|n| !(1..=4096).contains(&n)) {
            return Err(invalid("invalid token budget"));
        }
        self.check_cancel()
    }
}

#[derive(Clone, Copy)]
struct Mode<'a> {
    name: &'a str,
    width: u32,
}
struct Modes<'a> {
    live: Vec<Mode<'a>>,
    pass2: bool,
    turn: bool,
}
fn beam(name: &str) -> Result<u32> {
    match name {
        "greedy" => Ok(1),
        "beam3" => Ok(3),
        "beam5" => Ok(5),
        "beam8" => Ok(8),
        "beam16" => Ok(16),
        _ => Err(invalid(format!(
            "unknown or unsupported replay mode {name}"
        ))),
    }
}
impl<'a> Modes<'a> {
    fn parse(csv: &'a str, offline: bool) -> Result<Self> {
        let mut seen = HashSet::new();
        let mut modes = Self {
            live: Vec::new(),
            pass2: false,
            turn: false,
        };
        for name in csv.split(',') {
            if name.is_empty() || !seen.insert(name) {
                return Err(invalid("empty or duplicate replay mode"));
            }
            match name {
                "pass2" if !offline => modes.pass2 = true,
                "turn_rescore" if !offline => modes.turn = true,
                _ => modes.live.push(Mode {
                    name,
                    width: beam(name)?,
                }),
            }
        }
        if modes.live.is_empty() {
            modes.live.push(Mode {
                name: "greedy",
                width: 1,
            });
        }
        Ok(modes)
    }
}
pub fn default_turn_config(lm: &dyn Qwen35Backend) -> TurnRescoreConfig {
    if lm.manifest().hidden > 1024 {
        TurnRescoreConfig::qwen2b()
    } else {
        TurnRescoreConfig::qwen08b()
    }
}

pub fn offline(
    path: &Path,
    options: &ReplayOptions,
    session: &mut FettuccineSession,
) -> Result<Value> {
    options.validate()?;
    let m = session.manifest();
    let root = read_corpus(path, Some(&m.val_index_sha256))?;
    require(
        optional::<u32>(&root, "flush_bins")?.unwrap_or_default() == 0,
        "expected unflushed offline trials",
    )?;
    let modes = Modes::parse(&options.modes, true)?;
    let trials = corpus::trials(&root, options, &m.day_affines.day_ids, true)?;
    for row in &trials {
        require_adapter_day(m, row.day)?;
    }
    let channels = m.in_channels as usize;
    let kind = session
        .capabilities()
        .kind
        .ok_or_else(|| invalid("missing FETTUCCINE backend kind"))?;
    let mut report = report::base(&m.val_index_sha256, kind, options);
    let budget = corpus::token_budget(&root, options, 96)?;
    let mut times = ReplayTimings::default();
    let mut rows = Vec::with_capacity(trials.len());
    for (i, trial) in trials.iter().enumerate() {
        options.check_cancel()?;
        let spikes = trial.recording(path, channels, false)?;
        let mut out = trial.output();
        let begin = monotonic_ms();
        for mode in &modes.live {
            options.check_cancel()?;
            let start = monotonic_ms();
            let result = session.decode(&spikes, trial.bins, trial.day, budget, mode.width)?;
            times
                .mode(mode.name)
                .record(start, monotonic_ms(), None, 0.);
            out[mode.name] = decode_json(&result);
            report::add_error(&mut out[mode.name], &trial.reference);
        }
        times.total.record(begin, monotonic_ms(), None, 0.);
        if let Some(dir) = &options.probes {
            options.check_cancel()?;
            let result = session.probe(&spikes, trial.bins, trial.day, &trial.ids)?;
            probes::Writer::new(dir, i)?.forced(&result, false)?;
        }
        rows.push(out);
    }
    options.check_cancel()?;
    report["trials"] = Value::Array(rows);
    times.write(&mut report)?;
    Ok(report)
}

/// The frozen scoring interface returns sentence totals. The validation
/// report additionally needs the unrounded edge scores of the last batch.
pub trait Qwen35Extras: Qwen35Backend {
    fn token_scores(&self) -> &[Vec<f64>];
}

#[derive(Default)]
struct IncrementalCheck {
    sentences: Vec<f64>,
    tokens: Vec<Vec<f32>>,
    batches: Vec<Value>,
    sentence_delta: f64,
    token_delta: f64,
}

impl IncrementalCheck {
    fn verify_batch(
        &mut self,
        session: &mut dyn Qwen35IncrementalSession,
        batch: &[String],
        format: Qwen35Format,
        scores: &[f64],
        rows: &[Vec<f64>],
        times: &mut ReplayTimings,
    ) -> Result<()> {
        // Batches are independent turns. The backend retains the final
        // common word outside its BPE-safe prefix.
        let mut prefix = split_words(&batch[0]);
        for text in &batch[1..] {
            let words = split_words(text);
            let common = prefix
                .iter()
                .zip(&words)
                .take_while(|(a, b)| a == b)
                .count();
            prefix.truncate(common);
        }
        session.reset_turn();
        let start = monotonic_ms();
        session.prefill_prefix(&prefix, format)?;
        let prefilled = monotonic_ms();
        let run = session.score_incremental(batch, format, true, None)?;
        let finished = monotonic_ms();
        times.mode("prefill").record(start, prefilled, None, 0.);
        times
            .mode("incremental")
            .record(prefilled, finished, None, 0.);
        require(
            run.scores.len() == scores.len() && run.tokens.len() == rows.len(),
            "Incomplete incremental Qwen3.5 scores",
        )?;
        for (i, row) in rows.iter().enumerate() {
            require(
                run.scores[i].is_finite() && run.tokens[i].len() == row.len(),
                "Invalid incremental Qwen3.5 score or token count",
            )?;
            self.sentence_delta = self.sentence_delta.max((run.scores[i] - scores[i]).abs());
            for (&token, &baseline) in run.tokens[i].iter().zip(row) {
                require(
                    token.is_finite(),
                    "Nonfinite incremental Qwen3.5 token score",
                )?;
                self.token_delta = self.token_delta.max((f64::from(token) - baseline).abs());
            }
        }
        let mut metrics = QwenTelemetry::default();
        metrics.record(&run, 0.);
        let mut stats =
            json!({"start":self.sentences.len(),"count":batch.len(),"lm_ms":finished-prefilled});
        report::add_qwen_json(&mut stats, &metrics);
        self.batches.push(stats);
        self.sentences.extend(run.scores);
        self.tokens.extend(run.tokens);
        Ok(())
    }

    fn write(self, report: &mut Value) -> Result<()> {
        if self.sentence_delta > 1e-5 || self.token_delta > 1e-5 {
            return Err(crate::pack_error(format!(
                "Incremental Qwen mismatch: sentence max_abs={:.6}, token max_abs={:.6}",
                self.sentence_delta, self.token_delta,
            )));
        }
        report["incremental_qwen"] = json!(true);
        report["incremental_sentence_max_abs"] = json!(self.sentence_delta);
        report["incremental_token_max_abs"] = json!(self.token_delta);
        report["incremental_scores"] = json!(self.sentences);
        report["incremental_token_scores"] = json!(self.tokens);
        report["incremental_batches"] = Value::Array(self.batches);
        Ok(())
    }
}

pub fn qwen<T: Qwen35Extras + ?Sized>(
    path: &Path,
    options: &ReplayOptions,
    lm: &mut T,
) -> Result<Value> {
    qwen_with_token_scores(path, options, lm, |model| model.token_scores())
}

/// A callback also lets a caller use a backend with its own native probe API
/// without implementing a foreign trait for a foreign type.
pub fn qwen_with_token_scores<T: Qwen35Backend + ?Sized>(
    path: &Path,
    options: &ReplayOptions,
    lm: &mut T,
    token_scores: impl Fn(&T) -> &[Vec<f64>],
) -> Result<Value> {
    options.validate()?;
    let root = read_corpus(path, lm.manifest().val_index_sha256.as_deref())?;
    let index = field::<String>(&root, "val_index_sha256")?;
    let kind = lm
        .capabilities()
        .kind
        .ok_or_else(|| invalid("missing Qwen backend kind"))?;
    let mut report = report::base(&index, kind, options);
    let format = field::<String>(&root, "format")?;
    let mode = match format.as_str() {
        "rawLower" => Qwen35Format::RawLower,
        "sentPeriod" => Qwen35Format::SentPeriod,
        "spokenPrompt" => Qwen35Format::SpokenPrompt,
        _ => return Err(invalid("unknown Qwen3.5 formatting mode")),
    };
    let candidates = field::<Vec<String>>(&root, "candidates")?;
    require(!candidates.is_empty(), "expected Qwen3.5 candidates")?;
    let mut session = options
        .incremental_qwen
        .then(|| make_incremental_session(lm))
        .transpose()?;
    let mut check = IncrementalCheck::default();
    let mut hash = Sha256::new();
    let mut times = ReplayTimings::default();
    for flat in [false, true] {
        let mut sentences = Vec::with_capacity(candidates.len());
        let mut tokens = Vec::with_capacity(candidates.len());
        for batch in candidates.chunks(16) {
            options.check_cancel()?;
            let start = monotonic_ms();
            let scores = lm.score_candidates(batch, mode, flat)?;
            let end = monotonic_ms();
            times.total.record(start, end, None, 0.);
            times
                .mode(if flat { "flat" } else { "trie" })
                .record(start, end, None, 0.);
            let rows = token_scores(lm);
            require(
                scores.len() == batch.len() && rows.len() == batch.len(),
                "incomplete Qwen3.5 scores",
            )?;
            if let Some(session) = session.as_deref_mut().filter(|_| !flat) {
                check.verify_batch(session, batch, mode, &scores, rows, &mut times)?;
            }
            for (score, row) in scores.iter().zip(rows) {
                require(
                    score.is_finite() && row.iter().all(|v| v.is_finite()),
                    "nonfinite Qwen3.5 score",
                )?;
                if !flat {
                    for &v in row {
                        hash.update((v as f32).to_le_bytes());
                    }
                }
                sentences.push(*score);
                tokens.push(json!(row));
            }
        }
        report[if flat { "flat_scores" } else { "scores" }] = json!(sentences);
        report[if flat {
            "flat_token_scores"
        } else {
            "token_scores"
        }] = Value::Array(tokens);
    }
    options.check_cancel()?;
    report["format"] = json!(format);
    if session.is_some() {
        check.write(&mut report)?;
    }
    report["probability_sha256"] = json!(format!("{:x}", hash.finalize()));
    if lm.manifest().is_olmo2() {
        report["model_family"] = json!("olmo2");
        report["model_name"] = json!(lm.manifest().model_name);
        report["weight_sha256"] = json!(lm.manifest().weight_sha256);
    }
    report["schema"] = json!(lm.manifest().schema);
    report["weight_bytes"] = json!(lm.weight_bytes());
    times.write(&mut report)?;
    Ok(report)
}
