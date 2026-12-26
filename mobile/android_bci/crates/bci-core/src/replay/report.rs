#![forbid(unsafe_code)]
use super::ReplayOptions;
use crate::telemetry::{memory_usage, summarize_latency, thermal_headroom, LatencySummary};
use crate::tokenizer::{join_words, normalized_words};
use crate::{
    invalid, word_edits, BackendKind, ConversationPrediction, DecodeOutput, DecodePolicy, Endpoint,
    QwenTelemetry, Result, RuntimeConfig, StopReason, TurnRescoreOutput, TurnRescoreResult,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

pub fn backend_name(kind: BackendKind) -> &'static str {
    match kind {
        BackendKind::Cpu => "cpu",
        BackendKind::Vulkan => "vulkan",
    }
}

pub fn decode_json(output: &DecodeOutput) -> Value {
    let stop = match output.stop.unwrap_or(StopReason::None) {
        StopReason::Eos => "eos",
        StopReason::Wait => "wait",
        StopReason::Budget => "budget",
        StopReason::None => "none",
    };
    json!({"token_ids":output.token_ids,"token_logprobs":output.token_logprobs,"text":output.text,"stop":stop,
        "mean_logprob":output.mean_logprob,"encode_ms":output.encode_ms,"decode_ms":output.decode_ms,
        "gpu_ms":output.gpu_ms,"gate_open":output.gate_open})
}
/// Accept both the original backend result and a scored turn. Dereferencing
/// the latter to its backend result would silently discard cache telemetry.
pub trait TurnScore {
    fn fields(&self) -> (&TurnRescoreResult, Option<&QwenTelemetry>);
}
impl TurnScore for TurnRescoreResult {
    fn fields(&self) -> (&TurnRescoreResult, Option<&QwenTelemetry>) {
        (self, None)
    }
}
impl TurnScore for TurnRescoreOutput {
    fn fields(&self) -> (&TurnRescoreResult, Option<&QwenTelemetry>) {
        (&self.result, Some(&self.qwen))
    }
}
pub fn score_json(score: &impl TurnScore) -> Value {
    let (s, qwen) = score.fields();
    let mut out = json!({"live_text":s.live_text,"whisper_top1":s.whisper_top1,"winning_text":s.winning_text,
        "changed":s.winning_text!=s.live_text,"candidate_count":s.candidate_count,"nbest_ms":s.nbest_ms,
        "ilme_ms":s.ilme_ms,"lm_ms":s.lm_ms,"whisper_ms":s.nbest_ms+s.ilme_ms,"total_ms":s.total_ms});
    if let Some(metrics) = qwen {
        add_qwen_json(&mut out, metrics);
    }
    out
}
pub(super) fn add_qwen_json(out: &mut Value, qwen: &QwenTelemetry) {
    if qwen.pass2_union_candidates > 0 {
        out["pass2_union_candidates"] = json!(qwen.pass2_union_candidates);
        out["pass2_ms"] = json!(qwen.pass2_ms);
    }
    if qwen.pass2_skipped {
        out["pass2_skipped"] = json!(true);
    }
    if let Some(count) = qwen.cross_turn_context_turns {
        out["cross_turn_context_turns"] = json!(count);
    }
    if qwen.preserve_digits {
        out["preserve_digits"] = json!(true);
    }
    if qwen.question_scoring {
        out["question_scoring"] = json!(true);
    }
    if !qwen.qwen_scored {
        return;
    }
    out["cache_hit_tokens"] = json!(qwen.cache_hit_tokens);
    out["advanced_tokens"] = json!(qwen.advanced_tokens);
    out["rolled_back"] = json!(qwen.rolled_back);
    out["memo_hit"] = json!(qwen.memo_hit);
    out["live_qwen_ms"] = json!(qwen.live_qwen_ms);
}

pub(super) fn add_live_qwen_json(out: &mut Value, r: &ConversationPrediction) {
    add_qwen_json(out, &r.qwen);
    if r.gate_only_calls > 0 {
        out["gate_only_calls"] = json!(r.gate_only_calls);
    }
    if r.qwen.live_escalations > 0 || r.qwen.live_greedy_fast_paths > 0 {
        out["live_escalations"] = json!(r.qwen.live_escalations);
        out["live_greedy_fast_paths"] = json!(r.qwen.live_greedy_fast_paths);
    }
    if r.qwen.live_qwen_calls > 0 {
        out["live_qwen_calls"] = json!(r.qwen.live_qwen_calls);
    }
    if r.qwen.live_qwen_skipped_margin > 0 {
        out["live_qwen_skipped_margin"] = json!(r.qwen.live_qwen_skipped_margin);
    }
    if !r.live_qwen_error.is_empty() {
        out["live_qwen_error"] = json!(r.live_qwen_error);
    }
}
pub(super) fn endpoint_name(endpoint: Endpoint) -> Option<&'static str> {
    match endpoint {
        Endpoint::None => None,
        Endpoint::Quiet => Some("quiet"),
        Endpoint::Eos => Some("eos"),
    }
}
pub fn prediction_json(r: &ConversationPrediction) -> Value {
    let mut out = json!({"score":r.score,"awake":r.awake,"fired":r.fired,"woke":r.woke,"words":r.words,
        "text":join_words(&r.words),"stable":r.stable,"endpoint":r.endpoint!=Endpoint::None,
        "endpoint_reason":endpoint_name(r.endpoint),"hold":r.hold,"hold_goal":r.hold_goal,
        "rolled":r.rolled,"refreshed":r.refreshed,"rescore":r.rescore.as_ref().map(score_json),
        "rescore_error":(!r.rescore_error.is_empty()).then_some(&r.rescore_error),
        "encode_ms":r.encode_ms,"decode_ms":r.decode_ms,"gpu_ms":r.gpu_ms,"thermal_headroom":thermal_headroom()});
    add_live_qwen_json(&mut out, r);
    out
}
pub(super) fn base(index: &str, kind: BackendKind, options: &ReplayOptions) -> Value {
    let policy = match options.policy {
        DecodePolicy::ConfLa3 => "confla3",
        DecodePolicy::La3 => "la3",
        DecodePolicy::Unconstrained => "unconstrained",
    };
    let mut report = json!({"schema_version":1,"split":"val","val_index_sha256":index,"backend":backend_name(kind),
        "modes":options.modes,"paced":options.paced,"policy":policy,"probes_enabled":options.probes_enabled()});
    let extras = &options.turn_extras;
    if extras.pass2_union_beam > 0 {
        report["pass2_union_beam"] = json!(extras.pass2_union_beam);
        report["pass2_weight"] = json!(extras.pass2_weight);
    }
    if extras.truecase_and_question {
        report["truecase_and_question"] = json!(true);
    }
    if extras.cross_turn_context_turns > 0 {
        report["cross_turn_context_turns"] = json!(extras.cross_turn_context_turns);
    }
    if !extras.user_lexicon.is_empty() {
        // Never put the user's names in configuration diagnostics.
        report["user_lexicon_entries"] = json!(extras.user_lexicon.len());
    }
    if options.preserve_digits {
        report["preserve_digits"] = json!(true);
    }
    report
}

/// Open the output before loading a model. Dropping the writer after a
/// rejected or cancelled run leaves an existing report intact.
pub struct ReportWriter {
    file: Option<File>,
}

impl ReportWriter {
    /// Use "-" for pretty-printed stdout and a regular file for compact JSON.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if path == Path::new("-") {
            return Ok(Self { file: None });
        }
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        // Nonblocking open also prevents an accidental FIFO from hanging
        // output preflight. Check the open descriptor before any truncation.
        let file = File::options()
            .create(true)
            .append(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(path)?;
        if !file.metadata()?.is_file() {
            return Err(invalid("expected a regular report destination"));
        }
        Ok(Self { file: Some(file) })
    }

    pub fn write(self, report: &Value) -> Result<()> {
        match self.file {
            Some(file) => {
                file.set_len(0)?;
                let mut out = BufWriter::new(file);
                serde_json::to_writer(&mut out, report).map_err(std::io::Error::other)?;
                out.write_all(b"\n")?;
                out.flush()?;
            }
            None => {
                let mut out = std::io::stdout().lock();
                serde_json::to_writer_pretty(&mut out, report).map_err(std::io::Error::other)?;
                out.write_all(b"\n")?;
                out.flush()?;
            }
        }
        Ok(())
    }

    /// Add the three command-level fields that a replay engine cannot infer.
    /// The thread count is the actual CPU pool size chosen by the caller.
    pub fn write_with_runtime(
        self,
        mut report: Value,
        config: &RuntimeConfig,
        threads: u32,
    ) -> Result<()> {
        if !report.is_object() || !(1..=4).contains(&threads) {
            return Err(invalid("expected a report object and 1 to 4 CPU threads"));
        }
        report["threads"] = json!(threads);
        report["fast_int8"] = json!(config.fast_int8);
        report["force_virtual_subgroup16"] = json!(config.force_virtual_subgroup16);
        self.write(&report)
    }
}

pub fn write_report(path: impl AsRef<Path>, report: &Value) -> Result<()> {
    ReportWriter::open(path)?.write(report)
}

pub(super) fn add_error(out: &mut Value, reference: &str) {
    if reference.is_empty() {
        return;
    }
    let reference = normalized_words(reference);
    let hyp = normalized_words(out["text"].as_str().unwrap_or_default());
    let edits = word_edits(&reference, &hyp);
    out["word_edits"] = json!(edits);
    out["reference_words"] = json!(reference.len());
    if !reference.is_empty() {
        out["wer"] = json!(edits as f64 / reference.len() as f64);
    }
}

#[derive(Default)]
pub struct TimingSeries {
    pub compute: Vec<f64>,
    pub completion: Vec<f64>,
}
impl TimingSeries {
    pub fn record(&mut self, begin: f64, end: f64, scheduled: Option<f64>, shared_ms: f64) {
        self.compute.push(end - begin + shared_ms);
        if let Some(target) = scheduled {
            self.completion.push((end - target).max(0.));
        }
    }
    pub fn write(&self, out: &mut Value) -> Result<()> {
        if !(out.is_null() || out.is_object()) {
            return Err(invalid("timing fields require a JSON object"));
        }
        let distribution =
            |s: &LatencySummary| json!({"p50":s.p50,"p95":s.p95,"p99":s.p99,"max":s.max});
        let latency = summarize_latency(&self.compute)?;
        out["chunk_ms"] = json!(self.compute);
        out["chunks_over_320ms"] = json!(latency.chunks_over_320ms);
        out["latency_ms"] = distribution(&latency);
        if !self.completion.is_empty() {
            let backlog = summarize_latency(&self.completion)?;
            out["backlog_completion_ms"] = json!(self.completion);
            out["backlog_over_320ms"] = json!(backlog.chunks_over_320ms);
            out["backlog_latency_ms"] = distribution(&backlog);
        }
        Ok(())
    }
}

#[derive(Default)]
pub struct ReplayTimings {
    pub total: TimingSeries,
    pub modes: BTreeMap<String, TimingSeries>,
}
impl ReplayTimings {
    pub fn mode(&mut self, name: &str) -> &mut TimingSeries {
        self.modes.entry(name.to_owned()).or_default()
    }
    pub fn write(&self, report: &mut Value) -> Result<()> {
        if !self.modes.is_empty()
            && report
                .get("mode_timings")
                .is_some_and(|v| !v.is_null() && !v.is_object())
        {
            return Err(invalid("mode_timings must be a JSON object"));
        }
        self.total.write(report)?;
        for (name, series) in &self.modes {
            series.write(&mut report["mode_timings"][name])?;
        }
        let memory = memory_usage();
        report["vm_rss_bytes"] = json!(memory.vm_rss_bytes);
        report["vm_hwm_bytes"] = json!(memory.vm_hwm_bytes);
        report["thermal_headroom"] = json!(thermal_headroom());
        Ok(())
    }
}
