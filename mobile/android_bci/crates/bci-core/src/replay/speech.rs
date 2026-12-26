#![forbid(unsafe_code)]
use super::probes::{Trace, Writer};
use super::{
    backend_name, corpus, decode_json, default_turn_config, read_corpus, report, score_json, Mode,
    Modes, ReplayOptions, ReplayTimings,
};
use crate::json::{field, optional};
use crate::telemetry::{monotonic_ms, Pacer};
use crate::tokenizer::{candidate_words, join_words};
use crate::{
    invalid, require, DecodeOutput, DecodePolicy, EncoderChunkResult, Qwen35Backend, Result,
    RevisionInput, SearchPolicy, SilenceBackground, StopReason, StreamingSession, TurnRescorer,
};
use serde_json::{json, Value};
use std::path::Path;

struct LiveMode<'a> {
    mode: Mode<'a>,
    policy: SearchPolicy,
    output: DecodeOutput,
    encode: f64,
    decode: f64,
    gpu: f64,
}
impl<'a> LiveMode<'a> {
    fn new(mode: Mode<'a>, policy: DecodePolicy) -> Self {
        Self {
            mode,
            policy: SearchPolicy::new(policy),
            output: DecodeOutput::default(),
            encode: 0.,
            decode: 0.,
            gpu: 0.,
        }
    }
    fn step(
        &mut self,
        engine: &mut StreamingSession,
        chunk: &EncoderChunkResult,
        budget: u32,
        last: bool,
    ) -> Result<()> {
        let mut hyp = engine.decode_with_draft(
            &self.policy.committed,
            self.mode.width,
            budget,
            last,
            self.policy.uncommitted(),
        )?;
        self.encode += chunk.encode_ms + hyp.encode_ms;
        self.decode += hyp.decode_ms;
        self.gpu += chunk.gpu_ms + hyp.gpu_ms;
        if !matches!(hyp.stop, None | Some(StopReason::None)) || last {
            let committed = self.policy.committed.clone();
            let tokenizer = engine.shared_tokenizer();
            self.policy.update(&hyp, last, &tokenizer, |tail| {
                let start = monotonic_ms();
                let value = engine.score_tail(&committed, tail)?;
                self.decode += monotonic_ms() - start;
                Ok(value)
            })?;
        }
        if last {
            hyp.encode_ms = self.encode;
            hyp.decode_ms = self.decode;
            hyp.gpu_ms = self.gpu;
            self.output = hyp;
        }
        Ok(())
    }
}

fn ilme(root: &Value, options: &ReplayOptions, engine: &mut StreamingSession) -> Result<Vec<f64>> {
    if !options.probes_enabled() || root.get("ilme_paths").is_none() {
        return Ok(Vec::new());
    }
    let background = SilenceBackground::for_manifest(engine.manifest())?;
    let paths = field::<Vec<Vec<i32>>>(root, "ilme_paths")?;
    require(
        optional::<u32>(root, "ilme_bins")?.unwrap_or(64) == background.bins
            && optional::<i32>(root, "ilme_day")?.unwrap_or(background.day) == background.day
            && !paths.is_empty(),
        "expected 64 silent bins on the first day",
    )?;
    let scores = engine.backend().ilme_background_logprobs(&paths)?;
    require(
        scores.len() == paths.len() && scores.iter().all(|v| v.is_finite()),
        "missing or invalid silence scores",
    )?;
    Ok(scores)
}

pub fn speech(
    path: &Path,
    options: &ReplayOptions,
    engine: &mut StreamingSession,
    lm: Option<&mut dyn Qwen35Backend>,
) -> Result<Value> {
    speech_with_rescorer(path, options, engine, lm, None)
}

/// A Studio benchmark can reuse its prepared ILME background and turn cache.
pub fn speech_with_rescorer(
    path: &Path,
    options: &ReplayOptions,
    engine: &mut StreamingSession,
    mut lm: Option<&mut dyn Qwen35Backend>,
    existing: Option<&TurnRescorer>,
) -> Result<Value> {
    options.validate()?;
    let m = engine.manifest();
    let modes = Modes::parse(&options.modes, false)?;
    let union = existing
        .map_or(&options.turn_extras, TurnRescorer::extras)
        .pass2_union_beam
        > 0;
    require(!union || modes.turn, "Pass-2 union requires turn_rescore")?;
    require(
        !(modes.pass2 || union) || m.pass2_max_bins > 0,
        "Pass 2 requires a dual-mode pack with pass2_max_bins > 0",
    )?;
    let root = read_corpus(path, Some(&m.val_index_sha256))?;
    require(
        optional::<u32>(&root, "chunk_bins")?.unwrap_or(16) == 16
            && optional::<u32>(&root, "bin_ms")?.unwrap_or(20) == 20,
        "expected 20 ms bins and 16-bin arrivals",
    )?;
    let trials = corpus::trials(&root, options, &m.day_affines.day_ids, false)?;
    let flush = optional::<u32>(&root, "flush_bins")?.unwrap_or_default();
    require(flush <= m.neural_capacity, "invalid flush length")?;
    let c = m.in_channels as usize;
    for trial in &trials {
        if modes.pass2 || union {
            if let Some(n) = optional::<u32>(trial.entry, "revision_bins")? {
                require(
                    n > 0 && n <= m.pass2_max_bins && n <= trial.bins,
                    "Pass 2 revision exceeds the pack limit or arrived prefix",
                )?;
            }
        }
        require(
            trial.ids.is_empty() || flush == 0,
            "forced probes require decoder_input_ids and unflushed trials",
        )?;
        require(
            trial
                .bins
                .checked_add(flush)
                .and_then(|n| (n as usize).checked_mul(c))
                .is_some_and(|n| n <= 128 * corpus::MIB),
            "flushed recording exceeds size limit",
        )?;
    }
    let mut report = report::base(&m.val_index_sha256, engine.config().backend, options);
    report["kv_cache"] = json!(engine
        .config()
        .kv_cache_override
        .unwrap_or(m.kv_cache)
        .as_str());
    report["closed_gate_backend"] = json!(backend_name(engine.config().closed_gate_backend));
    let budget = corpus::token_budget(&root, options, 48)?
        .min(m.cache_size - engine.tokenizer().prefix_tokens.len() as u32);
    let rescorer = if modes.turn {
        let model = lm
            .as_deref_mut()
            .ok_or_else(|| invalid("turn_rescore requires a Qwen3.5 pack"))?;
        let scorer = if let Some(scorer) = existing {
            require(
                scorer.incremental_enabled() == options.incremental_qwen,
                "Turn cache setting mismatch",
            )?;
            scorer.clone()
        } else {
            let config = options
                .turn_config
                .clone()
                .unwrap_or_else(|| default_turn_config(model));
            let scorer = TurnRescorer::new_with_extras(
                engine.backend(),
                model,
                config,
                options.turn_extras.clone(),
            )?
            .with_preserve_digits(options.preserve_digits);
            scorer.configure_incremental(model, options.incremental_qwen, false)?;
            scorer
        };
        if options.incremental_qwen {
            report["incremental_qwen"] = json!(true);
        }
        Some(scorer)
    } else {
        None
    };
    let ilme = ilme(&root, options, engine)?;
    let mut times = ReplayTimings::default();
    let mut gpu_active = 0.;
    let mut shared_gpu = 0.;
    let mut rows = Vec::with_capacity(trials.len());
    // Only preceding hypotheses from this invocation and day may be used.
    // Never read references or later trials into the conditioning context.
    let mut prior = Vec::new();
    let mut prior_day = None;
    let (mut pooled, mut pass2_ms) = (0u64, 0.);
    for (row, trial) in trials.iter().enumerate() {
        options.check_cancel()?;
        let capture = trial.future || options.probes.is_some();
        let mut spikes = trial.recording(path, c, false)?;
        let total = trial.bins + flush;
        spikes.resize(total as usize * c, 0.);
        let mut out = trial.output();
        if !ilme.is_empty() {
            out["ilme_logprobs"] = json!(ilme);
        }
        let mut trace = Trace::default();
        let writer = options
            .probes
            .as_deref()
            .map(|dir| Writer::new(dir, row))
            .transpose()?;
        let mut live: Vec<_> = modes
            .live
            .iter()
            .map(|&m| LiveMode::new(m, options.policy))
            .collect();
        engine.reset_with_options(trial.day, false, false, capture)?;
        let mut pacer = Pacer::new(options.paced);
        for pos in (0..total).step_by(16) {
            options.check_cancel()?;
            let count = (total - pos).min(16);
            let scheduled = pacer.wait_for_arrival(options.cancel.as_deref())?;
            options.check_cancel()?;
            let start = monotonic_ms();
            let was_closed = engine.using_closed_backend();
            let chunk = engine.append(
                &spikes[pos as usize * c..(pos + count) as usize * c],
                count,
                pos >= trial.bins,
            )?;
            let encoded = monotonic_ms();
            shared_gpu += chunk.gpu_ms;
            gpu_active -= chunk.gpu_ms * (live.len() - 1) as f64;
            let last = pos + count == total;
            for mode in &mut live {
                options.check_cancel()?;
                let begin = monotonic_ms();
                mode.step(engine, &chunk, budget, last)?;
                // Count the shared encoder once per mode, while backlog
                // includes earlier searches scheduled for this arrival.
                times.mode(mode.mode.name).record(
                    begin,
                    monotonic_ms(),
                    scheduled,
                    encoded - start,
                );
            }
            times.total.record(start, monotonic_ms(), scheduled, 0.);
            if capture {
                trace.capture(engine, was_closed, &chunk, &trial.ids, trial.future || last)?;
            }
        }
        for mode in &live {
            gpu_active += mode.output.gpu_ms;
            out[mode.mode.name] = decode_json(&mode.output);
            report::add_error(&mut out[mode.mode.name], &trial.reference);
        }
        if let Some(writer) = &writer {
            trace.write(writer)?;
        }
        let first = &live[0].output;
        if let (Some(scorer), Some(model)) = (&rescorer, lm.as_deref_mut()) {
            options.check_cancel()?;
            let start = monotonic_ms();
            let keep = scorer.extras().cross_turn_context_turns as usize;
            if keep > 0 {
                if prior_day != Some(trial.day) {
                    prior.clear();
                    prior_day = Some(trial.day);
                }
                scorer.ensure_session(model)?;
                scorer.set_conversation_context(&prior, scorer.config().format)?;
            }
            let live = join_words(&candidate_words(&first.text, scorer.preserve_digits()));
            let score = if union {
                let bins = optional::<u32>(trial.entry, "revision_bins")?.unwrap_or(trial.bins);
                if bins > engine.manifest().pass2_max_bins {
                    // Avoid applying a bidirectional prefix to the wrong suffix.
                    scorer.rescore_causal_fallback(engine.backend(), model, live)
                } else {
                    let input = RevisionInput {
                        spikes: if engine.config().reuse_frontend {
                            &[]
                        } else {
                            &spikes[..bins as usize * c]
                        },
                        bins,
                        day: trial.day,
                    };
                    scorer.rescore_with_revision(engine.backend(), model, live, Some(input))
                }
            } else {
                scorer.rescore(engine.backend(), model, live)
            };
            scorer.reset_turn();
            let score = score?;
            if let Some(s) = &score {
                pooled += u64::from(s.qwen.pass2_union_candidates);
                pass2_ms += s.qwen.pass2_ms;
            }
            if keep > 0 {
                let text = score.as_ref().map_or_else(
                    || join_words(&candidate_words(&first.text, scorer.preserve_digits())),
                    |s| s.winning_text.clone(),
                );
                if !text.is_empty() {
                    prior.push(text);
                    if prior.len() > keep {
                        prior.remove(0);
                    }
                }
            }
            times
                .mode("turn_rescore")
                .record(start, monotonic_ms(), None, 0.);
            let mut result = score.as_ref().map(score_json).unwrap_or_else(|| json!({}));
            result["text"] = json!(score.as_ref().map_or(&first.text, |v| &v.winning_text));
            report::add_error(&mut result, &trial.reference);
            out["turn_rescore"] = result;
        }
        if modes.pass2 {
            options.check_cancel()?;
            let bins = optional::<u32>(trial.entry, "revision_bins")?
                .unwrap_or(trial.bins.min(engine.manifest().pass2_max_bins));
            let input = if engine.config().reuse_frontend {
                &[][..]
            } else {
                &spikes[..bins as usize * c]
            };
            let start = monotonic_ms();
            let revision = engine.revise(input, bins, trial.day, 1, budget, &first.token_ids)?;
            times.mode("pass2").record(start, monotonic_ms(), None, 0.);
            gpu_active += revision.gpu_ms;
            let mut result = decode_json(&revision);
            result["revision_bins"] = json!(bins);
            report::add_error(&mut result, &trial.reference);
            out["pass2"] = result;
            if let Some(writer) = &writer {
                writer.forced(&engine.probe_forced(&trial.ids, true)?, true)?;
            }
        }
        options.check_cancel()?;
        if trial.future {
            trace.compare_future(path, trial, engine, &spikes, options, &mut out)?;
        }
        engine.discard_turn()?;
        rows.push(out);
    }
    report["trials"] = Value::Array(rows);
    if union {
        report["pass2_union_candidates"] = json!(pooled);
        report["pass2_ms"] = json!(pass2_ms);
    }
    report["gpu_active_ms"] = json!(gpu_active);
    report["shared_encoder_gpu_ms"] = json!(shared_gpu);
    times.write(&mut report)?;
    Ok(report)
}
