//! Select a live hypothesis without changing the acoustic beam search.
#![forbid(unsafe_code)]

use super::{QwenTelemetry, TurnRescorer};
use crate::tokenizer::{candidate_words, join_words, split_words, Truecaser, Words};
use crate::{
    invalid, require, DecodeOutput, LiveBeamCandidate, LiveRescoreConfig, Qwen35IncrementalSession,
    Result, SearchPolicy, StopReason, TurnCandidate, WhisperTokenizer,
};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct LiveRescoreDecision {
    pub hypothesis: DecodeOutput,
    pub accepted_rewrite: bool,
    pub bypass_acoustic_hysteresis: bool,
}

impl LiveRescoreDecision {
    fn acoustic(hypothesis: &DecodeOutput) -> Self {
        Self {
            hypothesis: hypothesis.clone(),
            accepted_rewrite: true,
            bypass_acoustic_hysteresis: false,
        }
    }
}

pub struct LiveIncrementalRescorer {
    config: LiveRescoreConfig,
    last_boundaries: Vec<Words>,
    preserve_digits: bool,
    truecaser: Option<Arc<Truecaser>>,
}

fn finished(hyp: &DecodeOutput) -> bool {
    matches!(hyp.stop, Some(StopReason::Wait | StopReason::Eos))
}

impl LiveIncrementalRescorer {
    pub fn validate_config(config: &LiveRescoreConfig) -> Result<()> {
        if !config.lambda.is_finite()
            || config.lambda < 0.
            || !config.hysteresis_delta.is_finite()
            || config.hysteresis_delta < 0.
            || !config.margin_threshold.is_finite()
            || config.margin_threshold < 0.
            || !matches!(config.escalation_beam, 0 | 3 | 5 | 8)
            || !config.escalation_margin.is_finite()
            || config.escalation_margin < 0.
            || config.cross_turn_context_turns > 2
        {
            return Err(invalid(
                "Invalid live Qwen weight, hysteresis, margin, beam or history length",
            ));
        }
        Ok(())
    }

    pub fn new(config: LiveRescoreConfig) -> Result<Self> {
        Self::validate_config(&config)?;
        Ok(Self {
            config,
            last_boundaries: Vec::new(),
            preserve_digits: false,
            truecaser: config
                .truecase_and_question
                .then(|| Arc::new(Truecaser::new(&[]))),
        })
    }

    pub fn config(&self) -> LiveRescoreConfig {
        self.config
    }

    pub fn with_language_options(mut self, user_lexicon: &[String], preserve_digits: bool) -> Self {
        if !user_lexicon.is_empty() {
            self.truecaser = Some(Arc::new(Truecaser::new(user_lexicon)));
        }
        self.preserve_digits = preserve_digits;
        self
    }

    pub fn reset_turn(&mut self) {
        self.last_boundaries.clear();
    }

    pub fn select(
        &mut self,
        lm: &mut dyn Qwen35IncrementalSession,
        candidates: &[LiveBeamCandidate],
        tokenizer: &WhisperTokenizer,
        policy: &SearchPolicy,
        display_tail_acoustic: Option<&mut dyn FnMut() -> Result<f64>>,
        timing: &mut QwenTelemetry,
    ) -> Result<Option<LiveRescoreDecision>> {
        let committed = &policy.committed;
        let mut terminal = Vec::with_capacity(candidates.len());
        for candidate in candidates {
            let hyp = &candidate.hypothesis;
            if !finished(hyp) {
                continue;
            }
            require(
                hyp.token_ids.starts_with(committed)
                    && hyp.token_ids.len() == hyp.token_logprobs.len(),
                "Invalid live beam prefix or token scores",
            )?;
            require(
                hyp.token_logprobs.iter().all(|v| v.is_finite()),
                "Nonfinite live beam token score",
            )?;
            terminal.push(TurnCandidate {
                tokens: hyp.token_ids.clone(),
                raw_logprob: candidate.acoustic_tail_sum,
                text: tokenizer.text(&hyp.token_ids)?,
            });
        }
        // The LM cannot score "no words yet". Never let it overrule that
        // acoustic decision, or claim confidence while it is a live rival.
        let blank =
            |path: &TurnCandidate| candidate_words(&path.text, self.preserve_digits).is_empty();
        if terminal.first().is_some_and(blank) {
            return Ok(None);
        }
        let contested = terminal.iter().any(blank);
        if self.config.margin_threshold > 0. {
            if let Some(first) = terminal.first() {
                // Whisper orders terminals by length-penalized score. Keep
                // its actual winner, comparing raw acoustic sums against
                // the strongest *different* text before pooling aliases.
                let top = candidate_words(&first.text, self.preserve_digits);
                let mut competitor = f64::NEG_INFINITY;
                for path in &terminal {
                    require(path.raw_logprob.is_finite(), "invalid Whisper score")?;
                    if candidate_words(&path.text, self.preserve_digits) != top {
                        competitor = competitor.max(path.raw_logprob);
                    }
                }
                if first.raw_logprob - competitor >= self.config.margin_threshold {
                    let best = candidates
                        .iter()
                        .find(|c| finished(&c.hypothesis))
                        .expect("a terminal was collected");
                    // A subsequent close contest must not reuse this
                    // unscored decision as a cached joint winner.
                    self.last_boundaries.clear();
                    timing.live_qwen_skipped_margin += 1;
                    // Nothing compared this text with the display. Leave that
                    // to the ordinary acoustic check in SearchPolicy.
                    return Ok(Some(LiveRescoreDecision::acoustic(&best.hypothesis)));
                }
            }
        }
        let paths = TurnRescorer::deduplicate_with_digits(&terminal, self.preserve_digits)?;
        if paths.is_empty() {
            return Ok(None);
        }

        // Pool distinct tokenizations, retaining the strongest individual
        // path's stop reason and confidence values for the display.
        let hypothesis = |i: usize| {
            candidates
                .iter()
                .map(|c| &c.hypothesis)
                .find(|hyp| finished(hyp) && hyp.token_ids == paths[i].tokens)
                .expect("deduplication retains an original terminal path")
        };
        let old = candidate_words(&tokenizer.text(&policy.display)?, self.preserve_digits);
        let old_text = join_words(&old);
        let display_index = paths.iter().position(|p| p.text == old_text);
        let words: Vec<_> = paths.iter().map(|p| split_words(&p.text)).collect();
        let compare = !old.is_empty()
            && policy.display.starts_with(committed)
            && words.iter().any(|row| !row.starts_with(&old));
        if paths.len() == 1 && !compare {
            return Ok(Some(LiveRescoreDecision::acoustic(hypothesis(0))));
        }

        if self.config.word_boundary_only {
            let mut boundaries = words.clone();
            for (i, row) in boundaries.iter_mut().enumerate() {
                if hypothesis(i).stop != Some(StopReason::Eos) {
                    row.pop();
                }
            }
            boundaries.sort_unstable();
            boundaries.dedup();
            if boundaries == self.last_boundaries {
                // Keep the joint winner on a repeated packet, but use fresh
                // acoustic stop evidence for the endpoint hold.
                return Ok(display_index.map(|i| LiveRescoreDecision::acoustic(hypothesis(i))));
            }
            self.last_boundaries = boundaries;
        }

        let mut texts: Words = paths.iter().map(|p| p.text.clone()).collect();
        // An out-of-beam display is a comparator. Exclude it from both the
        // candidate search and the posterior confidence calculation.
        let mut old_acoustic = None;
        if compare && display_index.is_none() {
            if let Some(score) = display_tail_acoustic {
                old_acoustic = Some(score()?);
                texts.push(old_text);
            }
        }
        let mut committed_words =
            candidate_words(&tokenizer.text(committed)?, self.preserve_digits);
        if let Some(names) = &self.truecaser {
            for text in &mut texts {
                *text = names.apply(text);
            }
            committed_words = split_words(&names.apply(&join_words(&committed_words)));
        }
        timing.live_qwen_calls += 1;
        let start = Instant::now();
        let run = lm.score_incremental_with_punct(
            &texts,
            self.config.format,
            self.config.include_suffix,
            self.config.truecase_and_question,
            Some(&committed_words),
        )?;
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        require(
            run.scores.len() == texts.len(),
            "Incomplete live Qwen scores",
        )?;
        let joint_score = |acoustic: f64, i: usize| -> Result<f64> {
            let score = acoustic + self.config.lambda * run.scores[i];
            require(score.is_finite(), "Nonfinite live Qwen score")?;
            Ok(score)
        };
        let mut joint = paths
            .iter()
            .enumerate()
            .map(|(i, path)| joint_score(path.raw_logprob, i))
            .collect::<Result<Vec<_>>>()?;
        let previous = match display_index {
            Some(i) => Some(joint[i]),
            None => old_acoustic
                .map(|score| joint_score(score, paths.len()))
                .transpose()?,
        };
        timing.record(&run, elapsed);
        timing.question_scoring |= self.config.include_suffix
            && self.config.truecase_and_question
            && self.config.format != crate::Qwen35Format::RawLower;
        let winner =
            (1..joint.len()).fold(0, |best, i| if joint[i] > joint[best] { i } else { best });
        let mut best = hypothesis(winner).clone();
        if compare && !words[winner].starts_with(&old) {
            let length = (best.token_ids.len() - committed.len() + 1) as f64;
            if previous.is_none_or(|v| (joint[winner] - v) / length < self.config.hysteresis_delta)
            {
                return Ok(Some(LiveRescoreDecision {
                    hypothesis: display_index.map_or(best, |i| hypothesis(i).clone()),
                    accepted_rewrite: false,
                    bypass_acoustic_hysteresis: true,
                }));
            }
        }

        if contested {
            return Ok(Some(LiveRescoreDecision {
                hypothesis: best,
                accepted_rewrite: true,
                bypass_acoustic_hysteresis: true,
            }));
        }
        let peak = joint[winner];
        let mut total = 0.;
        for weight in &mut joint {
            *weight = (*weight - peak).exp();
            total += *weight;
        }
        for t in committed.len()..best.token_ids.len() {
            let mut mass = 0.;
            for (weight, path) in joint.iter_mut().zip(&paths) {
                // Diverged paths cannot vote for a later matching token.
                if path.tokens.get(t) != Some(&best.token_ids[t]) {
                    *weight = 0.;
                }
                mass += *weight;
            }
            let confidence = (mass / total).max(1e-12).ln() as f32;
            best.token_logprobs[t] = best.token_logprobs[t].max(confidence);
        }
        Ok(Some(LiveRescoreDecision {
            hypothesis: best,
            accepted_rewrite: true,
            bypass_acoustic_hysteresis: true,
        }))
    }
}
