//! Select a live hypothesis without changing the acoustic beam search.
#![forbid(unsafe_code)]

use super::{QwenTelemetry, TurnRescorer};
use crate::tokenizer::{join_words, normalized_words, split_words, Words};
use crate::{
    invalid, require, DecodeOutput, LiveBeamCandidate, LiveRescoreConfig, Qwen35IncrementalSession,
    Result, SearchPolicy, StopReason, TurnCandidate, WhisperTokenizer,
};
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
}

fn finished(hyp: &DecodeOutput) -> bool {
    matches!(hyp.stop, Some(StopReason::Wait | StopReason::Eos))
}

impl LiveIncrementalRescorer {
    pub fn new(config: LiveRescoreConfig) -> Result<Self> {
        if !config.lambda.is_finite()
            || config.lambda < 0.
            || !config.hysteresis_delta.is_finite()
            || config.hysteresis_delta < 0.
            || !config.margin_threshold.is_finite()
            || config.margin_threshold < 0.
        {
            return Err(invalid("Invalid live Qwen weight, hysteresis or margin"));
        }
        Ok(Self {
            config,
            last_boundaries: Vec::new(),
        })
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
        let blank = |path: &TurnCandidate| normalized_words(&path.text).is_empty();
        if terminal.first().is_some_and(blank) {
            return Ok(None);
        }
        let contested = terminal.iter().any(blank);
        if self.config.margin_threshold > 0. {
            if let Some(first) = terminal.first() {
                // Whisper orders terminals by length-penalized score. Keep
                // its actual winner, comparing raw acoustic sums against
                // the strongest *different* text before pooling aliases.
                let top = normalized_words(&first.text);
                let mut competitor = f64::NEG_INFINITY;
                for path in &terminal {
                    require(path.raw_logprob.is_finite(), "invalid Whisper score")?;
                    if normalized_words(&path.text) != top {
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
        let paths = TurnRescorer::deduplicate(&terminal)?;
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
        let old = normalized_words(&tokenizer.text(&policy.display)?);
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
        let committed_words = normalized_words(&tokenizer.text(committed)?);
        timing.live_qwen_calls += 1;
        let start = Instant::now();
        let run = lm.score_incremental(
            &texts,
            self.config.format,
            self.config.include_suffix,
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
