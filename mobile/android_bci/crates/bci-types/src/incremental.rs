use crate::{DecodeOutput, Qwen35Format, Result};
use serde::{Deserialize, Serialize};

/// A live turn can produce arbitrarily many distinct candidate lists.
/// Bound the score memo independently of the committed token cache.
pub const QWEN_MEMO_LIMIT: usize = 64;

/// One live Beam-3 hypothesis captured with its raw acoustic tail sum for
/// optional live incremental Qwen3.5 rescoring.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LiveBeamCandidate {
    pub hypothesis: DecodeOutput,
    pub acoustic_tail_sum: f64,
}

/// Output and cache telemetry from one incremental prefix-cached Qwen3.5 call.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Qwen35IncrementalRun {
    pub scores: Vec<f64>,
    pub tokens: Vec<Vec<f32>>,
    pub nodes: u32,
    pub rows: u32,
    pub gpu_ms: f64,
    pub cache_hit_tokens: u32,
    pub advanced_tokens: u32,
    pub rolled_back: bool,
    pub memo_hit: bool,
}

/// Configuration for opt-in live incremental Qwen3.5 Beam-3 rescoring (off by default).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LiveRescoreConfig {
    pub format: Qwen35Format,
    pub lambda: f64,
    pub hysteresis_delta: f64,
    pub include_suffix: bool,
    pub word_boundary_only: bool,
    /// When > 0.0, skip invoking Qwen whenever Beam-3's top-1 hypothesis beats #2
    /// by at least this acoustic log-prob margin (or when all deduplicated texts match).
    #[serde(default)]
    pub margin_threshold: f64,
    /// When true, defer collecting multi-beam terminals until the first nonempty acoustic winner.
    #[serde(default)]
    pub delay_terminal_collection: bool,
    /// Optional adaptive live beam escalation (0 = disabled; 5 or 8 = run fast drafted greedy
    /// by default and escalate only low-confidence arrivals to this beam width + Qwen).
    #[serde(default)]
    pub escalation_beam: u32,
    /// Acoustic confidence threshold triggering adaptive beam escalation when `escalation_beam > 0`.
    #[serde(default)]
    pub escalation_margin: f64,
    /// Opt-in truecasing + question punctuation (`max(logP("."), logP("?"))`) for Qwen input.
    #[serde(default)]
    pub truecase_and_question: bool,
    /// Number of prior finalized turns to retain in the incremental Qwen KV cache (0 = off).
    #[serde(default)]
    pub cross_turn_context_turns: u32,
}

impl Default for LiveRescoreConfig {
    fn default() -> Self {
        Self {
            format: Qwen35Format::SpokenPrompt,
            lambda: 0.60,
            hysteresis_delta: 0.15,
            include_suffix: false,
            word_boundary_only: false,
            margin_threshold: 0.0,
            delay_terminal_collection: false,
            escalation_beam: 0,
            escalation_margin: 1.5,
            truecase_and_question: false,
            cross_turn_context_turns: 0,
        }
    }
}

/// Optional additive Wave 4 enhancements for turn-end rescoring (all off by default).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnRescoreExtras {
    /// When > 0 (e.g., 8), also run bidirectional Pass-2 TurnSearch and pool candidates with causal N-best.
    pub pass2_union_beam: u32,
    /// Blend weight for Pass-2 acoustic log-prob when pooling Causal + Pass-2 (0.0..=1.0).
    pub pass2_weight: f64,
    /// Opt-in truecasing + user proper-noun lexicon + `max(logP("."), logP("?"))` punctuation scoring.
    pub truecase_and_question: bool,
    /// Number of prior finalized turns to retain in incremental Qwen KV cache across turns (0 = off).
    pub cross_turn_context_turns: u32,
    /// Optional user proper-noun lexicon (exact cased surface forms, e.g., `["Dr. Patel", "San Jose"]`).
    pub user_lexicon: Vec<String>,
}

impl Default for TurnRescoreExtras {
    fn default() -> Self {
        Self {
            pass2_union_beam: 0,
            pass2_weight: 0.5,
            truecase_and_question: false,
            cross_turn_context_turns: 0,
            user_lexicon: Vec::new(),
        }
    }
}

/// Per-turn stateful Qwen3.5 prefix cache holding DeltaNet recurrent state,
/// 3-tap causal conv history, GQA KV cache, and final-layer boundary residual.
pub trait Qwen35IncrementalSession: Send {
    fn reset_turn(&mut self);
    fn cached_token_count(&self) -> u32;

    fn prefill_prefix(&mut self, committed_words: &[String], format: Qwen35Format) -> Result<()>;

    fn score_incremental(
        &mut self,
        candidates: &[String],
        format: Qwen35Format,
        include_suffix: bool,
        commit_committed_words: Option<&[String]>,
    ) -> Result<Qwen35IncrementalRun>;

    /// Optional cross-turn conversation context: seeds the prefix cache with prior finalized
    /// turn strings so Qwen retains topic, pronouns, and proper nouns across turns.
    fn set_conversation_context(
        &mut self,
        _previous_turns: &[String],
        _format: Qwen35Format,
    ) -> Result<()> {
        Ok(())
    }

    /// Optional punctuation-aware incremental scoring: when `allow_question && include_suffix`,
    /// scores both trailing `.` and `?` via a shared-prefix trie branch and takes `max(logP("."), logP("?"))`.
    fn score_incremental_with_punct(
        &mut self,
        candidates: &[String],
        format: Qwen35Format,
        include_suffix: bool,
        _allow_question: bool,
        commit_committed_words: Option<&[String]>,
    ) -> Result<Qwen35IncrementalRun> {
        self.score_incremental(candidates, format, include_suffix, commit_committed_words)
    }
}
