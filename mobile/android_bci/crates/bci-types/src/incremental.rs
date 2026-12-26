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
}
