#![forbid(unsafe_code)]

pub mod incremental;
pub use incremental::{
    LiveBeamCandidate, LiveRescoreConfig, Qwen35IncrementalRun, Qwen35IncrementalSession,
    TurnRescoreExtras,
};

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

pub type Result<T> = std::result::Result<T, BciError>;

#[derive(Debug, thiserror::Error)]
pub enum BciError {
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("pack validation error: {0}")]
    PackValidation(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("vulkan device lost: {0}")]
    DeviceLost(String),
    #[error("backend error: {0}")]
    Backend(String),
    #[error("language model error: {0}")]
    LanguageModel(String),
    #[error("session poisoned and requires reset: {0}")]
    SessionPoisoned(String),
    #[error("operation cancelled")]
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum BackendKind {
    Cpu = 0,
    Vulkan = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum KvCacheMode {
    Fp16 = 0,
    Q8_0 = 1,
    Q8Decoder = 2,
    Q8Source = 3,
    Q8Cross = 4,
    Q8CrossBlocks = 5,
    Q11_0 = 6,
}

impl KvCacheMode {
    pub fn from_str_name(s: &str) -> Result<Self> {
        match s {
            "fp16" => Ok(Self::Fp16),
            "q8_0" => Ok(Self::Q8_0),
            "q8_decoder" => Ok(Self::Q8Decoder),
            "q8_source" => Ok(Self::Q8Source),
            "q8_cross" => Ok(Self::Q8Cross),
            "q8_cross_blocks" => Ok(Self::Q8CrossBlocks),
            "q11_0" => Ok(Self::Q11_0),
            _ => Err(BciError::PackValidation(format!(
                "unsupported kv_cache mode: {s}"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Q8_0 => "q8_0",
            Self::Q8Decoder => "q8_decoder",
            Self::Q8Source => "q8_source",
            Self::Q8Cross => "q8_cross",
            Self::Q8CrossBlocks => "q8_cross_blocks",
            Self::Q11_0 => "q11_0",
        }
    }

    pub fn packs_cross(self) -> bool {
        !matches!(self, Self::Fp16)
    }

    pub fn packs_encoder(self) -> bool {
        matches!(self, Self::Q8_0 | Self::Q8Source | Self::Q11_0)
    }

    pub fn packs_decoder(self) -> bool {
        matches!(self, Self::Q8_0 | Self::Q8Decoder | Self::Q11_0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum QuantMode {
    Fp16 = 16,
    W8 = 8,
    W6 = 6,
    W4 = 4,
    MixedW4W6 = 46,
}

impl QuantMode {
    pub fn from_str_name(s: &str) -> Result<Self> {
        match s {
            "fp16" => Ok(Self::Fp16),
            "w8" => Ok(Self::W8),
            "w6" => Ok(Self::W6),
            "w4" => Ok(Self::W4),
            "mixed_w4_w6" => Ok(Self::MixedW4W6),
            _ => Err(BciError::PackValidation(format!(
                "unsupported quant mode: {s}"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum UnetCausalMode {
    FrameLnStationary = 0,
    FrameLn = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum NeuralEntryMode {
    DoubleGelu = 0,
    SingleGelu = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum CtcTapMode {
    Encoder = 0,
    Adapter = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum DecodePolicy {
    Unconstrained = 0,
    La3 = 1,
    ConfLa3 = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum WakeMode {
    Always = 0,
    Gated = 1,
    Shadow = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum StopReason {
    None = 0,
    Wait = 1,
    Eos = 2,
    Budget = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum Qwen35Format {
    RawLower = 0,
    SentPeriod = 1,
    SpokenPrompt = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum FettuccinePreAdapterKind {
    None = 0,
    BlockDiagonal128 = 1,
    Dense = 2,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorEntry {
    pub offset: u64,
    pub bytes: u64,
    pub rows: u32,
    pub cols: u32,
    pub bits: u32,  // 4, 6, 8, 16, or 32
    pub group: u32, // 0 for raw/fp16, stride for w8, 32 for w4/w6
    pub raw: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DayAffinesSpec {
    pub day_ids: Vec<i32>,
    pub channel_order: Vec<u32>,
    pub fp32: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SirloinManifest {
    pub schema_version: u32,
    pub metal_version: u32,
    pub split: String,
    pub checkpoint_sha256: String,
    pub val_index_sha256: String,
    pub is_architecture_stub: bool,

    pub d_model: u32,
    pub n_enc_layers: u32,
    pub n_dec_layers: u32,
    pub n_heads: u32,
    pub enc_ffn_dim: u32,
    pub dec_ffn_dim: u32,
    pub in_channels: u32,
    pub chunk_bins: u32,
    pub prefix_sink_bins: u32,
    pub max_source_positions: u32,
    pub neural_capacity: u32,
    pub pass2_max_bins: u32,
    pub prefill_len: u32,
    pub cache_size: u32,
    pub vocab_size: u32,

    pub quant_mode: QuantMode,
    pub kv_cache: KvCacheMode,
    pub unet_causal_mode: UnetCausalMode,
    pub neural_entry_mode: NeuralEntryMode,
    pub ctc_tap: CtcTapMode,
    pub ctc_classes: u32,
    pub blank_id: u32,
    pub center_tau: f32,
    pub lookahead_bins: u32,
    pub widths: Vec<u32>,
    pub fp32_preprocess: bool,

    pub day_affines: DayAffinesSpec,
    pub quant_overrides: HashMap<String, u32>,
    pub tensors: HashMap<String, TensorEntry>,
    pub weight_bytes: u64,
    pub weight_sha256: String,
    pub sidecar_sha256: HashMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FettuccineManifest {
    pub schema_version: u32,
    pub split: String,
    pub checkpoint_sha256: String,
    pub val_index_sha256: String,
    pub condition: String,
    pub is_architecture_stub: bool,
    pub adapter_day: Option<i32>,

    pub d_model: u32,
    pub n_enc_layers: u32,
    pub n_dec_layers: u32,
    pub n_heads: u32,
    pub enc_ffn_dim: u32,
    pub dec_ffn_dim: u32,
    pub in_channels: u32,
    pub capacity_bins: u32,
    pub max_target_positions: u32,
    pub vocab_size: u32,
    pub eval_smooth_sd: f32,
    pub smooth_taps: u32,
    pub group_norm_eps: f32,
    pub widths: Vec<u32>,
    pub quant_mode: QuantMode,
    pub has_day_input: bool,
    pub has_latent_adapter: bool,
    pub pre_adapter_kind: FettuccinePreAdapterKind,
    pub channel_order: Vec<u32>,
    pub day_affines: DayAffinesSpec,

    pub tensors: HashMap<String, TensorEntry>,
    pub weight_bytes: u64,
    pub weight_sha256: String,
    pub sidecar_sha256: HashMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen35Manifest {
    pub schema: u32, // 1 = Apple SIMD-swizzled, 2 = linear row-major
    pub model_name: String,
    pub revision: String,
    pub hidden: u32,
    pub intermediate: u32,
    pub vocabulary: u32,
    pub group_size: u32,
    pub num_layers: u32,
    pub layer_types: Vec<String>,
    pub tensors: HashMap<String, TensorEntry>,
    pub weight_bytes: u64,
    pub weight_sha256: String,
    pub tokenizer_sha256: String,
    pub val_index_sha256: Option<String>,
    pub refine: u32,
}

impl Qwen35Manifest {
    pub const OLMO2: &'static str = "allenai/OLMo-2-0425-1B";
    pub fn is_olmo2(&self) -> bool {
        self.model_name == Self::OLMO2
    }

    /// GQA query heads: 8 for tiny/0.8B/2B, 16 for 4B/9B.
    pub fn num_attention_heads(&self) -> u32 {
        if self.is_olmo2() {
            return 16;
        }
        if self.hidden >= 2560 {
            16
        } else {
            8
        }
    }

    /// GQA key/value heads: 2 for tiny/0.8B/2B, 4 for 4B/9B.
    pub fn num_key_value_heads(&self) -> u32 {
        if self.is_olmo2() {
            return 16;
        }
        if self.hidden >= 2560 {
            4
        } else {
            2
        }
    }

    /// Gated DeltaNet key/query heads: 16 across official 0.8B, 2B, 4B, and 9B.
    pub fn linear_num_key_heads(&self) -> u32 {
        if self.is_olmo2() {
            return 0;
        }
        16
    }

    /// Gated DeltaNet value heads: 16 for tiny/0.8B/2B, 32 for 4B/9B.
    /// When value heads > key heads (4B/9B), each Q/K head is shared by `v_heads / k_heads` (= 2) V heads after conv.
    pub fn linear_num_value_heads(&self) -> u32 {
        if self.is_olmo2() {
            return 0;
        }
        if self.hidden >= 2560 {
            32
        } else {
            16
        }
    }

    pub fn head_dim(&self) -> u32 {
        if self.is_olmo2() {
            return 128;
        }
        256
    }

    /// Linear-attention Q+K+V convolution width (6144 for 0.8B/2B, 8192 for 4B/9B).
    pub fn linear_qkv_dim(&self) -> u32 {
        (2 * self.linear_num_key_heads() + self.linear_num_value_heads()) * 128
    }

    /// Linear-attention fused input projection rows (Q+K+V+Z: 8192 for 0.8B/2B, 12288 for 4B/9B).
    pub fn linear_in_dim(&self) -> u32 {
        if self.is_olmo2() {
            return 0;
        }
        self.linear_qkv_dim() + self.attn_out_dim()
    }

    /// Full-attention fused input projection rows (Q+gate+K+V: 5120 for 0.8B/2B, 10240 for 4B/9B).
    pub fn gqa_in_dim(&self) -> u32 {
        if self.is_olmo2() {
            return 6144;
        }
        (self.num_attention_heads() * 2 + self.num_key_value_heads() * 2) * self.head_dim()
    }

    /// Attention output projection input width (2048 for 0.8B/2B, 4096 for 4B/9B).
    pub fn attn_out_dim(&self) -> u32 {
        if self.is_olmo2() {
            return 2048;
        }
        self.linear_num_value_heads() * 128
    }

    /// DeltaNet A/B projection rows (2 * linear_num_value_heads: 32 or 64).
    pub fn linear_ab_rows(&self) -> u32 {
        self.linear_num_value_heads() * 2
    }

    /// DeltaNet gate vector length (2 * linear_num_value_heads + 128: 160 or 192).
    pub fn linear_gate_len(&self) -> u32 {
        if self.is_olmo2() {
            return 0;
        }
        self.linear_num_value_heads() * 2 + 128
    }

    /// True when the model has an untied output head (`lm_head` separate from `vocab`, e.g., Qwen3.5-9B).
    pub fn has_separate_lm_head(&self) -> bool {
        self.tensors.contains_key("lm_head")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeConfig {
    pub backend: BackendKind,
    pub closed_gate_backend: BackendKind,
    pub kv_cache_override: Option<KvCacheMode>,
    pub wake_mode: WakeMode,
    pub ctc_threshold: f32,
    pub ctc_min_frames: u32,
    pub steps_per_submission: u32,
    pub beam_draft: bool,
    pub reuse_frontend: bool,
    pub revision_draft: bool,
    pub enable_coopmat: bool,
    #[serde(default)]
    pub enable_fp16_activations: bool,
    pub fast_int8: bool,
    pub force_virtual_subgroup16: bool,
    pub force_split_lane: bool,
    pub pipeline_cache_path: Option<PathBuf>,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            backend: BackendKind::Vulkan,
            closed_gate_backend: BackendKind::Vulkan,
            kv_cache_override: None,
            wake_mode: WakeMode::Always,
            ctc_threshold: 0.35,
            ctc_min_frames: 2,
            steps_per_submission: 4,
            beam_draft: true,
            reuse_frontend: false,
            revision_draft: false,
            enable_coopmat: false,
            enable_fp16_activations: false,
            fast_int8: false,
            force_virtual_subgroup16: false,
            force_split_lane: false,
            pipeline_cache_path: None,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BackendCapabilities {
    pub kind: Option<BackendKind>,
    pub device_name: String,
    pub subgroup_size: u32,
    pub min_storage_offset_alignment: u32,
    pub max_storage_buffer_range: u64,
    pub has_fp16: bool,
    #[serde(default)]
    pub has_storage16: bool,
    pub has_int8: bool,
    pub has_coopmat: bool,
    pub has_rounding_rte: bool,
    pub has_neon: bool,
    pub has_i8mm: bool,
    pub has_sme2: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EncoderChunkResult {
    pub ctc_blank_prob_fp16: Vec<f32>,
    pub ctc_nonblank_prob_fp32: Vec<f32>,
    pub encode_ms: f64,
    pub gpu_ms: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DecodeOutput {
    pub token_ids: Vec<i32>,
    pub token_logprobs: Vec<f32>,
    pub text: String,
    pub stop: Option<StopReason>,
    pub mean_logprob: f32,
    pub encode_ms: f64,
    pub decode_ms: f64,
    pub gpu_ms: f64,
    pub gate_open: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ForcedLogitsResult {
    pub logits: Vec<f32>,
    pub encoder_hidden: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnCandidate {
    pub tokens: Vec<i32>,
    pub raw_logprob: f64,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnRescoreConfig {
    pub format: Qwen35Format,
    pub beam: u32,
    pub gamma: f64,
    pub lambda: f64,
    pub beta: f64,
    pub mbr_temperature: Option<f64>,
}

impl TurnRescoreConfig {
    pub fn qwen08b() -> Self {
        Self {
            format: Qwen35Format::SpokenPrompt,
            beam: 8,
            gamma: 0.15,
            lambda: 0.60,
            beta: 3.0,
            mbr_temperature: None,
        }
    }

    pub fn qwen2b() -> Self {
        Self {
            format: Qwen35Format::SentPeriod,
            beam: 16,
            gamma: 0.22,
            lambda: 0.60,
            beta: -1.0,
            mbr_temperature: None,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TurnRescoreResult {
    pub live_text: String,
    pub whisper_top1: String,
    pub winning_text: String,
    pub candidate_count: u32,
    pub nbest_ms: f64,
    pub ilme_ms: f64,
    pub lm_ms: f64,
    pub total_ms: f64,
}

#[derive(Debug, Clone, Default)]
pub struct PackSource {
    pub directory_path: Option<PathBuf>,
    pub file_fds: HashMap<String, i32>,
    pub owns_fds: bool,
}

impl PackSource {
    pub fn from_dir(path: impl Into<PathBuf>) -> Self {
        Self {
            directory_path: Some(path.into()),
            file_fds: HashMap::new(),
            owns_fds: false,
        }
    }
}

/// Abstract backend trait for SIRLOIN causal streaming, same-weights Pass-2, and TurnSearch/ILME.
pub trait SirloinBackend: Send {
    fn capabilities(&self) -> BackendCapabilities;
    fn manifest(&self) -> &SirloinManifest;

    fn reset(&mut self, day: i32) -> Result<()>;
    fn set_day_affine_override(
        &mut self,
        blocks_physical: &[f32],
        bias_native: &[f32],
    ) -> Result<()>;

    fn encode_chunk(
        &mut self,
        spikes: &[f32],
        count: u32,
        is_flush: bool,
    ) -> Result<EncoderChunkResult>;

    /// Gate-only encode for closed-gate idle packets (skips cross-KV projection, and skips
    /// encoder on adapter-tap packs when implemented). Default falls back to `encode_chunk`.
    fn encode_chunk_gate_only(
        &mut self,
        spikes: &[f32],
        count: u32,
        is_flush: bool,
    ) -> Result<EncoderChunkResult> {
        self.encode_chunk(spikes, count, is_flush)
    }

    /// Returns true if this backend defers encoder/cross-KV work during `encode_chunk_gate_only`
    /// and must have `finish_gate_encode()` called upon waking.
    fn can_defer_gate_encode(&self) -> bool {
        false
    }

    /// Completes any deferred encoder + cross-KV projections accumulated during
    /// `encode_chunk_gate_only` calls. Returns GPU time in ms.
    fn finish_gate_encode(&mut self) -> Result<f64> {
        Ok(0.0)
    }

    fn decode_live(
        &mut self,
        prompt_prefix: &[i32],
        beam: u32,
        max_new_tokens: u32,
        final_arrival: bool,
    ) -> Result<DecodeOutput>;

    /// Live decoder search with an optional speculative draft tail (e.g., previous
    /// arrival's uncommitted tokens). Backends verify the draft in one prefill pass
    /// with bit-exact output parity. Default delegates to `decode_live`.
    fn decode_live_with_draft(
        &mut self,
        prompt_prefix: &[i32],
        beam: u32,
        max_new_tokens: u32,
        final_arrival: bool,
        _draft: &[i32],
    ) -> Result<DecodeOutput> {
        self.decode_live(prompt_prefix, beam, max_new_tokens, final_arrival)
    }

    /// Optional chained active arrival (`encode_chunk` + `decode_live_with_draft`),
    /// allowing GPU backends to eliminate the host fence stall between encode and decode.
    #[allow(clippy::too_many_arguments)]
    fn encode_and_decode_live(
        &mut self,
        spikes: &[f32],
        count: u32,
        is_flush: bool,
        prompt_prefix: &[i32],
        beam: u32,
        max_new_tokens: u32,
        final_arrival: bool,
        draft: &[i32],
    ) -> Result<(EncoderChunkResult, DecodeOutput)> {
        let enc = self.encode_chunk(spikes, count, is_flush)?;
        let dec =
            self.decode_live_with_draft(prompt_prefix, beam, max_new_tokens, final_arrival, draft)?;
        Ok((enc, dec))
    }

    fn score_forced_tail(&mut self, prompt_prefix: &[i32], tail_tokens: &[i32]) -> Result<f32>;

    fn revise_turn(
        &mut self,
        full_spikes: &[f32],
        arrived_bins: u32,
        day: i32,
        beam: u32,
        max_new_tokens: u32,
        live_draft: &[i32],
    ) -> Result<DecodeOutput>;

    fn discard_turn(&mut self) -> Result<()>;

    fn prepare_ilme_background(&mut self) -> Result<()>;
    fn turn_nbest(&mut self, beam: u32, max_new_tokens: u32) -> Result<Vec<TurnCandidate>>;
    fn ilme_background_logprobs(&mut self, paths: &[Vec<i32>]) -> Result<Vec<f64>>;

    /// Runs same-weights bidirectional Pass-2 encoding + TurnSearch N-best for
    /// optional Causal + Pass-2 union turn-end rescoring. Default returns empty.
    fn turn_nbest_revision(
        &mut self,
        _full_spikes: &[f32],
        _arrived_bins: u32,
        _day: i32,
        _beam: u32,
        _max_new_tokens: u32,
    ) -> Result<Vec<TurnCandidate>> {
        Ok(Vec::new())
    }

    /// Teacher-forces candidate token paths against the latest bidirectional Pass-2
    /// cross-KV cache (populated by `turn_nbest_revision`). Default returns empty.
    fn score_revision_paths(&mut self, _paths: &[Vec<i32>]) -> Result<Vec<f64>> {
        Ok(Vec::new())
    }

    /// Teacher-forces candidate token paths against the current live causal cross-KV cache.
    fn score_live_paths(&mut self, _paths: &[Vec<i32>]) -> Result<Vec<f64>> {
        Ok(Vec::new())
    }

    fn probe_forced(
        &mut self,
        prompt_prefix: &[i32],
        bidirectional_revision: bool,
    ) -> Result<ForcedLogitsResult>;

    /// Opt in to capturing all live Beam-3 candidates on subsequent `decode_live` calls.
    fn set_capture_live_nbest(&mut self, _enabled: bool) {}

    /// Live Beam-3 candidates from the most recent `decode_live` call when capture is enabled.
    fn last_live_candidates(&self) -> Vec<LiveBeamCandidate> {
        Vec::new()
    }
}

/// Abstract backend trait for offline whole-sentence FETTUCCINE Whisper decoding.
pub trait FettuccineBackend: Send {
    fn capabilities(&self) -> BackendCapabilities;
    fn manifest(&self) -> &FettuccineManifest;

    fn set_pre_adapter(
        &mut self,
        kind: FettuccinePreAdapterKind,
        weights: &[f32],
        bias: &[f32],
        gain: &[f32],
    ) -> Result<()>;

    fn clear_pre_adapter(&mut self) -> Result<()>;

    fn decode_trial(
        &mut self,
        spikes: &[f32],
        num_bins: u32,
        day_id: i32,
        max_new_tokens: u32,
        beam: u32,
    ) -> Result<DecodeOutput>;

    fn probe_trial(
        &mut self,
        spikes: &[f32],
        num_bins: u32,
        day_id: i32,
        decoder_input_ids: &[i32],
    ) -> Result<ForcedLogitsResult>;
}

/// Abstract backend trait for Qwen3.5-0.8B / 2B Base turn-end trie rescoring.
pub trait Qwen35Backend: Send {
    fn capabilities(&self) -> BackendCapabilities;
    fn manifest(&self) -> &Qwen35Manifest;
    fn weight_bytes(&self) -> u64;

    fn score_candidates(
        &mut self,
        candidates: &[String],
        format: Qwen35Format,
        force_flat_control: bool,
    ) -> Result<Vec<f64>>;

    /// Creates a per-turn stateful prefix-cached Qwen3.5 session if supported.
    fn create_incremental_session(&mut self) -> Result<Option<Box<dyn Qwen35IncrementalSession>>> {
        Ok(None)
    }
}
