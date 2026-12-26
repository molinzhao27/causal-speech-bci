//! Stateful streaming guard around a device backend. An error after a backend
//! call may leave a partial convolution halo or KV write. Only reset can
//! establish a usable stream again.
#![forbid(unsafe_code)]
use crate::{
    invalid, validate_spikes, BackendCapabilities, BciError, DecodeOutput, EncoderChunkResult,
    ForcedLogitsResult, LiveBeamCandidate, Result, RuntimeConfig, SirloinBackend, SirloinManifest,
    SirloinPackData, WakeMode, WhisperTokenizer,
};
use std::sync::Arc;

/// Object-safe access without requiring trait-object upcasting.
pub trait AsSirloinBackend {
    fn as_backend(&self) -> &dyn SirloinBackend;
    fn as_backend_mut(&mut self) -> &mut dyn SirloinBackend;
}
impl<T: SirloinBackend> AsSirloinBackend for T {
    fn as_backend(&self) -> &dyn SirloinBackend {
        self
    }
    fn as_backend_mut(&mut self) -> &mut dyn SirloinBackend {
        self
    }
}

/// Optional hooks for optimized devices. A plain SirloinBackend can instead
/// complete deferred gate work lazily at its next full encode or decode.
/// Probes need actual argmax winners, which cannot be inferred from rounded
/// blank probabilities in a multiclass model.
pub trait SirloinExtras: SirloinBackend + AsSirloinBackend {
    fn bind_recording_day(&mut self, day: i32) -> Result<()>;
    fn finish_gate(&mut self) -> Result<f64> {
        Ok(0.)
    }
    fn ctc_blank_winners(&self) -> Option<&[u8]> {
        None
    }
    fn last_encoder_hidden(&self) -> Option<&[f32]> {
        None
    }
    fn set_fast_int8(&mut self, _enabled: bool) -> Result<()> {
        Ok(())
    }
    fn can_batch_preroll(&self) -> bool {
        false
    }
}

/// A backend that exposes CTC winners separately from the frozen interface.
/// Use [StreamingBackend::with_ctc_probe] to wrap a native method directly.
pub trait CtcProbe: AsSirloinBackend + Send {
    fn blank_winners(&self) -> &[u8];
}

struct Probed<T> {
    model: T,
    read: fn(&T) -> &[u8],
}
impl<T: SirloinBackend> AsSirloinBackend for Probed<T> {
    fn as_backend(&self) -> &dyn SirloinBackend {
        &self.model
    }
    fn as_backend_mut(&mut self) -> &mut dyn SirloinBackend {
        &mut self.model
    }
}
impl<T: SirloinBackend> CtcProbe for Probed<T> {
    fn blank_winners(&self) -> &[u8] {
        (self.read)(&self.model)
    }
}

pub enum StreamingBackend {
    Standard(Box<dyn SirloinBackend>),
    Probed(Box<dyn CtcProbe>),
    Extended(Box<dyn SirloinExtras>),
}
impl StreamingBackend {
    /// Keep the device's last CTC argmax available after type erasure. The
    /// callback borrows the original rows without rounding or recomputation.
    pub fn with_ctc_probe<T: SirloinBackend + 'static>(model: T, read: fn(&T) -> &[u8]) -> Self {
        Self::Probed(Box::new(Probed { model, read }))
    }
    fn blank_winners(&self) -> Option<&[u8]> {
        match self {
            Self::Standard(_) => None,
            Self::Probed(b) => Some(b.blank_winners()),
            Self::Extended(b) => b.ctc_blank_winners(),
        }
    }
    fn model(&self) -> &dyn SirloinBackend {
        match self {
            Self::Standard(b) => b.as_ref(),
            Self::Probed(b) => b.as_backend(),
            Self::Extended(b) => b.as_backend(),
        }
    }
    fn model_mut(&mut self) -> &mut dyn SirloinBackend {
        match self {
            Self::Standard(b) => b.as_mut(),
            Self::Probed(b) => b.as_backend_mut(),
            Self::Extended(b) => b.as_backend_mut(),
        }
    }
    fn extras(&self) -> Option<&dyn SirloinExtras> {
        match self {
            Self::Extended(b) => Some(b.as_ref()),
            _ => None,
        }
    }
}

struct Arrival {
    spikes: Vec<f32>,
    count: u32,
    flush: bool,
}

pub struct StreamingSession {
    config: RuntimeConfig,
    main: StreamingBackend,
    idle: Option<StreamingBackend>,
    tokenizer: Arc<WhisperTokenizer>,
    affines: Option<Arc<[f32]>>,
    pending: Vec<Arrival>,
    ready: bool,
    poisoned: bool,
    studio: bool,
    gate_open: bool,
    closed: bool,
    gate_encoder: bool,
    chain_live: bool,
    chained_arrivals: u64,
    gate_only_calls: u64,
    partial: bool,
    arrived: u32,
    mask: u32,
    day: i32,
    reset_day: i32,
    has_override: bool,
}

pub type CausalStreamingEngine = StreamingSession;

impl StreamingSession {
    pub fn new(
        model: Box<dyn SirloinBackend>,
        tokenizer: impl Into<Arc<WhisperTokenizer>>,
        config: RuntimeConfig,
    ) -> Result<Self> {
        Self::with_backends(StreamingBackend::Standard(model), None, tokenizer, config)
    }

    pub fn with_closed_backend(
        model: Box<dyn SirloinBackend>,
        idle: Box<dyn SirloinBackend>,
        tokenizer: impl Into<Arc<WhisperTokenizer>>,
        config: RuntimeConfig,
    ) -> Result<Self> {
        Self::with_backends(
            StreamingBackend::Standard(model),
            Some(StreamingBackend::Standard(idle)),
            tokenizer,
            config,
        )
    }

    pub fn with_backends(
        main: StreamingBackend,
        idle: Option<StreamingBackend>,
        tokenizer: impl Into<Arc<WhisperTokenizer>>,
        config: RuntimeConfig,
    ) -> Result<Self> {
        if !(0.0..=1.0).contains(&config.ctc_threshold)
            || !(1..=32).contains(&config.ctc_min_frames)
        {
            return Err(invalid("invalid CTC wake settings"));
        }
        let manifest = main.model().manifest();
        if let Some(other) = idle.as_ref().map(|m| m.model().manifest()) {
            if other.weight_sha256 != manifest.weight_sha256
                || other.val_index_sha256 != manifest.val_index_sha256
                || other.in_channels != manifest.in_channels
            {
                return Err(invalid("closed-gate model mismatch"));
            }
        }
        let tokenizer = tokenizer.into();
        if manifest.in_channels == 0
            || tokenizer.prefix_tokens.len() >= manifest.cache_size as usize
            || tokenizer
                .prefix_tokens
                .iter()
                .any(|&id| id as usize >= tokenizer.bytes.len())
        {
            return Err(invalid("invalid streaming or tokenizer dimensions"));
        }
        Ok(Self {
            main,
            idle,
            tokenizer,
            config,
            affines: None,
            pending: Vec::new(),
            ready: false,
            poisoned: false,
            studio: false,
            gate_open: false,
            closed: false,
            gate_encoder: false,
            chain_live: true,
            chained_arrivals: 0,
            gate_only_calls: 0,
            partial: false,
            arrived: 0,
            mask: 0,
            day: -1,
            reset_day: -1,
            has_override: false,
        })
    }

    /// Retain only the small calibration table and tokenizer for standard
    /// backends, so a day switch never requires dropping an open turn.
    pub fn from_pack(
        model: Box<dyn SirloinBackend>,
        pack: &SirloinPackData,
        config: RuntimeConfig,
    ) -> Result<Self> {
        if model.manifest().weight_sha256 != pack.manifest.weight_sha256
            || model.manifest().val_index_sha256 != pack.manifest.val_index_sha256
            || model.manifest().day_affines.day_ids != pack.manifest.day_affines.day_ids
        {
            return Err(invalid("streaming model and pack mismatch"));
        }
        Self::new(model, pack.tokenizer.clone(), config)?
            .with_day_affines(pack.day_affines.as_slice())
    }
    pub fn with_day_affines(mut self, affines: impl Into<Arc<[f32]>>) -> Result<Self> {
        let affines = affines.into();
        let m = self.manifest();
        if m.day_affines
            .day_ids
            .len()
            .checked_mul(m.in_channels as usize)
            .and_then(|n| n.checked_mul(129))
            != Some(affines.len())
            || affines.iter().any(|v| !v.is_finite())
        {
            return Err(invalid("day affine table does not match the pack"));
        }
        self.affines = Some(affines);
        Ok(self)
    }
    pub fn manifest(&self) -> &SirloinManifest {
        self.main.model().manifest()
    }
    pub fn capabilities(&self) -> BackendCapabilities {
        self.main.model().capabilities()
    }
    pub fn config(&self) -> &RuntimeConfig {
        &self.config
    }
    pub fn tokenizer(&self) -> &WhisperTokenizer {
        &self.tokenizer
    }
    pub fn shared_tokenizer(&self) -> Arc<WhisperTokenizer> {
        Arc::clone(&self.tokenizer)
    }
    pub fn arrived_bins(&self) -> u32 {
        self.arrived
    }
    pub fn gate_open(&self) -> bool {
        self.gate_open
    }
    pub fn recording_day(&self) -> i32 {
        self.day
    }
    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }
    pub fn using_closed_backend(&self) -> bool {
        self.closed
    }
    pub fn is_ready(&self) -> bool {
        self.ready && !self.poisoned
    }
    pub fn backend(&mut self) -> &mut dyn SirloinBackend {
        self.main.model_mut()
    }
    // Only the main decoder runs live search, including after a gated wake.
    pub fn set_capture_live_nbest(&mut self, enabled: bool) {
        self.main.model_mut().set_capture_live_nbest(enabled);
    }
    pub fn last_live_candidates(&self) -> Vec<LiveBeamCandidate> {
        self.main.model().last_live_candidates()
    }
    fn current(&self) -> &StreamingBackend {
        if self.closed {
            self.idle.as_ref().expect("closed stream has an idle model")
        } else {
            &self.main
        }
    }
    fn current_mut(&mut self) -> &mut dyn SirloinBackend {
        if self.closed {
            self.idle
                .as_mut()
                .expect("closed stream has an idle model")
                .model_mut()
        } else {
            self.main.model_mut()
        }
    }
    pub fn ctc_blank_winners(&self) -> Option<&[u8]> {
        self.current().blank_winners()
    }
    fn check_ready(&self) -> Result<()> {
        if self.poisoned {
            Err(BciError::SessionPoisoned("streaming backend failed".into()))
        } else if !self.ready {
            Err(invalid("reset the streaming session before use"))
        } else {
            Ok(())
        }
    }
    fn step<T>(&mut self, action: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        self.poisoned = true;
        let result = action(self)?;
        self.poisoned = false;
        Ok(result)
    }
    pub fn reset(&mut self, day: i32) -> Result<()> {
        self.reset_with_options(day, false, false, false)
    }
    pub fn reset_with_options(
        &mut self,
        day: i32,
        studio: bool,
        speaking: bool,
        probing: bool,
    ) -> Result<()> {
        if day < -1 {
            return Err(invalid("invalid recording day"));
        }
        self.ready = false;
        self.step(|s| {
            s.studio = studio;
            s.gate_open = if studio {
                speaking
            } else {
                s.config.wake_mode == WakeMode::Always
            };
            let gated = !s.gate_open && (studio || s.config.wake_mode == WakeMode::Gated);
            s.closed = gated && s.idle.is_some();
            if s.has_override {
                s.main.model_mut().set_day_affine_override(&[], &[])?;
                if let Some(idle) = &mut s.idle {
                    idle.model_mut().set_day_affine_override(&[], &[])?;
                }
                s.has_override = false;
            }
            s.current_mut().reset(day)?;
            s.gate_encoder = !probing && gated;
            s.pending.clear();
            s.day = day;
            s.reset_day = day;
            s.partial = false;
            s.arrived = 0;
            s.mask = 0;
            s.ready = true;
            Ok(())
        })
    }

    fn apply_day(&mut self, day: i32) -> Result<()> {
        let model = self.main.model_mut();
        if day == self.reset_day {
            model.set_day_affine_override(&[], &[])?;
            self.has_override = false;
            return Ok(());
        }
        let m = model.manifest();
        let c = m.in_channels as usize;
        self.has_override = true;
        if let Some(index) = m.day_affines.day_ids.iter().position(|&id| id == day) {
            let table = self.affines.as_ref().ok_or_else(|| {
                invalid("live day binding needs the pack affine table or SirloinExtras")
            })?;
            let base = index * c * 129;
            let (weights, bias) = table[base..base + c * 129].split_at(c * 128);
            model.set_day_affine_override(weights, bias)
        } else {
            // An uncalibrated day has the same physical block identity as -1.
            let mut identity = vec![0.; 128 * c];
            for i in 0..c {
                identity[128 * i + i % 128] = 1.;
            }
            model.set_day_affine_override(&identity, &vec![0.; c])
        }
    }
    pub fn bind_recording_day(&mut self, day: i32) -> Result<()> {
        self.check_ready()?;
        if day < -1 {
            return Err(invalid("invalid day binding"));
        }
        if self.day == day {
            return Ok(());
        }
        self.step(|s| {
            s.ensure_live()?;
            match &mut s.main {
                StreamingBackend::Extended(b) => b.bind_recording_day(day)?,
                StreamingBackend::Standard(_) | StreamingBackend::Probed(_) => s.apply_day(day)?,
            }
            s.day = day;
            Ok(())
        })
    }
    pub fn set_day_affine_override(&mut self, blocks: &[f32], bias: &[f32]) -> Result<()> {
        self.check_ready()?;
        let c = self.manifest().in_channels as usize;
        let clear = blocks.is_empty() && bias.is_empty();
        if (!clear && (blocks.len() != 128 * c || bias.len() != c))
            || blocks.iter().chain(bias).any(|v| {
                !v.is_finite()
                    || (!self.manifest().fp32_preprocess && !half::f16::from_f32(*v).is_finite())
            })
        {
            return Err(invalid("invalid physical day affine blocks or bias"));
        }
        self.step(|s| {
            s.ensure_live()?;
            s.has_override = true;
            if clear && s.main.extras().is_none() {
                s.apply_day(s.day)?;
            } else {
                s.main.model_mut().set_day_affine_override(blocks, bias)?;
                s.has_override = !clear;
            }
            if let Some(idle) = &mut s.idle {
                idle.model_mut().set_day_affine_override(blocks, bias)?;
            }
            Ok(())
        })
    }
    pub fn set_fast_int8(&mut self, enabled: bool) -> Result<()> {
        if self.poisoned {
            self.check_ready()?;
        }
        self.step(|s| {
            if let StreamingBackend::Extended(b) = &mut s.main {
                b.set_fast_int8(enabled)?;
            }
            if let Some(StreamingBackend::Extended(b)) = &mut s.idle {
                b.set_fast_int8(enabled)?;
            }
            s.config.fast_int8 = enabled;
            Ok(())
        })
    }

    // Creating live decoder state is independent of the evidence for a wake.
    fn ensure_live(&mut self) -> Result<EncoderChunkResult> {
        let mut result = EncoderChunkResult::default();
        if self.closed {
            let main = self.main.model_mut();
            main.reset(self.day)?;
            for packet in &self.pending {
                let replay = main.encode_chunk(&packet.spikes, packet.count, packet.flush)?;
                result.encode_ms += replay.encode_ms;
                result.gpu_ms += replay.gpu_ms;
            }
            self.pending.clear();
            self.closed = false;
        } else if self.gate_encoder {
            if self.main.model().can_defer_gate_encode() {
                let start = std::time::Instant::now();
                result.gpu_ms = self.main.model_mut().finish_gate_encode()?;
                result.encode_ms = start.elapsed().as_secs_f64() * 1000.;
            } else if let StreamingBackend::Extended(b) = &mut self.main {
                // Backward compatibility for older, extended backends.
                result.encode_ms = b.finish_gate()?;
            }
        }
        self.gate_encoder = false;
        Ok(result)
    }
    pub fn activate(&mut self) -> Result<EncoderChunkResult> {
        self.check_ready()?;
        self.step(|s| {
            let replay = s.ensure_live()?;
            s.gate_open = true;
            Ok(replay)
        })
    }
    pub fn append(
        &mut self,
        spikes: &[f32],
        count: u32,
        flush: bool,
    ) -> Result<EncoderChunkResult> {
        if count > 16 {
            return Err(invalid("expected one live quantum"));
        }
        self.append_impl(spikes, count, flush)
    }
    pub fn can_batch_preroll(&self) -> bool {
        self.studio
            && self.gate_encoder
            && self
                .current()
                .extras()
                .is_some_and(|b| b.can_batch_preroll())
    }
    pub fn append_preroll(&mut self, spikes: &[f32], count: u32) -> Result<EncoderChunkResult> {
        if !self.can_batch_preroll() || self.arrived != 0 || count > 144 {
            return Err(invalid("expected an idle Studio preroll"));
        }
        self.append_impl(spikes, count, false)
    }
    fn check_arrival(&self, spikes: &[f32], count: u32) -> Result<()> {
        self.check_ready()?;
        let c = self.manifest().in_channels as usize;
        let reserved = count.div_ceil(16) * 16;
        if count == 0
            || self.partial
            || spikes.len() != count as usize * c
            || self
                .arrived
                .checked_add(self.manifest().prefix_sink_bins)
                .and_then(|n| n.checked_add(reserved))
                .is_none()
        {
            return Err(invalid("invalid streaming arrival or partial continuation"));
        }
        validate_spikes(spikes)
    }

    fn record_arrival(
        &mut self,
        spikes: &[f32],
        count: u32,
        flush: bool,
        mut result: EncoderChunkResult,
    ) -> Result<EncoderChunkResult> {
        let c = self.manifest().in_channels as usize;
        let blank = &result.ctc_blank_prob_fp16;
        let nonblank = &result.ctc_nonblank_prob_fp32;
        if blank.len() != count as usize
            || nonblank.len() != count as usize
            || blank
                .iter()
                .chain(nonblank)
                .any(|p| !(0.0..=1.0).contains(p))
        {
            return Err(BciError::Backend("incomplete or invalid CTC output".into()));
        }
        if self.closed {
            for packet in spikes.chunks(16 * c) {
                self.pending.push(Arrival {
                    spikes: packet.to_vec(),
                    count: (packet.len() / c) as u32,
                    flush,
                });
            }
        }
        self.arrived += count;
        // A short arrival consumed all 16 FIFO slots. Its missing tail
        // must never be filled by a later append.
        self.partial = count % 16 != 0;
        if !self.studio && !self.gate_open {
            for &p in blank {
                self.mask = (self.mask << 1) | u32::from(1. - p >= self.config.ctc_threshold);
            }
            if self.mask.count_ones() >= self.config.ctc_min_frames {
                let replay = self.ensure_live()?;
                self.gate_open = true;
                result.encode_ms += replay.encode_ms;
                result.gpu_ms += replay.gpu_ms;
            }
        }
        Ok(result)
    }

    fn append_impl(
        &mut self,
        spikes: &[f32],
        count: u32,
        flush: bool,
    ) -> Result<EncoderChunkResult> {
        self.check_arrival(spikes, count)?;
        self.step(|s| {
            let result = if s.gate_encoder {
                let chunk = s
                    .current_mut()
                    .encode_chunk_gate_only(spikes, count, flush)?;
                if s.current().model().can_defer_gate_encode() {
                    s.gate_only_calls += 1;
                }
                chunk
            } else {
                s.current_mut().encode_chunk(spikes, count, flush)?
            };
            s.record_arrival(spikes, count, flush, result)
        })
    }

    /// Keep a separate encode and decode as a parity control for the same backend.
    pub fn set_live_chaining(&mut self, enabled: bool) {
        self.chain_live = enabled;
    }

    /// Successful gate-only submissions on deferring backends, including
    /// batched preroll submissions. An eager fallback does not count.
    pub fn gate_only_calls(&self) -> u64 {
        self.gate_only_calls
    }

    /// Number of successful combined calls across all turns in this session.
    pub fn chained_arrivals(&self) -> u64 {
        self.chained_arrivals
    }

    pub(crate) fn can_chain_live(&self) -> bool {
        self.chain_live
            && self.gate_open
            && !self.gate_encoder
            && !self.closed
            && self.idle.is_none()
            && self.config.backend == self.config.closed_gate_backend
    }

    /// Append and propose in one backend submission only when the active
    /// decoder has no deferred wake or idle-backend work. As with decode(),
    /// budget includes committed tokens and the session supplies the prompt.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_and_decode_live(
        &mut self,
        spikes: &[f32],
        count: u32,
        flush: bool,
        committed: &[i32],
        beam: u32,
        budget: u32,
        final_arrival: bool,
        draft: &[i32],
    ) -> Result<(EncoderChunkResult, DecodeOutput)> {
        if !self.can_chain_live() || count > 16 {
            return Err(invalid("expected one active live quantum"));
        }
        self.check_arrival(spikes, count)?;
        self.check_search(committed, beam, budget)?;
        self.step(|s| {
            let prompt = s.prompt(committed);
            let draft = s.live_draft(beam, draft);
            let (chunk, mut output) = s.main.model_mut().encode_and_decode_live(
                spikes,
                count,
                flush,
                &prompt,
                beam,
                budget - committed.len() as u32,
                final_arrival,
                draft,
            )?;
            let chunk = s.record_arrival(spikes, count, flush, chunk)?;
            s.chained_arrivals += 1;
            output.gate_open = s.gate_open;
            Ok((chunk, output))
        })
    }

    fn prompt(&self, committed: &[i32]) -> Vec<i32> {
        let mut prompt = self.tokenizer.prefix_tokens.clone();
        prompt.extend_from_slice(committed);
        prompt
    }
    fn search_budget(&self, beam: u32, budget: u32) -> bool {
        (1..=16).contains(&beam)
            && budget > 0
            && budget <= self.manifest().cache_size - self.tokenizer.prefix_tokens.len() as u32
    }
    fn check_search(&self, committed: &[i32], beam: u32, budget: u32) -> Result<()> {
        if !self.search_budget(beam, budget) || committed.len() > budget as usize {
            return Err(invalid("invalid streaming search budget"));
        }
        Ok(())
    }

    fn live_draft<'a>(&self, beam: u32, draft: &'a [i32]) -> &'a [i32] {
        if self.config.beam_draft && beam == 1 {
            draft
        } else {
            &[]
        }
    }

    pub fn decode(
        &mut self,
        committed: &[i32],
        beam: u32,
        budget: u32,
        final_arrival: bool,
    ) -> Result<DecodeOutput> {
        self.decode_with_draft(committed, beam, budget, final_arrival, &[])
    }
    pub fn decode_with_draft(
        &mut self,
        committed: &[i32],
        beam: u32,
        budget: u32,
        final_arrival: bool,
        draft: &[i32],
    ) -> Result<DecodeOutput> {
        self.check_ready()?;
        self.check_search(committed, beam, budget)?;
        if self.arrived == 0 {
            return Err(invalid("invalid streaming search budget"));
        }
        if !self.studio
            && self.config.wake_mode == WakeMode::Gated
            && !self.gate_open
            && !final_arrival
            && committed.is_empty()
        {
            return Ok(DecodeOutput {
                mean_logprob: -1e30,
                gate_open: false,
                ..Default::default()
            });
        }
        self.step(|s| {
            let replay = s.ensure_live()?;
            let prompt = s.prompt(committed);
            let draft = s.live_draft(beam, draft);
            let mut result = s.main.model_mut().decode_live_with_draft(
                &prompt,
                beam,
                budget - committed.len() as u32,
                final_arrival,
                draft,
            )?;
            result.gate_open = s.gate_open;
            result.encode_ms += replay.encode_ms;
            result.gpu_ms += replay.gpu_ms;
            Ok(result)
        })
    }
    pub fn score_tail(&mut self, committed: &[i32], tail: &[i32]) -> Result<f64> {
        self.check_ready()?;
        if self.arrived == 0 || self.closed {
            return Err(invalid("no live context for forced continuation"));
        }
        self.step(|s| {
            s.ensure_live()?;
            let prompt = s.prompt(committed);
            let score = s.main.model_mut().score_forced_tail(&prompt, tail)?;
            if !score.is_finite() {
                return Err(BciError::Backend("invalid forced score".into()));
            }
            Ok(f64::from(score))
        })
    }
    pub fn revise(
        &mut self,
        recording: &[f32],
        count: u32,
        day: i32,
        beam: u32,
        budget: u32,
        draft: &[i32],
    ) -> Result<DecodeOutput> {
        self.check_ready()?;
        if day < -1
            || count == 0
            || count > self.arrived
            || count > self.manifest().pass2_max_bins
            || !self.search_budget(beam, budget)
            || (if recording.is_empty() {
                !self.config.reuse_frontend
            } else {
                recording.len() != count as usize * self.manifest().in_channels as usize
            })
        {
            return Err(invalid("invalid Pass-2 prefix"));
        }
        validate_spikes(recording)?;
        self.step(|s| {
            let replay = s.ensure_live()?;
            let draft = if s.config.revision_draft { draft } else { &[] };
            let mut result = s
                .main
                .model_mut()
                .revise_turn(recording, count, day, beam, budget, draft)?;
            result.gate_open = s.gate_open;
            result.encode_ms += replay.encode_ms;
            result.gpu_ms += replay.gpu_ms;
            Ok(result)
        })
    }
    /// The CTC tap belongs to the original encoder even when this packet
    /// woke a different decoder. Snapshot the two sides independently.
    pub(crate) fn probe_arrival(
        &mut self,
        was_closed: bool,
        prompt: &[i32],
        score: bool,
    ) -> Result<(Vec<u8>, ForcedLogitsResult)> {
        self.check_ready()?;
        self.step(|s| {
            let shared = was_closed == s.closed;
            let model = if was_closed {
                s.idle
                    .as_mut()
                    .ok_or_else(|| invalid("missing idle encoder"))?
            } else {
                &mut s.main
            };
            let winners = model
                .blank_winners()
                .ok_or_else(|| BciError::Backend("missing exact CTC blank-winner probe".into()))?
                .to_vec();
            let hidden = if !score || !shared {
                model
                    .extras()
                    .and_then(|b| b.last_encoder_hidden())
                    .filter(|v| !v.is_empty())
            } else {
                None
            };
            let mut result = if let Some(hidden) = hidden {
                ForcedLogitsResult {
                    encoder_hidden: hidden.to_vec(),
                    logits: Vec::new(),
                }
            } else {
                model.model_mut().probe_forced(prompt, false)?
            };
            if score && !shared {
                result.logits = s.current_mut().probe_forced(prompt, false)?.logits;
            }
            Ok((winners, result))
        })
    }
    pub fn probe_forced(&mut self, prompt: &[i32], revision: bool) -> Result<ForcedLogitsResult> {
        self.check_ready()?;
        self.step(|s| s.current_mut().probe_forced(prompt, revision))
    }
    pub fn discard_turn(&mut self) -> Result<()> {
        self.ready = false;
        self.gate_open = false;
        self.closed = false;
        self.gate_encoder = false;
        self.pending.clear();
        self.arrived = 0;
        let main = self.main.model_mut().discard_turn();
        let idle = self
            .idle
            .as_mut()
            .map(|m| m.model_mut().discard_turn())
            .transpose();
        main?;
        idle?;
        Ok(())
    }
}
