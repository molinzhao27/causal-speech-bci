//! Adapt the frozen device traits to the Studio runtime without giving up
//! exact CTC winners, batched gate preroll or in-turn day changes.
#![forbid(unsafe_code)]

use bci_core::*;
use bci_cpu::CpuSirloinBackend;
use bci_vulkan::VulkanSirloinBackend;
use std::sync::Arc;

trait Device: SirloinBackend {
    const BATCH_PREROLL: bool;
    fn winners(&self) -> &[u8];
    fn fast_int8(&mut self, enabled: bool);
}
impl Device for CpuSirloinBackend {
    const BATCH_PREROLL: bool = true;
    fn winners(&self) -> &[u8] {
        self.ctc_blank_winners()
    }
    fn fast_int8(&mut self, enabled: bool) {
        self.set_fast_int8(enabled);
    }
}
impl Device for VulkanSirloinBackend {
    const BATCH_PREROLL: bool = true;
    fn winners(&self) -> &[u8] {
        self.ctc_blank_winners()
    }
    fn fast_int8(&mut self, _enabled: bool) {}
}

struct Live<D> {
    model: D,
    affines: Arc<[f32]>,
    reset_day: i32,
    idle_only: bool,
}

impl<D: Device> SirloinExtras for Live<D> {
    fn ctc_blank_winners(&self) -> Option<&[u8]> {
        Some(self.model.winners())
    }
    fn can_batch_preroll(&self) -> bool {
        D::BATCH_PREROLL
    }
    fn set_fast_int8(&mut self, enabled: bool) -> Result<()> {
        self.model.fast_int8(enabled);
        Ok(())
    }
    fn bind_recording_day(&mut self, day: i32) -> Result<()> {
        // Switch only the frontend calibration. Resetting here would lose
        // the open turn's decoder and convolution state.
        if day == self.reset_day {
            return self.model.set_day_affine_override(&[], &[]);
        }
        let m = self.model.manifest();
        let c = m.in_channels as usize;
        if let Some(index) = m.day_affines.day_ids.iter().position(|&id| id == day) {
            let n = c * 129;
            let (w, b) = self.affines[index * n..(index + 1) * n].split_at(c * 128);
            self.model.set_day_affine_override(w, b)
        } else {
            // The controller already checked the unseen-day policy. Replay
            // can explicitly opt in to identity calibration on a new day.
            let mut identity = vec![0.; c * 128];
            for row in 0..c {
                identity[128 * row + row % 128] = 1.;
            }
            self.model.set_day_affine_override(&identity, &vec![0.; c])
        }
    }
}

impl<D: Device> SirloinBackend for Live<D> {
    fn manifest(&self) -> &SirloinManifest {
        self.model.manifest()
    }
    fn capabilities(&self) -> BackendCapabilities {
        self.model.capabilities()
    }
    fn reset(&mut self, day: i32) -> Result<()> {
        self.model.reset(day)?;
        self.reset_day = day;
        Ok(())
    }
    fn set_day_affine_override(&mut self, w: &[f32], b: &[f32]) -> Result<()> {
        self.model.set_day_affine_override(w, b)
    }
    fn encode_chunk(&mut self, x: &[f32], n: u32, flush: bool) -> Result<EncoderChunkResult> {
        self.model.encode_chunk(x, n, flush)
    }
    fn encode_chunk_gate_only(
        &mut self,
        x: &[f32],
        n: u32,
        flush: bool,
    ) -> Result<EncoderChunkResult> {
        // An idle-only model is replayed on the main device. A shared
        // stream must either retain its taps or build cross-KV immediately.
        if self.idle_only || self.can_defer_gate_encode() {
            self.model.encode_chunk_gate_only(x, n, flush)
        } else {
            self.model.encode_chunk(x, n, flush)
        }
    }
    fn can_defer_gate_encode(&self) -> bool {
        self.model.can_defer_gate_encode()
    }
    fn finish_gate_encode(&mut self) -> Result<f64> {
        self.model.finish_gate_encode()
    }
    fn decode_live(
        &mut self,
        prefix: &[i32],
        beam: u32,
        n: u32,
        last: bool,
    ) -> Result<DecodeOutput> {
        self.model.decode_live(prefix, beam, n, last)
    }
    fn decode_live_with_draft(
        &mut self,
        prefix: &[i32],
        beam: u32,
        n: u32,
        last: bool,
        draft: &[i32],
    ) -> Result<DecodeOutput> {
        self.model
            .decode_live_with_draft(prefix, beam, n, last, draft)
    }
    fn encode_and_decode_live(
        &mut self,
        x: &[f32],
        count: u32,
        flush: bool,
        prefix: &[i32],
        beam: u32,
        n: u32,
        last: bool,
        draft: &[i32],
    ) -> Result<(EncoderChunkResult, DecodeOutput)> {
        self.model
            .encode_and_decode_live(x, count, flush, prefix, beam, n, last, draft)
    }
    fn set_capture_live_nbest(&mut self, enabled: bool) {
        self.model.set_capture_live_nbest(enabled);
    }
    fn last_live_candidates(&self) -> Vec<LiveBeamCandidate> {
        self.model.last_live_candidates()
    }
    fn score_forced_tail(&mut self, prefix: &[i32], tail: &[i32]) -> Result<f32> {
        self.model.score_forced_tail(prefix, tail)
    }
    fn revise_turn(
        &mut self,
        x: &[f32],
        bins: u32,
        day: i32,
        beam: u32,
        n: u32,
        draft: &[i32],
    ) -> Result<DecodeOutput> {
        self.model.revise_turn(x, bins, day, beam, n, draft)
    }
    fn discard_turn(&mut self) -> Result<()> {
        self.model.discard_turn()
    }
    fn prepare_ilme_background(&mut self) -> Result<()> {
        self.model.prepare_ilme_background()
    }
    fn turn_nbest(&mut self, beam: u32, n: u32) -> Result<Vec<TurnCandidate>> {
        self.model.turn_nbest(beam, n)
    }
    fn turn_nbest_revision(
        &mut self,
        x: &[f32],
        bins: u32,
        day: i32,
        beam: u32,
        n: u32,
    ) -> Result<Vec<TurnCandidate>> {
        self.model.turn_nbest_revision(x, bins, day, beam, n)
    }
    fn score_live_paths(&mut self, paths: &[Vec<i32>]) -> Result<Vec<f64>> {
        self.model.score_live_paths(paths)
    }
    fn score_revision_paths(&mut self, paths: &[Vec<i32>]) -> Result<Vec<f64>> {
        self.model.score_revision_paths(paths)
    }
    fn ilme_background_logprobs(&mut self, paths: &[Vec<i32>]) -> Result<Vec<f64>> {
        self.model.ilme_background_logprobs(paths)
    }
    fn probe_forced(&mut self, prefix: &[i32], revision: bool) -> Result<ForcedLogitsResult> {
        self.model.probe_forced(prefix, revision)
    }
}

fn live<D: Device + 'static>(
    model: D,
    manifest: &SirloinManifest,
    affines: &Arc<[f32]>,
    idle_only: bool,
) -> Result<StreamingBackend> {
    let m = model.manifest();
    if m.weight_sha256 != manifest.weight_sha256
        || m.val_index_sha256 != manifest.val_index_sha256
        || m.in_channels != manifest.in_channels
        || m.day_affines.day_ids != manifest.day_affines.day_ids
        || m.sidecar_sha256 != manifest.sidecar_sha256
    {
        return Err(BciError::PackValidation(
            "Streaming model and pack mismatch".into(),
        ));
    }
    Ok(StreamingBackend::Extended(Box::new(Live {
        model,
        affines: Arc::clone(affines),
        reset_day: -1,
        idle_only,
    })))
}

/// Open a serial live decoder and its optional idle backend from a directory
/// or borrowed descriptors. The caller owns the descriptors throughout open.
pub fn open(source: &PackSource, cfg: RuntimeConfig) -> Result<StreamingSession> {
    // The verifier also reads every weight. Avoid even a temporary mapping
    // while hashing files from a removable volume or a document provider.
    // Drop the verified weights before allocating the device backend.
    let SirloinPackData {
        manifest,
        tokenizer,
        day_affines,
        ..
    } = if source.directory_path.is_some() {
        load_sirloin_pack(source)?
    } else {
        load_sirloin_pack(&PackReader::new(source)?.pread_only())?
    };
    let affines = Arc::from(day_affines);
    let factory = |config: &RuntimeConfig, idle| match config.backend {
        BackendKind::Cpu => live(
            CpuSirloinBackend::new(source, config)?,
            &manifest,
            &affines,
            idle,
        ),
        BackendKind::Vulkan => live(
            VulkanSirloinBackend::open(source, config)?,
            &manifest,
            &affines,
            idle,
        ),
    };
    let main = factory(&cfg, false)?;
    let idle = if cfg.closed_gate_backend != cfg.backend {
        let config = RuntimeConfig {
            backend: cfg.closed_gate_backend,
            ..cfg.clone()
        };
        Some(factory(&config, true)?)
    } else {
        None
    };
    StreamingSession::with_backends(main, idle, tokenizer, cfg)
}
