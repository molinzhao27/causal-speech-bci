#![forbid(unsafe_code)]
use crate::speech::speech_manifest;
use bci_core::pack_io::{parse_fettuccine_manifest, parse_sirloin_manifest};
use bci_core::*;
use std::sync::{Arc, Mutex};

#[derive(Default)]
pub struct State {
    pub resets: usize,
    pub binds: usize,
    pub verified: usize,
    pub calls: usize,
    pub drafts: Vec<(u32, Vec<i32>)>,
    pub chains: usize,
    pub gates: usize,
    pub generic_deferral: bool,
    pub finishes: usize,
    pub day: i32,
    pub proposal: i32,
    pub capped: bool,
    pub eos: bool,
    pub block_stop: bool,
    pub fail_next: bool,
    pub leak_future: bool,
    pub change_logit: bool,
    pub packets: Vec<Vec<f32>>,
    pub flush: Vec<bool>,
    pub day_override: Vec<f32>,
    pub revision: Option<(usize, u32, Vec<i32>)>,
    pub backgrounds: usize,
    pub paths: Vec<Vec<i32>>,
    pub candidates: Vec<TurnCandidate>,
    pub live_paths: Vec<LiveBeamCandidate>,
    pub capture_log: Vec<(u32, bool)>,
    pub pass2_search: Vec<(Vec<f32>, u32, i32, u32)>,
    pub revision_candidates: Vec<TurnCandidate>,
    pub forced_live: Vec<Vec<i32>>,
    pub forced_revision: Vec<Vec<i32>>,
    pub live_scores: Vec<f64>,
    pub revision_scores: Vec<f64>,
    pub committed: Vec<i32>,
    pub capture: bool,
    pub forced: usize,
    pub fail_forced: bool,
    pub batch: bool,
}
pub type Shared = Arc<Mutex<State>>;
pub struct Scripted {
    pub m: SirloinManifest,
    pub state: Shared,
    winners: Vec<u8>,
}
pub fn tokenizer() -> WhisperTokenizer {
    WhisperTokenizer {
        prefix_tokens: vec![3],
        suppress_tokens: vec![],
        begin_suppress_tokens: vec![],
        eos_id: 4,
        wait_id: 6,
        bytes: [" yes", " no", " later", "", "", "", ""]
            .map(|s| s.as_bytes().to_vec())
            .to_vec(),
        cleanup: true,
    }
}
impl Scripted {
    pub fn blank_rows(&self) -> &[u8] {
        &self.winners
    }
    pub fn new(capacity: u32) -> (Self, Shared) {
        let mut m =
            parse_sirloin_manifest(speech_manifest(true, false, false).to_string().as_bytes())
                .unwrap();
        m.in_channels = 1;
        m.neural_capacity = capacity;
        m.pass2_max_bins = capacity;
        m.d_model = 1;
        m.vocab_size = 7;
        let state = Shared::default();
        (
            Self {
                m,
                state: state.clone(),
                winners: vec![],
            },
            state,
        )
    }
}
pub fn session(capacity: u32, config: RuntimeConfig) -> (StreamingSession, Shared) {
    let (model, state) = Scripted::new(capacity);
    let model = StreamingBackend::Extended(Box::new(model));
    (
        StreamingSession::with_backends(model, None, tokenizer(), config).unwrap(),
        state,
    )
}
pub fn studio(capacity: u32) -> (StudioController, Shared) {
    let (engine, state) = session(capacity, RuntimeConfig::default());
    (
        StudioController::new(engine, StudioOptions::default()).unwrap(),
        state,
    )
}

impl SirloinExtras for Scripted {
    fn bind_recording_day(&mut self, day: i32) -> Result<()> {
        let mut s = self.state.lock().unwrap();
        s.day = day;
        s.binds += 1;
        s.day_override.clear();
        Ok(())
    }
    fn finish_gate(&mut self) -> Result<f64> {
        self.state.lock().unwrap().finishes += 1;
        Ok(0.5)
    }
    fn can_batch_preroll(&self) -> bool {
        self.state.lock().unwrap().batch
    }
    fn ctc_blank_winners(&self) -> Option<&[u8]> {
        Some(&self.winners)
    }
}
impl SirloinBackend for Scripted {
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            kind: Some(BackendKind::Cpu),
            ..Default::default()
        }
    }
    fn manifest(&self) -> &SirloinManifest {
        &self.m
    }
    fn reset(&mut self, day: i32) -> Result<()> {
        let mut s = self.state.lock().unwrap();
        s.resets += 1;
        s.day = day;
        s.packets.clear();
        s.flush.clear();
        Ok(())
    }
    fn set_day_affine_override(&mut self, w: &[f32], b: &[f32]) -> Result<()> {
        self.state.lock().unwrap().day_override = [w, b].concat();
        Ok(())
    }
    fn can_defer_gate_encode(&self) -> bool {
        self.state.lock().unwrap().generic_deferral
    }
    fn finish_gate_encode(&mut self) -> Result<f64> {
        let mut s = self.state.lock().unwrap();
        assert!(s.generic_deferral);
        s.finishes += 1;
        Ok(0.125)
    }
    fn encode_chunk_gate_only(
        &mut self,
        x: &[f32],
        n: u32,
        flush: bool,
    ) -> Result<EncoderChunkResult> {
        self.state.lock().unwrap().gates += 1;
        self.encode_chunk(x, n, flush)
    }
    fn encode_chunk(&mut self, x: &[f32], n: u32, flush: bool) -> Result<EncoderChunkResult> {
        let mut s = self.state.lock().unwrap();
        s.packets.push(x.to_vec());
        s.flush.push(flush);
        if std::mem::take(&mut s.fail_next) {
            return Err(BciError::Backend("fault 😀".into()));
        }
        let mut out = EncoderChunkResult {
            encode_ms: 1.,
            gpu_ms: 0.2,
            ..Default::default()
        };
        self.winners.clear();
        assert_eq!(x.len(), n as usize * self.m.in_channels as usize);
        for sample in x.chunks_exact(self.m.in_channels as usize) {
            let v = sample[0];
            let p = if v == -100. { 1. } else { v.clamp(0., 1.) };
            out.ctc_blank_prob_fp16
                .push(half::f16::from_f32(1. - p).to_f32());
            out.ctc_nonblank_prob_fp32.push(p);
            self.winners.push(u8::from(p <= 0.5));
        }
        Ok(out)
    }
    fn encode_and_decode_live(
        &mut self,
        x: &[f32],
        count: u32,
        flush: bool,
        prefix: &[i32],
        beam: u32,
        budget: u32,
        last: bool,
        draft: &[i32],
    ) -> Result<(EncoderChunkResult, DecodeOutput)> {
        self.state.lock().unwrap().chains += 1;
        let chunk = self.encode_chunk(x, count, flush)?;
        let prediction = self.decode_live_with_draft(prefix, beam, budget, last, draft)?;
        Ok((chunk, prediction))
    }
    fn decode_live_with_draft(
        &mut self,
        prefix: &[i32],
        beam: u32,
        budget: u32,
        last: bool,
        draft: &[i32],
    ) -> Result<DecodeOutput> {
        self.state
            .lock()
            .unwrap()
            .drafts
            .push((beam, draft.to_vec()));
        self.decode_live(prefix, beam, budget, last)
    }
    fn decode_live(&mut self, prefix: &[i32], beam: u32, _: u32, _: bool) -> Result<DecodeOutput> {
        let mut s = self.state.lock().unwrap();
        s.calls += 1;
        if !s.live_paths.is_empty() {
            assert!(!s.capture || matches!(beam, 3 | 5 | 8));
            let capture = s.capture;
            s.capture_log.push((beam, capture));
            s.committed = prefix[1..].to_vec();
            return Ok(s.live_paths[0].hypothesis.clone());
        }
        let mut ids = vec![s.proposal];
        let mut stop = if s.capped {
            StopReason::Budget
        } else if s.eos {
            StopReason::Eos
        } else {
            StopReason::Wait
        };
        if prefix.len() > 1 {
            s.verified += 1;
            if !s.block_stop {
                ids = prefix[1..].to_vec();
                stop = StopReason::Wait;
            }
        }
        Ok(DecodeOutput {
            token_logprobs: vec![-0.1; ids.len()],
            text: tokenizer().text(&ids)?,
            token_ids: ids,
            stop: Some(stop),
            mean_logprob: -0.1,
            decode_ms: 0.25,
            ..Default::default()
        })
    }
    fn score_forced_tail(&mut self, _: &[i32], tail: &[i32]) -> Result<f32> {
        let mut s = self.state.lock().unwrap();
        s.forced += 1;
        if s.fail_forced {
            return Err(BciError::Backend("Whisper continuation failed".into()));
        }
        if !s.live_paths.is_empty() {
            return Ok(-0.5);
        }
        Ok(if tail.first() == Some(&1) { -0.2 } else { 0. })
    }
    fn set_capture_live_nbest(&mut self, enabled: bool) {
        self.state.lock().unwrap().capture = enabled;
    }
    fn last_live_candidates(&self) -> Vec<LiveBeamCandidate> {
        let s = self.state.lock().unwrap();
        assert!(s.capture, "unexpected live candidate request");
        let mut rows = s.live_paths.clone();
        for row in &mut rows {
            let ids = &mut row.hypothesis.token_ids;
            // As in the decoder, only the tail can vary after commitment.
            if ids.len() > s.committed.len() && !ids.starts_with(&s.committed) {
                ids[..s.committed.len()].copy_from_slice(&s.committed);
                *ids.last_mut().unwrap() = 4;
            }
        }
        rows
    }
    fn revise_turn(
        &mut self,
        x: &[f32],
        count: u32,
        _: i32,
        _: u32,
        _: u32,
        draft: &[i32],
    ) -> Result<DecodeOutput> {
        self.state.lock().unwrap().revision = Some((x.len(), count, draft.to_vec()));
        self.decode_live(&[3], 1, 4, true)
    }
    fn discard_turn(&mut self) -> Result<()> {
        Ok(())
    }
    fn prepare_ilme_background(&mut self) -> Result<()> {
        self.state.lock().unwrap().backgrounds += 1;
        Ok(())
    }
    fn turn_nbest(&mut self, beam: u32, n: u32) -> Result<Vec<TurnCandidate>> {
        assert!(matches!(beam, 8 | 16));
        assert_eq!(n, 48);
        let s = self.state.lock().unwrap();
        if !s.candidates.is_empty() {
            return Ok(s.candidates.clone());
        }
        Ok(vec![path(0, -1., "yes"), path(1, -2., "no")])
    }
    fn turn_nbest_revision(
        &mut self,
        x: &[f32],
        bins: u32,
        day: i32,
        beam: u32,
        n: u32,
    ) -> Result<Vec<TurnCandidate>> {
        assert!(matches!(beam, 8 | 16));
        assert_eq!(n, 48);
        let mut s = self.state.lock().unwrap();
        s.pass2_search.push((x.to_vec(), bins, day, beam));
        Ok(s.revision_candidates.clone())
    }
    fn score_live_paths(&mut self, paths: &[Vec<i32>]) -> Result<Vec<f64>> {
        assert!(!paths.is_empty());
        let mut s = self.state.lock().unwrap();
        s.forced_live = paths.to_vec();
        Ok(s.live_scores.clone())
    }
    fn score_revision_paths(&mut self, paths: &[Vec<i32>]) -> Result<Vec<f64>> {
        assert!(!paths.is_empty());
        let mut s = self.state.lock().unwrap();
        s.forced_revision = paths.to_vec();
        Ok(s.revision_scores.clone())
    }
    fn ilme_background_logprobs(&mut self, paths: &[Vec<i32>]) -> Result<Vec<f64>> {
        self.state.lock().unwrap().paths = paths.to_vec();
        Ok(vec![0.; paths.len()])
    }
    fn probe_forced(&mut self, ids: &[i32], revision: bool) -> Result<ForcedLogitsResult> {
        let s = self.state.lock().unwrap();
        let mut hidden = if revision {
            s.packets.concat()
        } else {
            s.packets.last().unwrap().clone()
        };
        if self.m.in_channels > 1 {
            hidden = hidden
                .chunks_exact(self.m.in_channels as usize)
                .map(|x| x[0])
                .collect();
        }
        if s.leak_future {
            hidden[0] = *hidden.last().unwrap();
        }
        Ok(ForcedLogitsResult {
            logits: vec![
                if s.change_logit { s.resets as f32 } else { 0. };
                ids.len() * self.m.vocab_size as usize
            ],
            encoder_hidden: hidden,
        })
    }
}
pub fn path(id: i32, raw_logprob: f64, text: &str) -> TurnCandidate {
    TurnCandidate {
        tokens: vec![id],
        raw_logprob,
        text: text.into(),
    }
}

pub struct Offline {
    pub m: FettuccineManifest,
    pub state: Shared,
}
impl Offline {
    pub fn new(day: Option<i32>) -> (Self, Shared) {
        let mut m =
            parse_fettuccine_manifest(speech_manifest(false, false, false).to_string().as_bytes())
                .unwrap();
        m.in_channels = 1;
        m.adapter_day = day;
        let state = Shared::default();
        (
            Self {
                m,
                state: state.clone(),
            },
            state,
        )
    }
}
impl FettuccineBackend for Offline {
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            kind: Some(BackendKind::Cpu),
            ..Default::default()
        }
    }
    fn manifest(&self) -> &FettuccineManifest {
        &self.m
    }
    fn set_pre_adapter(
        &mut self,
        _: FettuccinePreAdapterKind,
        w: &[f32],
        b: &[f32],
        g: &[f32],
    ) -> Result<()> {
        self.state.lock().unwrap().day_override = [w, b, g].concat();
        Ok(())
    }
    fn clear_pre_adapter(&mut self) -> Result<()> {
        self.state.lock().unwrap().day_override.clear();
        Ok(())
    }
    fn decode_trial(
        &mut self,
        _: &[f32],
        _: u32,
        day: i32,
        max: u32,
        beam: u32,
    ) -> Result<DecodeOutput> {
        let mut s = self.state.lock().unwrap();
        s.calls += 1;
        s.day = day;
        s.proposal = max as i32;
        s.verified = beam as usize;
        Ok(DecodeOutput {
            text: "yes".into(),
            token_ids: vec![0],
            token_logprobs: vec![-0.1],
            stop: Some(StopReason::Eos),
            ..Default::default()
        })
    }
    fn probe_trial(
        &mut self,
        _: &[f32],
        _: u32,
        _: i32,
        ids: &[i32],
    ) -> Result<ForcedLogitsResult> {
        self.state.lock().unwrap().calls += 1;
        Ok(ForcedLogitsResult {
            logits: vec![0.; ids.len() * 8],
            encoder_hidden: vec![1.],
        })
    }
}
pub struct Lm {
    pub m: Qwen35Manifest,
    pub scores: Vec<f64>,
    pub calls: Vec<(Vec<String>, Qwen35Format, bool)>,
    pub fail: bool,
    pub token_scores: Vec<Vec<f64>>,
    pub cache: Option<Cache>,
}
impl Lm {
    pub fn new() -> Self {
        Self {
            m: Qwen35Manifest {
                schema: 2,
                model_name: "Qwen3.5-0.8B".into(),
                revision: "1".into(),
                hidden: 1024,
                intermediate: 32,
                vocabulary: 8,
                group_size: 32,
                num_layers: 1,
                layer_types: vec![],
                tensors: Default::default(),
                weight_bytes: 1,
                weight_sha256: sha256(b"lm"),
                tokenizer_sha256: sha256(b"tok"),
                val_index_sha256: Some(sha256(b"validation")),
                refine: 0,
            },
            scores: vec![0., 5.],
            calls: Vec::new(),
            fail: false,
            token_scores: Vec::new(),
            cache: None,
        }
    }
    pub fn enable_cache(&mut self) -> Cache {
        let cache = Cache::default();
        cache.lock().unwrap().scores.clone_from(&self.scores);
        self.cache = Some(cache.clone());
        cache
    }
}
impl Qwen35Backend for Lm {
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            kind: Some(BackendKind::Cpu),
            ..Default::default()
        }
    }
    fn manifest(&self) -> &Qwen35Manifest {
        &self.m
    }
    fn weight_bytes(&self) -> u64 {
        1
    }
    fn create_incremental_session(&mut self) -> Result<Option<Box<dyn Qwen35IncrementalSession>>> {
        let Some(cache) = &self.cache else {
            return Ok(None);
        };
        cache.lock().unwrap().sessions += 1;
        Ok(Some(Box::new(Session(cache.clone()))))
    }
    fn score_candidates(
        &mut self,
        candidates: &[String],
        format: Qwen35Format,
        flat: bool,
    ) -> Result<Vec<f64>> {
        self.calls.push((candidates.to_vec(), format, flat));
        self.token_scores = vec![vec![-1., -0.5]; candidates.len()];
        if self.fail {
            return Err(BciError::LanguageModel("unavailable".into()));
        }
        Ok(self
            .scores
            .iter()
            .copied()
            .cycle()
            .take(candidates.len())
            .collect())
    }
}
impl Qwen35Extras for Lm {
    fn token_scores(&self) -> &[Vec<f64>] {
        &self.token_scores
    }
}

pub type Cache = Arc<Mutex<Trace>>;

#[derive(Default)]
pub struct Trace {
    pub sessions: usize,
    pub resets: usize,
    pub prefills: Vec<(Vec<String>, Qwen35Format)>,
    pub prior: Vec<(Vec<String>, Qwen35Format)>,
    pub punct: Vec<(bool, bool)>,
    pub live: usize,
    pub releases: usize,
    pub cached: u32,
    pub prefix: Vec<String>,
    pub texts: Vec<String>,
    pub scores: Vec<f64>,
    pub tokens: Option<Vec<f32>>,
    pub prefill_error: Option<BciError>,
    pub score_error: Option<BciError>,
    pub rollback: bool,
    pub memo: bool,
}

struct Session(Cache);

impl Qwen35IncrementalSession for Session {
    fn reset_turn(&mut self) {
        let mut trace = self.0.lock().unwrap();
        trace.resets += 1;
        trace.cached = 0;
    }
    fn cached_token_count(&self) -> u32 {
        self.0.lock().unwrap().cached
    }
    fn prefill_prefix(&mut self, words: &[String], format: Qwen35Format) -> Result<()> {
        let mut trace = self.0.lock().unwrap();
        trace.prefills.push((words.to_vec(), format));
        trace.cached = 7;
        trace.prefill_error.take().map_or(Ok(()), Err)
    }
    fn set_conversation_context(&mut self, turns: &[String], format: Qwen35Format) -> Result<()> {
        self.0.lock().unwrap().prior.push((turns.to_vec(), format));
        Ok(())
    }
    fn score_incremental_with_punct(
        &mut self,
        texts: &[String],
        format: Qwen35Format,
        suffix: bool,
        question: bool,
        words: Option<&[String]>,
    ) -> Result<Qwen35IncrementalRun> {
        self.0.lock().unwrap().punct.push((suffix, question));
        self.score_incremental(texts, format, suffix, words)
    }
    fn score_incremental(
        &mut self,
        texts: &[String],
        _: Qwen35Format,
        suffix: bool,
        words: Option<&[String]>,
    ) -> Result<Qwen35IncrementalRun> {
        let mut trace = self.0.lock().unwrap();
        assert_eq!(
            suffix,
            words.is_none(),
            "live vs. endpoint prefix and suffix"
        );
        trace.texts = texts.to_vec();
        if let Some(words) = words {
            trace.live += 1;
            trace.prefix = words.to_vec();
        } else {
            trace.releases += 1;
        }
        if let Some(error) = trace.score_error.take() {
            return Err(error);
        }
        let mut run = Qwen35IncrementalRun {
            cache_hit_tokens: trace.cached,
            scores: trace
                .scores
                .iter()
                .copied()
                .cycle()
                .take(texts.len())
                .collect(),
            tokens: vec![trace.tokens.clone().unwrap_or_else(|| vec![-1., -0.5]); texts.len()],
            memo_hit: trace.memo,
            rolled_back: trace.rollback,
            ..Default::default()
        };
        if words.is_some() && trace.cached == 0 {
            run.advanced_tokens = 5;
            trace.cached += 5;
        }
        Ok(run)
    }
}
