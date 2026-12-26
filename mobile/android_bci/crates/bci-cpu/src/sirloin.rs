//! Causal SIRLOIN streaming, deferred gate work and same-weights revision.
use crate::kernels::{
    apply_affine, axpy, concatenate, gelu, half, select_day, sum32, Day, Tensor, Weights,
};
use crate::kv::{storage, Bank, Cross, KvBank, Storage};
use crate::pack::{self, LiveTables};
use crate::whisper::{NBest, Streaming, Whisper};
use crate::{
    invalid, probe_cpu_capabilities, BackendCapabilities, BciError, CtcTapMode, DecodeOutput,
    EncoderChunkResult, ForcedLogitsResult, KvCacheMode, LiveBeamCandidate, NeuralEntryMode,
    PackSource, Result, RuntimeConfig, SirloinBackend, SirloinManifest, TurnCandidate,
    UnetCausalMode,
};
use std::collections::HashMap;
use std::time::Instant;

const CHUNK: usize = 16;
const PREROLL: usize = 144;

struct Network {
    m: SirloinManifest,
    model: Whisper,
    mode: KvCacheMode,
    positions: Vec<f32>,
    inverse: Vec<f32>,
    tables: LiveTables,
    days: Vec<f32>,
}

impl Network {
    fn new(source: &PackSource, config: &RuntimeConfig) -> Result<Self> {
        let pack = pack::sirloin(source)?;
        let m = pack.manifest;
        let mode = config.kv_cache_override.unwrap_or(m.kv_cache);
        let w = Weights::new(&m.tensors, pack.weights, false, config.fast_int8)?;
        let model = Whisper::new(
            w,
            pack.tables.tokens,
            pack.tables.dec_pos,
            m.n_heads,
            (m.n_enc_layers, m.n_dec_layers),
            m.cache_size,
            false,
        );
        let scale = (-10000.0f64.ln() / (model.d / 2 - 1).max(1) as f64) as f32;
        let inverse = (0..model.d / 2).map(|j| (j as f32 * scale).exp()).collect();
        Ok(Self {
            m,
            model,
            mode,
            positions: pack.tables.enc_pos,
            inverse,
            tables: pack.tables.live.expect("validated live tables"),
            days: pack.tables.days,
        })
    }

    fn position(&self, x: &mut Tensor, offset: usize) {
        let d = self.model.d;
        for t in 0..x.rows {
            let pos = t + offset;
            for (j, v) in x.row_mut(t).iter_mut().enumerate() {
                let value = if pos < self.positions.len() / d {
                    self.positions[pos * d + j]
                } else {
                    let angle = pos as f32 * self.inverse[j % (d / 2)];
                    if j < d / 2 {
                        angle.sin()
                    } else {
                        angle.cos()
                    }
                };
                *v += half(value + self.tables.modes[j]);
            }
        }
    }

    fn entry(&self, mut x: Tensor) -> Tensor {
        for v in &mut x.data {
            *v = gelu(*v);
            if self.m.neural_entry_mode == NeuralEntryMode::DoubleGelu {
                *v = gelu(*v);
            }
        }
        x
    }

    fn ctc(
        &self,
        tap: &Tensor,
        result: &mut EncoderChunkResult,
        winners: &mut Vec<u8>,
    ) -> Result<()> {
        let w = &self.model.w;
        let mut scores = w.linear("ctc", &w.norm("ctc.ln", tap, false));
        let blank = self.m.blank_id as usize;
        for row in scores.data.chunks_exact_mut(scores.cols) {
            let high = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            // Match the first maximum even when a lower-index class ties blank.
            winners.push(u8::from(
                row[blank] == high && !row[..blank].contains(&high),
            ));
            for v in row.iter_mut() {
                *v = (*v - high).exp();
            }
            let p = row[blank] / sum32(row);
            if !p.is_finite() {
                return Err(BciError::Backend("Nonfinite CTC probability".into()));
            }
            result.ctc_blank_prob_fp16.push(half(p));
            result.ctc_nonblank_prob_fp32.push(1.0 - p);
        }
        Ok(())
    }
}

struct Frontend {
    alpha: f32,
    previous: Vec<f32>,
    raw: Tensor,
    halos: HashMap<String, Tensor>,
    stationary: bool,
}

impl Frontend {
    fn new(m: &SirloinManifest) -> Self {
        let channels = m.in_channels as usize;
        Self {
            alpha: if m.center_tau > 0.0 {
                -(-1.0 / m.center_tau).exp_m1()
            } else {
                0.0
            },
            previous: vec![0.0; channels],
            raw: Tensor::new(6 + CHUNK, channels),
            halos: HashMap::new(),
            stationary: m.unet_causal_mode == UnetCausalMode::FrameLnStationary,
        }
    }

    fn reset(&mut self) {
        self.previous.fill(0.0);
        self.raw.data.fill(0.0);
        for halo in self.halos.values_mut() {
            halo.data.fill(0.0);
        }
    }

    fn preprocess(&mut self, net: &Network, spikes: &[f32], day: Day<'_>) -> Tensor {
        let c = self.raw.cols;
        let mut signal = Tensor::new(CHUNK, c);
        let mut valid = [false; CHUNK];
        self.raw.data[6 * c..].fill(0.0);
        for (t, row) in spikes.chunks_exact(c).enumerate() {
            valid[t] = row.iter().any(|&v| v != -100.0);
            if valid[t] {
                for (&value, dest) in row.iter().zip(self.raw.row_mut(6 + t)) {
                    *dest = half(value);
                }
            }
        }
        let taps = net.model.w.raw("smooth");
        for (t, &ok) in valid.iter().enumerate() {
            let y = signal.row_mut(t);
            if ok {
                crate::kernels::smooth_window(taps, &self.raw.data[t * c..(t + 7) * c], y);
            }
            // Missing bins still decay the running center. Clear the output
            // only after applying the bias in native electrode order.
            for (v, prev) in y.iter_mut().zip(&mut self.previous) {
                *v -= *prev;
                *prev = v.mul_add(self.alpha, *prev);
            }
        }
        self.raw.data.copy_within(CHUNK * c.., 0);
        apply_affine(
            &mut signal,
            day.0,
            day.1,
            &[],
            &net.m.day_affines.channel_order,
        );
        for (t, ok) in valid.into_iter().enumerate() {
            if !ok {
                signal.row_mut(t).fill(0.0);
            }
        }
        signal
    }

    fn pair(&mut self, w: &Weights, key: &str, mut x: Tensor, level: usize, down: bool) -> Tensor {
        let dilation = if self.stationary { 1 << level } else { 1 };
        if down && level != 0 && !self.stationary {
            for t in 1..x.rows / 2 {
                x.data
                    .copy_within(2 * t * x.cols..(2 * t + 1) * x.cols, t * x.cols);
            }
            x.resize(x.rows / 2, x.cols);
        }
        for layer in 0..2 {
            let name = format!("{key}.{layer}");
            let halo = self
                .halos
                .entry(name.clone())
                .or_insert_with(|| Tensor::new(2 * dilation, x.cols));
            let mut window = Tensor::new(x.rows, 3 * x.cols);
            for t in 0..x.rows {
                for (k, dst) in window.row_mut(t).chunks_exact_mut(x.cols).enumerate() {
                    let i = t + k * dilation;
                    dst.copy_from_slice(if i < halo.rows {
                        halo.row(i)
                    } else {
                        x.row(i - halo.rows)
                    });
                }
            }
            // At dilation 16 a quantum replaces just half the 32-row halo.
            let take = x.rows.min(halo.rows) * x.cols;
            let keep = halo.data.len() - take;
            halo.data.copy_within(take.., 0);
            halo.data[keep..].copy_from_slice(&x.data[x.data.len() - take..]);
            let quantum = if self.stationary {
                CHUNK
            } else {
                CHUNK >> level
            };
            x = w.norm(
                &format!("{name}.ln"),
                &w.unet(&name, &window, quantum),
                true,
            );
        }
        x
    }

    fn evaluate(&mut self, net: &Network, spikes: &[f32], day: Day<'_>) -> Tensor {
        let c = net.m.in_channels as usize;
        let n = spikes.len() / c;
        let w = &net.model.w;
        let mut h = if n <= CHUNK {
            self.preprocess(net, spikes, day)
        } else {
            let mut h = Tensor::new(n.next_multiple_of(CHUNK), c);
            for (input, output) in spikes
                .chunks(CHUNK * c)
                .zip(h.data.chunks_exact_mut(CHUNK * c))
            {
                output.copy_from_slice(&self.preprocess(net, input, day).data);
            }
            h
        };
        let levels = net.m.widths.len();
        let mut skips = Vec::with_capacity(levels);
        for i in 0..levels {
            h = self.pair(w, &format!("down.{i}"), h, i, true);
            skips.push(h.clone());
        }
        h = self.pair(w, "mid", h, levels, true);
        for (i, skip) in skips.into_iter().rev().enumerate() {
            let level = levels - i - 1;
            let quantum = if self.stationary {
                CHUNK
            } else {
                CHUNK >> (level + 1)
            };
            h = w.unet(&format!("up.{i}"), &h, quantum);
            if !self.stationary {
                let mut expanded = Tensor::new(2 * h.rows, h.cols);
                for t in 0..expanded.rows {
                    expanded.row_mut(t).copy_from_slice(h.row(t / 2));
                }
                h = expanded;
            }
            h = self.pair(
                w,
                &format!("refine.{i}"),
                concatenate(&skip, &h),
                level,
                false,
            );
        }
        h = w.linear("project", &h);
        h.resize(n, h.cols);
        h
    }
}

struct Stream {
    frontend: Frontend,
    encoder: KvBank,
    cross: KvBank,
    offset: usize,
    reserved: usize,
    hidden: Tensor,
    winners: Vec<u8>,
    saved: Vec<f32>,
    scratch: Tensor,
}

impl Stream {
    fn new(net: &Network, capacity: usize) -> Result<Self> {
        let m = &net.model;
        let sink = net.m.prefix_sink_bins as usize;
        let bank = |layers, kind| {
            KvBank::new(
                layers,
                m.heads,
                m.d / m.heads,
                capacity,
                sink,
                storage(net.mode, kind),
            )
        };
        let mut stream = Self {
            frontend: Frontend::new(&net.m),
            encoder: bank(m.enc_layers, Bank::Encoder)?,
            cross: bank(m.dec_layers, Bank::Cross)?,
            offset: sink,
            reserved: sink,
            hidden: Tensor::default(),
            winners: Vec::new(),
            saved: Vec::new(),
            scratch: Tensor::default(),
        };
        stream.reset(net)?;
        Ok(stream)
    }

    fn reset(&mut self, net: &Network) -> Result<()> {
        self.frontend.reset();
        self.offset = self.encoder.sink;
        self.reserved = self.offset;
        self.hidden = Tensor::default();
        self.winners.clear();
        self.saved.clear();
        self.encoder.seed(&net.tables.encoder_seed)?;
        self.cross.seed(&net.tables.cross_seed)
    }

    fn encode(
        &mut self,
        net: &Network,
        neural: Tensor,
        offset: usize,
        save: bool,
    ) -> Result<Tensor> {
        let mut entry = net.entry(neural);
        if save {
            let room =
                (net.m.pass2_max_bins as usize * net.model.d).saturating_sub(self.saved.len());
            self.saved
                .extend_from_slice(&entry.data[..room.min(entry.data.len())]);
        }
        net.position(&mut entry, offset);
        let reserved = offset + entry.rows.next_multiple_of(CHUNK);
        net.model.encoder(
            entry,
            Some(Streaming {
                bank: &mut self.encoder,
                offset,
                reserved,
                scratch: &mut self.scratch,
            }),
        )
    }

    fn advance(
        &mut self,
        net: &Network,
        spikes: &[f32],
        day: Day<'_>,
        save: bool,
        mut result: Option<&mut EncoderChunkResult>,
    ) -> Result<()> {
        let neural = self.frontend.evaluate(net, spikes, day);
        self.winners.clear();
        if net.m.ctc_tap == CtcTapMode::Adapter {
            if let Some(out) = &mut result {
                net.ctc(&neural, out, &mut self.winners)?;
            }
        }
        self.hidden = self.encode(net, neural, self.offset, save)?;
        net.model
            .project_cross(&self.hidden, &mut self.cross, self.offset)?;
        self.reserved = self.offset + CHUNK;
        self.offset += self.hidden.rows;
        if net.m.ctc_tap == CtcTapMode::Encoder {
            if let Some(out) = result {
                net.ctc(&self.hidden, out, &mut self.winners)?;
            }
        }
        Ok(())
    }
}

// Use a full preroll panel up to the first FIFO eviction. Beyond that point
// each quantum must attend to its own window. Short tails are always separate.
fn batches(
    mut rows: usize,
    mut offset: usize,
    capacity: usize,
) -> impl Iterator<Item = (usize, usize)> {
    std::iter::from_fn(move || {
        if rows == 0 {
            return None;
        }
        let n = if rows < CHUNK {
            rows
        } else {
            rows.min(PREROLL)
                .min(capacity.saturating_sub(offset).max(CHUNK))
                / CHUNK
                * CHUNK
        };
        rows -= n;
        offset += n;
        Some((offset - n, n))
    })
}

/// A live decoder with a pinned prefix, rolling attention state, and a
/// separate background stream for turn-end language model subtraction.
pub struct CpuSirloinBackend {
    net: Network,
    live: Stream,
    expanded: Cross,
    deferred: Vec<f32>,
    day: i32,
    override_affine: Option<(Vec<f32>, Vec<f32>)>,
    ready: bool,
    revision: Option<(Tensor, KvBank)>,
    silence: Option<KvBank>,
    reuse_frontend: bool,
    revision_draft: bool,
    beam_draft: bool,
    candidates: Option<Vec<LiveBeamCandidate>>,
}

impl CpuSirloinBackend {
    /// Exact pre-softmax blank argmax decisions for the last live arrival.
    pub fn ctc_blank_winners(&self) -> &[u8] {
        &self.live.winners
    }

    /// Select the optional integer decoder kernels for subsequent searches.
    pub fn set_fast_int8(&mut self, enabled: bool) {
        self.net.model.w.set_fast_int8(enabled);
    }

    /// Open a live validation pack. See [crate::open_sirloin] for the boxed API.
    pub fn new(source: &PackSource, config: &RuntimeConfig) -> Result<Self> {
        let net = Network::new(source, config)?;
        let live = Stream::new(&net, net.m.max_source_positions as usize)?;
        Ok(Self {
            net,
            live,
            expanded: Cross::default(),
            deferred: Vec::new(),
            day: -1,
            override_affine: None,
            ready: false,
            revision: None,
            silence: None,
            reuse_frontend: config.reuse_frontend,
            revision_draft: config.revision_draft,
            beam_draft: config.beam_draft,
            candidates: None,
        })
    }

    fn check_arrival(&self, spikes: &[f32], count: usize, limit: usize) -> Result<()> {
        if !self.ready
            || self.live.offset != self.live.reserved
            || self.live.offset > u32::MAX as usize - limit
            || !(1..=limit).contains(&count)
            || spikes.len() != count * self.net.m.in_channels as usize
        {
            return Err(invalid("Invalid, unbound, or post-partial arrival"));
        }
        check_spikes(spikes)
    }

    fn finish_gate(&mut self) -> Result<()> {
        let d = self.net.model.d;
        let n = self.deferred.len() / d;
        let start = self.live.offset - n;
        for (offset, rows) in batches(n, start, self.live.encoder.capacity) {
            let at = (offset - start) * d;
            let mut tap = Tensor::from_vec(rows, d, self.deferred[at..at + rows * d].to_vec());
            if self.net.m.ctc_tap == CtcTapMode::Adapter {
                tap = self
                    .live
                    .encode(&self.net, tap, offset, self.reuse_frontend)?;
            }
            self.net
                .model
                .project_cross(&tap, &mut self.live.cross, offset)?;
            if offset + rows == self.live.offset {
                self.live.hidden = tap.slice(rows.saturating_sub(CHUNK), rows.min(CHUNK));
            }
        }
        self.deferred.clear();
        Ok(())
    }

    fn prepare_source(&mut self) -> Result<()> {
        if !self.ready || self.live.offset <= self.live.encoder.sink {
            return Err(invalid("Append a neural quantum before decoding"));
        }
        self.finish_gate()?;
        self.expanded
            .update(&self.live.cross, self.live.offset, self.live.reserved);
        Ok(())
    }

    fn affine(&self, id: i32) -> Day<'_> {
        if id == self.day {
            if let Some((w, b)) = &self.override_affine {
                return (w, b);
            }
        }
        select_day(&self.net.m.day_affines, &self.net.days, id)
    }

    fn prepare_revision(
        &mut self,
        spikes: &[f32],
        count: u32,
        id: i32,
    ) -> Result<(Tensor, KvBank)> {
        // Never expose stale Pass-2 scores following a failed revision.
        self.revision = None;
        if !self.ready
            || id < -1
            || count == 0
            || count > self.net.m.pass2_max_bins
            || count as usize > self.live.offset - self.live.encoder.sink
        {
            return Err(invalid(
                "Pass 2 requires a dual-mode pack and an arrived prefix",
            ));
        }
        if spikes.is_empty() && self.reuse_frontend {
            self.finish_gate()?;
        }
        let hidden = self.revision_encoder(spikes, count as usize, id)?;
        let model = &self.net.model;
        let mut bank = KvBank::new(
            model.dec_layers,
            model.heads,
            model.d / model.heads,
            hidden.rows,
            self.live.encoder.sink,
            storage(self.net.mode, Bank::Cross),
        )?;
        model.project_cross(&hidden, &mut bank, 0)?;
        Ok((hidden, bank))
    }

    fn revision_encoder(&self, spikes: &[f32], count: usize, id: i32) -> Result<Tensor> {
        let net = &self.net;
        let d = net.model.d;
        let c = net.m.in_channels as usize;
        let prefix = &net.tables.prefix;
        let mut x = Tensor::new(self.live.encoder.sink + count, d);
        for (i, v) in x.data.iter_mut().enumerate() {
            *v = (prefix.get(i).copied().unwrap_or(0.0) + net.positions[i])
                + net.tables.modes[d + i % d];
        }
        let entries = &mut x.data[prefix.len()..];
        if spikes.is_empty() {
            if !self.reuse_frontend || self.live.saved.len() < entries.len() {
                return Err(invalid("No reusable frontend entries"));
            }
            axpy(1.0, &self.live.saved[..entries.len()], entries);
        } else {
            if spikes.len() != count * c {
                return Err(invalid("Pass-2 input length mismatch"));
            }
            check_spikes(spikes)?;
            let mut front = Frontend::new(&net.m);
            let day = self.affine(id);
            // Replay sequentially. EMA and each left-context buffer must carry
            // over a quantum boundary before evaluating the following packet.
            for (packet, dst) in spikes.chunks(CHUNK * c).zip(entries.chunks_mut(CHUNK * d)) {
                let h = net.entry(front.evaluate(net, packet, day));
                axpy(1.0, &h.data, dst);
            }
        }
        net.model.encoder(x, None)
    }
}

fn check_spikes(spikes: &[f32]) -> Result<()> {
    if spikes.iter().any(|&v| !half(v).is_finite()) {
        return Err(invalid("Spikes outside binary16 range"));
    }
    Ok(())
}

impl SirloinBackend for CpuSirloinBackend {
    fn capabilities(&self) -> BackendCapabilities {
        probe_cpu_capabilities()
    }
    fn manifest(&self) -> &SirloinManifest {
        &self.net.m
    }

    fn reset(&mut self, day: i32) -> Result<()> {
        if day < -1 {
            return Err(invalid("Invalid recording day"));
        }
        self.ready = false;
        if let Some(rows) = &mut self.candidates {
            rows.clear();
        }
        self.day = day;
        self.override_affine = None;
        self.live.reset(&self.net)?;
        self.expanded.invalidate();
        self.deferred.clear();
        self.revision = None;
        self.ready = true;
        Ok(())
    }

    fn set_day_affine_override(&mut self, blocks: &[f32], bias: &[f32]) -> Result<()> {
        if blocks.is_empty() && bias.is_empty() {
            self.override_affine = None;
            return Ok(());
        }
        let c = self.net.m.in_channels as usize;
        if blocks.len() != 128 * c || bias.len() != c {
            return Err(invalid(
                "Day override requires physical 128 x 128 blocks and native bias",
            ));
        }
        let convert = |input: &[f32]| -> Result<Vec<f32>> {
            input
                .iter()
                .map(|&x| {
                    let v = if self.net.m.fp32_preprocess {
                        x
                    } else {
                        half(x)
                    };
                    if v.is_finite() {
                        Ok(v)
                    } else {
                        Err(invalid("Nonfinite daily calibration"))
                    }
                })
                .collect()
        };
        self.override_affine = Some((convert(blocks)?, convert(bias)?));
        Ok(())
    }

    fn encode_chunk(
        &mut self,
        spikes: &[f32],
        count: u32,
        _is_flush: bool,
    ) -> Result<EncoderChunkResult> {
        let start = Instant::now();
        self.check_arrival(spikes, count as usize, CHUNK)?;
        self.finish_gate()?;
        self.revision = None;
        let mut result = EncoderChunkResult::default();
        let affine = self.override_affine.as_ref().map_or_else(
            || select_day(&self.net.m.day_affines, &self.net.days, self.day),
            |(w, b)| (w.as_slice(), b.as_slice()),
        );
        self.live.advance(
            &self.net,
            spikes,
            affine,
            self.reuse_frontend,
            Some(&mut result),
        )?;
        result.encode_ms = start.elapsed().as_secs_f64() * 1000.0;
        Ok(result)
    }

    fn encode_chunk_gate_only(
        &mut self,
        spikes: &[f32],
        count: u32,
        _is_flush: bool,
    ) -> Result<EncoderChunkResult> {
        let start = Instant::now();
        let count = count as usize;
        self.check_arrival(spikes, count, PREROLL)?;
        self.revision = None;
        let mut result = EncoderChunkResult::default();
        let affine = self.override_affine.as_ref().map_or_else(
            || select_day(&self.net.m.day_affines, &self.net.days, self.day),
            |(w, b)| (w.as_slice(), b.as_slice()),
        );
        let neural = self.live.frontend.evaluate(&self.net, spikes, affine);
        self.live.winners.clear();
        for (offset, rows) in batches(count, self.live.offset, self.live.encoder.capacity) {
            let mut tap = neural.slice(offset - self.live.offset, rows);
            if self.net.m.ctc_tap == CtcTapMode::Encoder {
                tap = self
                    .live
                    .encode(&self.net, tap, offset, self.reuse_frontend)?;
            }
            self.net.ctc(&tap, &mut result, &mut self.live.winners)?;
            // Keep taps for a possible wake and project only when needed.
            self.deferred.extend_from_slice(&tap.data);
        }
        self.live.reserved = self.live.offset + count.next_multiple_of(CHUNK);
        self.live.offset += count;
        if self.deferred.len() > PREROLL.max(self.live.encoder.capacity) * self.net.model.d {
            self.finish_gate()?;
        }
        result.encode_ms = start.elapsed().as_secs_f64() * 1000.0;
        Ok(result)
    }

    fn can_defer_gate_encode(&self) -> bool {
        true
    }

    fn finish_gate_encode(&mut self) -> Result<f64> {
        self.finish_gate()?;
        Ok(0.) // CPU work is accounted in wall time, never GPU time.
    }

    fn set_capture_live_nbest(&mut self, enabled: bool) {
        if enabled {
            self.candidates.get_or_insert_with(Vec::new);
        } else {
            self.candidates = None;
        }
    }

    fn last_live_candidates(&self) -> Vec<LiveBeamCandidate> {
        self.candidates.clone().unwrap_or_default()
    }

    fn decode_live(
        &mut self,
        prefix: &[i32],
        beam: u32,
        budget: u32,
        final_arrival: bool,
    ) -> Result<DecodeOutput> {
        self.decode_live_with_draft(prefix, beam, budget, final_arrival, &[])
    }

    fn decode_live_with_draft(
        &mut self,
        prefix: &[i32],
        beam: u32,
        budget: u32,
        final_arrival: bool,
        draft: &[i32],
    ) -> Result<DecodeOutput> {
        let start = Instant::now();
        let draft = if self.beam_draft && beam == 1 {
            draft
        } else {
            &[]
        };
        if let Some(rows) = &mut self.candidates {
            rows.clear();
        }
        self.prepare_source()?;
        let capture = self
            .candidates
            .as_mut()
            .filter(|_| matches!(beam, 3 | 5 | 8))
            .map(NBest::Live);
        let mut out = self
            .net
            .model
            .decoder(&self.expanded, storage(self.net.mode, Bank::Decoder), true)
            .search(prefix, beam, budget, final_arrival, draft, capture)?;
        out.decode_ms = start.elapsed().as_secs_f64() * 1000.0;
        Ok(out)
    }

    fn score_forced_tail(&mut self, prefix: &[i32], tail: &[i32]) -> Result<f32> {
        self.prepare_source()?;
        self.net
            .model
            .decoder(&self.expanded, storage(self.net.mode, Bank::Decoder), true)
            .score_tail(prefix, tail)
    }

    fn revise_turn(
        &mut self,
        spikes: &[f32],
        count: u32,
        id: i32,
        beam: u32,
        budget: u32,
        draft: &[i32],
    ) -> Result<DecodeOutput> {
        let start = Instant::now();
        let (hidden, bank) = self.prepare_revision(spikes, count, id)?;
        let model = &self.net.model;
        let encoded = Instant::now();
        let cross = Cross::from_bank(&bank);
        let mut out = model
            .decoder(&cross, storage(self.net.mode, Bank::Decoder), true)
            .search(
                &model.tokens.prefix,
                beam,
                budget,
                true,
                if self.revision_draft { draft } else { &[] },
                None,
            )?;
        self.revision = Some((hidden, bank));
        out.encode_ms = encoded.duration_since(start).as_secs_f64() * 1000.0;
        out.decode_ms = encoded.elapsed().as_secs_f64() * 1000.0;
        Ok(out)
    }

    fn discard_turn(&mut self) -> Result<()> {
        self.ready = false;
        if let Some(rows) = &mut self.candidates {
            rows.clear();
        }
        self.expanded.invalidate();
        self.deferred.clear();
        self.revision = None;
        self.live.saved.clear();
        self.live.winners.clear();
        self.live.hidden = Tensor::default();
        Ok(())
    }

    fn prepare_ilme_background(&mut self) -> Result<()> {
        if self.silence.is_some() {
            return Ok(());
        }
        let net = &self.net;
        let id = *net
            .m
            .day_affines
            .day_ids
            .iter()
            .min()
            .expect("validated day list");
        let day = select_day(&net.m.day_affines, &net.days, id);
        let mut background = Stream::new(net, net.m.prefix_sink_bins as usize + 64)?;
        let zeros = vec![0.0; CHUNK * net.m.in_channels as usize];
        for _ in 0..4 {
            background.advance(net, &zeros, day, false, None)?;
        }
        self.silence = Some(background.cross);
        Ok(())
    }

    fn turn_nbest(&mut self, beam: u32, max_new: u32) -> Result<Vec<TurnCandidate>> {
        if !matches!(beam, 8 | 16) || max_new == 0 {
            return Err(invalid("TurnSearch requires beam 8 or 16"));
        }
        self.prepare_source()?;
        self.net
            .model
            .decoder(&self.expanded, Storage::Float, false)
            .turn_search(beam, max_new)
    }

    fn turn_nbest_revision(
        &mut self,
        spikes: &[f32],
        count: u32,
        day: i32,
        beam: u32,
        max_new: u32,
    ) -> Result<Vec<TurnCandidate>> {
        if !matches!(beam, 8 | 16) || max_new == 0 {
            return Err(invalid("Pass-2 TurnSearch requires beam 8 or 16"));
        }
        let (hidden, bank) = self.prepare_revision(spikes, count, day)?;
        let cross = Cross::from_bank(&bank);
        let finished = self
            .net
            .model
            .decoder(&cross, Storage::Float, false)
            .turn_search(beam, max_new)?;
        self.revision = Some((hidden, bank));
        Ok(finished)
    }

    fn score_live_paths(&mut self, paths: &[Vec<i32>]) -> Result<Vec<f64>> {
        self.prepare_source()?;
        self.net
            .model
            .decoder(&self.expanded, Storage::Float, false)
            .teacher(paths)
    }

    fn score_revision_paths(&mut self, paths: &[Vec<i32>]) -> Result<Vec<f64>> {
        let (_, bank) = self
            .revision
            .as_ref()
            .ok_or_else(|| invalid("Missing Pass-2 search state"))?;
        let cross = Cross::from_bank(bank);
        self.net
            .model
            .decoder(&cross, Storage::Float, false)
            .teacher(paths)
    }

    fn ilme_background_logprobs(&mut self, paths: &[Vec<i32>]) -> Result<Vec<f64>> {
        self.prepare_ilme_background()?;
        let cross = Cross::from_bank(self.silence.as_ref().expect("prepared silence"));
        self.net
            .model
            .decoder(&cross, Storage::Float, false)
            .teacher(paths)
    }

    fn probe_forced(&mut self, ids: &[i32], bidirectional: bool) -> Result<ForcedLogitsResult> {
        let pass2;
        let (cross, hidden) = if bidirectional {
            let (hidden, bank) = self
                .revision
                .as_ref()
                .ok_or_else(|| invalid("No Pass-2 state to probe"))?;
            pass2 = Cross::from_bank(bank);
            (&pass2, hidden)
        } else {
            self.prepare_source()?;
            (&self.expanded, &self.live.hidden)
        };
        let logits = self
            .net
            .model
            .decoder(cross, storage(self.net.mode, Bank::Decoder), true)
            .forced(ids)?;
        Ok(ForcedLogitsResult {
            logits,
            encoder_hidden: hidden.data.clone(),
        })
    }
}
