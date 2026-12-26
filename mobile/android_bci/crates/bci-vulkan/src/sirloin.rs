//! Causal SIRLOIN with a pinned prefix and a FIFO of complete, reserved
//! quanta. Revision and silence own separate cross-attention histories.
use crate::{
    attention::{kv_bits, revision_op, Kind, KvCache, Shape, Source, View},
    context::*,
    npz::Archive,
    pack::{self, Files, SpeechPack},
    search::capture_width,
    unet::{layer_norm, validity, Calibration, History, Unet},
    weights::{Linear, Weights},
    whisper::{Model, Search, Whisper},
    *,
};
use half::f16;
use std::{sync::Arc, time::Instant};

const QUANTUM: u32 = 16;
const PREROLL: u32 = 9 * QUANTUM;
fn cache(
    gpu: &Arc<Device>,
    m: &SirloinManifest,
    mode: KvCacheMode,
    capacity: u32,
    kind: Kind,
) -> Result<KvCache> {
    let layers = if kind == Kind::Encoder {
        m.n_enc_layers
    } else {
        m.n_dec_layers
    };
    KvCache::new(
        gpu,
        Shape {
            d: m.d_model,
            heads: m.n_heads,
            layers,
            capacity,
            slots: 1,
            sink: m.prefix_sink_bins,
            bits: kv_bits(mode, kind),
        },
    )
}
struct Stream {
    history: History,
    encoder: KvCache,
    source: Source,
    hidden: Buffer,
    saved: Option<Buffer>,
    last: u32,
    deferred: u32,
}
impl Stream {
    fn new(
        gpu: &Arc<Device>,
        m: &SirloinManifest,
        mode: KvCacheMode,
        capacity: u32,
        save: bool,
    ) -> Result<Self> {
        let saved = if save && m.pass2_max_bins > 0 {
            Some(gpu.floats(m.pass2_max_bins.next_multiple_of(QUANTUM) * m.d_model)?)
        } else {
            None
        };
        Ok(Self {
            history: History::new(gpu, m.in_channels)?,
            encoder: cache(gpu, m, mode, capacity, Kind::Encoder)?,
            source: Source {
                kv: cache(gpu, m, mode, capacity, Kind::Cross)?,
                visible: 0,
                reserved: 0,
            },
            hidden: gpu.host(QUANTUM * m.d_model)?,
            saved,
            last: 0,
            deferred: 0,
        })
    }
    fn initialize(&mut self, ctx: &mut VkContext, front: &Frontend) -> Result<()> {
        let mut b = ctx.record()?;
        self.history.clear(&mut b)?;
        let sink = front.sink;
        for (kv, seed, kind) in [
            (&self.encoder, &front.enc_seed, Kind::Encoder),
            (&self.source.kv, &front.cross_seed, Kind::Cross),
        ] {
            for l in 0..kv.shape.layers {
                kv.append(
                    &mut b,
                    l,
                    seed,
                    sink,
                    View::stream(kind, 0, sink),
                    [l * 2 * front.d * sink, 2 * front.d],
                )?;
            }
        }
        b.submit()?;
        self.last = 0;
        self.deferred = 0;
        self.source.visible = sink;
        self.source.reserved = sink;
        Ok(())
    }
    fn commit(&mut self, count: u32, gate_only: bool) {
        self.source.reserved = self.source.visible + count.next_multiple_of(QUANTUM);
        self.source.visible += count;
        self.last = (count - 1) % QUANTUM + 1;
        // Recording drains a full block before reusing its storage.
        self.deferred = if gate_only {
            self.deferred % PREROLL + count
        } else {
            0
        };
    }
}

#[derive(Clone)]
struct Inputs {
    flags: Buffer,
    spikes: Buffer,
    smoothed: Buffer,
    calibrated: Buffer,
}
impl Inputs {
    fn new(gpu: &Arc<Device>, n: u32, c: u32) -> Result<Self> {
        Ok(Self {
            flags: gpu.host(n)?,
            spikes: gpu.host(n * c)?,
            smoothed: gpu.floats(n * c)?,
            calibrated: gpu.floats(n * c)?,
        })
    }
}
struct Frontend {
    c: u32,
    d: u32,
    sink: u32,
    single: u32,
    alpha: f32,
    bits: u32,
    tap: CtcTapMode,
    classes: u32,
    blank: u32,
    unet: Unet,
    enc_seed: Buffer,
    cross_seed: Buffer,
    order: Buffer,
    positions: Buffer,
    revision: Option<Buffer>,
    next_positions: Buffer,
    frequencies: Vec<f32>,
    mode_embedding: Vec<f32>,
    inputs: Inputs,
    entry: Buffer,
    deferred: Buffer,
    norm: Buffer,
    ctc: Buffer,
    nonblank: Buffer,
    winner: Buffer,
}
#[derive(Clone, Copy, PartialEq)]
enum ArrivalKind {
    Full,
    Gate,
    Background,
}
struct Arrival<'a> {
    samples: &'a [f32],
    count: u32,
    affine: &'a Calibration,
    kind: ArrivalKind,
}

fn seed_data(
    gpu: &Arc<Device>,
    a: &Archive,
    name: &str,
    layers: u32,
    m: &SirloinManifest,
) -> Result<Buffer> {
    let k = a[&format!("{name}_k_cache")].floats()?;
    let v = a[&format!("{name}_v_cache")].floats()?;
    let (d, heads, sink) = (
        m.d_model as usize,
        m.n_heads as usize,
        m.prefix_sink_bins as usize,
    );
    let hd = d / heads;
    // The sidecar is [layer, head, time, channel]. The append shader
    // consumes [layer, time, K/V, head, channel].
    let mut kv = vec![0.; 2 * d * sink * layers as usize];
    for l in 0..layers as usize {
        for t in 0..sink {
            for h in 0..heads {
                let src = ((l * heads + h) * sink + t) * hd;
                let dst = (l * sink + t) * 2 * d + h * hd;
                kv[dst..dst + hd].copy_from_slice(&k[src..src + hd]);
                kv[dst + d..dst + d + hd].copy_from_slice(&v[src..src + hd]);
            }
        }
    }
    gpu.upload(&kv)
}
impl Frontend {
    fn new(
        ctx: &mut VkContext,
        m: &SirloinManifest,
        w: &Weights,
        a: &Archive,
        mode: KvCacheMode,
    ) -> Result<Self> {
        let (c, d, sink) = (m.in_channels, m.d_model, m.prefix_sink_bins);
        let bits = if m.fp32_preprocess { 32 } else { 16 };
        let unet = Unet::new(
            ctx,
            w,
            m.widths.len(),
            false,
            m.unet_causal_mode == UnetCausalMode::FrameLnStationary,
            1e-5,
        )?;
        for kind in [Kind::Encoder, Kind::Cross] {
            for op in [0, 1, 3, 4] {
                ctx.prewarm(k("sirloin_attention", op).bits(kv_bits(mode, kind)))?;
            }
        }
        for op in 0..=5 {
            let precision = if op < 2 { bits } else { 16 };
            ctx.prewarm(k("sirloin_frontend", op).bits(precision))?;
            if m.pass2_max_bins > 0 {
                let op = if op == 5 {
                    revision_op(d / m.n_heads)
                } else {
                    op
                };
                ctx.prewarm(k("sirloin_revision", op).bits(precision))?;
            }
        }
        Linear::default().warm(ctx, &w["ctc"])?;
        let gpu = &ctx.gpu;
        let mut pos = a["enc_embed_positions"].floats()?;
        let mode_embedding = a["mode_embedding"].floats()?;
        let width = d as usize;
        let revision = if m.pass2_max_bins > 0 {
            let prefix = a["prefix_sink"].floats()?;
            let values = pos
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    (prefix.get(i).copied().unwrap_or(0.) + v) + mode_embedding[width + i % width]
                })
                .collect::<Vec<_>>();
            Some(gpu.upload(&values)?)
        } else {
            None
        };
        for (i, v) in pos.iter_mut().enumerate() {
            *v += mode_embedding[i % width];
        }
        let scale = (-10000f64.ln() / f64::from((d / 2 - 1).max(1))) as f32;
        let frequencies = (0..d / 2).map(|j| (j as f32 * scale).exp()).collect();
        Ok(Self {
            c,
            d,
            sink,
            single: u32::from(m.neural_entry_mode == NeuralEntryMode::SingleGelu),
            alpha: if m.center_tau > 0. {
                -(-1.0 / m.center_tau).exp_m1()
            } else {
                0.
            },
            bits,
            tap: m.ctc_tap,
            classes: m.ctc_classes,
            blank: m.blank_id,
            unet,
            enc_seed: seed_data(gpu, a, "enc", m.n_enc_layers, m)?,
            cross_seed: seed_data(gpu, a, "cross", m.n_dec_layers, m)?,
            order: gpu.upload(&m.day_affines.channel_order)?,
            positions: gpu.upload(&pos)?,
            revision,
            next_positions: gpu.host(PREROLL * d)?,
            frequencies,
            mode_embedding,
            inputs: Inputs::new(gpu, PREROLL, c)?,
            entry: gpu.floats(PREROLL * d)?,
            deferred: gpu.floats(PREROLL * d)?,
            norm: gpu.floats(PREROLL * d)?,
            ctc: gpu.floats(PREROLL * m.ctc_classes)?,
            nonblank: gpu.host(PREROLL)?,
            winner: gpu.host(PREROLL)?,
        })
    }
    fn position(&self, first: u32, count: u32) -> Result<(&Buffer, u32)> {
        let d = self.d as usize;
        let exported = self.positions.size() / (4 * d as u64);
        if u64::from(first + count) <= exported {
            return Ok((&self.positions, first * self.d));
        }
        // Walk absolute time past the exported table, independently of
        // which physical ring slot is being overwritten.
        let mut values = Vec::with_capacity(count as usize * d);
        for t in first..first + count {
            if u64::from(t) < exported {
                values.extend(self.positions.read::<f32>(d, t as usize * d)?);
            } else {
                for j in 0..d {
                    let angle = t as f32 * self.frequencies[j % (d / 2)];
                    values.push(
                        (if j < d / 2 { angle.sin() } else { angle.cos() })
                            + self.mode_embedding[j],
                    );
                }
            }
        }
        self.next_positions.write(&values, 0)?;
        Ok((&self.next_positions, 0))
    }
    fn features(
        &mut self,
        b: &mut Batch<'_>,
        w: &Weights,
        input: &[f32],
        count: u32,
        affine: &Calibration,
        live: Option<&mut History>,
    ) -> Result<Buffer> {
        let c = self.c;
        let n = count.next_multiple_of(QUANTUM);
        let mut valid = validity(input, count, c, true)?;
        valid.resize(n as usize, 0);
        let (buffers, kernel) = if live.is_some() {
            (self.inputs.clone(), "sirloin_frontend")
        } else {
            (Inputs::new(b.gpu(), n, c)?, "sirloin_revision")
        };
        buffers.flags.write(&valid, 0)?;
        buffers.spikes.write(input, 0)?;
        b.dispatch(
            k(kernel, 0).bits(self.bits),
            bind![
                &buffers.spikes,
                w["smooth"].single(),
                None,
                &buffers.smoothed,
                live.as_ref().map(|h| &h.samples),
                None,
                &buffers.flags
            ],
            &[c, n, self.alpha.to_bits()],
            [c.div_ceil(32), 1, 1],
        )?;
        b.dispatch(
            k(kernel, 1).bits(self.bits),
            bind![
                &buffers.smoothed,
                &affine.weight,
                &affine.bias,
                &buffers.calibrated,
                None,
                &self.order,
                &buffers.flags
            ],
            &[c, n],
            [c, n.div_ceil(4), 1],
        )?;
        self.unet.run(b, w, buffers.calibrated, n, c, live)
    }
    fn record(
        &mut self,
        b: &mut Batch<'_>,
        graph: &mut Whisper,
        stream: &mut Stream,
        arrival: Arrival<'_>,
    ) -> Result<()> {
        let Arrival {
            samples,
            count: n,
            affine,
            kind,
        } = arrival;
        let first = stream.source.visible;
        if stream.deferred == PREROLL {
            // Long closed streams have no fixed endpoint. Preserve their
            // complete causal history without growing storage or replaying
            // the frontend. The spill and new arrival share one submission.
            self.finish_gate(b, graph, stream)?;
        }
        let features = self.features(
            b,
            graph.weights(),
            samples,
            n,
            affine,
            Some(&mut stream.history),
        )?;
        let gate = kind == ArrivalKind::Gate;
        let defer_encoder = gate && self.tap == CtcTapMode::Adapter;
        let pending = (stream.deferred % PREROLL) * self.d;
        {
            let (pos, offset) = self.position(first, n)?;
            let d = self.d;
            let saved_offset = (first - self.sink).checked_mul(d);
            let save = stream
                .saved
                .as_ref()
                .zip(saved_offset)
                .map_or(0, |(buf, off)| {
                    (buf.size() / 4)
                        .saturating_sub(u64::from(off))
                        .min(u64::from(n * d)) as u32
                });
            let saved = stream.saved.as_ref().filter(|_| save != 0);
            b.dispatch(
                k("sirloin_frontend", 4),
                bind![
                    &features,
                    None,
                    pos,
                    if defer_encoder {
                        &self.deferred
                    } else {
                        &self.entry
                    },
                    saved
                ],
                &[
                    n * d,
                    self.single,
                    save,
                    saved_offset.unwrap_or_default(),
                    offset,
                    if defer_encoder { pending } else { 0 },
                ],
                elements(n * d),
            )?;
        }
        let full = n / QUANTUM * QUANTUM;
        let tail = n - full;
        if !defer_encoder && n > QUANTUM {
            // Only a fresh encoder-tap preroll reaches this branch. Write
            // complete quanta straight to the deferred buffer. A partial
            // tail needs the same GEMV/GEMM choice as a single arrival.
            let bytes = |rows| u64::from(rows * self.d) * 4;
            graph.encode(
                b,
                &self.entry,
                &self.deferred,
                full,
                Some((&stream.encoder, first)),
            )?;
            if tail == 0 {
                b.copy(
                    &self.deferred,
                    &stream.hidden,
                    bytes(QUANTUM),
                    bytes(full - QUANTUM),
                    0,
                )?;
            } else {
                b.copy(&self.entry, &self.norm, bytes(tail), bytes(full), 0)?;
                graph.encode(
                    b,
                    &self.norm,
                    &stream.hidden,
                    tail,
                    Some((&stream.encoder, first + full)),
                )?;
                b.copy(&stream.hidden, &self.deferred, bytes(tail), 0, bytes(full))?;
            }
        } else if !defer_encoder {
            graph.encode(
                b,
                &self.entry,
                &stream.hidden,
                n,
                Some((&stream.encoder, first)),
            )?;
            if gate {
                b.copy(
                    &stream.hidden,
                    &self.deferred,
                    u64::from(n * self.d) * 4,
                    0,
                    u64::from(pending) * 4,
                )?;
            } else {
                graph.project_cross(b, &stream.source.kv, &stream.hidden, n, first, false)?;
            }
        }
        if kind != ArrivalKind::Background {
            let w = graph.weights();
            let tap = if self.tap == CtcTapMode::Adapter {
                &features
            } else if n > QUANTUM {
                &self.deferred
            } else {
                &stream.hidden
            };
            layer_norm(b, &w["ctc.ln"], tap, &self.norm, n, false, 0)?;
            if full != 0 {
                Linear::default().run(b, &w["ctc"], &self.norm, &self.ctc, full)?;
            }
            if tail != 0 {
                Linear {
                    x_offset: full * self.d,
                    y_offset: full * self.classes,
                    ..Default::default()
                }
                .run(b, &w["ctc"], &self.norm, &self.ctc, tail)?;
            }
            b.dispatch(
                k("sirloin_frontend", 5),
                bind![
                    &self.ctc,
                    None,
                    None,
                    &self.nonblank,
                    None,
                    None,
                    None,
                    &self.winner
                ],
                &[self.classes, self.blank],
                [n, 1, 1],
            )?;
        }
        Ok(())
    }
    fn finish_gate(&self, b: &mut Batch<'_>, graph: &mut Whisper, stream: &Stream) -> Result<()> {
        let first = stream.source.visible - stream.deferred;
        let tail = stream.deferred % QUANTUM;
        let full = stream.deferred - tail;
        let bytes = |rows| u64::from(rows * self.d) * 4;
        let adapter = self.tap == CtcTapMode::Adapter;
        if full != 0 {
            let hidden = if adapter {
                // The positioned entry is the encoder's mutable residual.
                // Reuse the ordinary entry scratch for its final hidden rows.
                graph.encode(
                    b,
                    &self.deferred,
                    &self.entry,
                    full,
                    Some((&stream.encoder, first)),
                )?;
                if tail == 0 {
                    b.copy(
                        &self.entry,
                        &stream.hidden,
                        bytes(QUANTUM),
                        bytes(full - QUANTUM),
                        0,
                    )?;
                }
                &self.entry
            } else {
                &self.deferred
            };
            graph.project_cross(b, &stream.source.kv, hidden, full, first, false)?;
        }
        if tail != 0 {
            // A partial quantum can select GEMV or fall outside the
            // cooperative tile. Preserve the original projection order.
            if adapter {
                b.copy(&self.deferred, &self.entry, bytes(tail), bytes(full), 0)?;
                graph.encode(
                    b,
                    &self.entry,
                    &stream.hidden,
                    tail,
                    Some((&stream.encoder, first + full)),
                )?;
            }
            graph.project_cross(
                b,
                &stream.source.kv,
                &stream.hidden,
                tail,
                first + full,
                false,
            )?;
        }
        Ok(())
    }
    fn advance(
        &mut self,
        ctx: &mut VkContext,
        graph: &mut Whisper,
        stream: &mut Stream,
        arrival: Arrival<'_>,
    ) -> Result<f64> {
        let n = arrival.count;
        let gate = arrival.kind == ArrivalKind::Gate;
        let mut b = ctx.record()?;
        self.record(&mut b, graph, stream, arrival)?;
        let elapsed = b.submit()?;
        stream.commit(n, gate);
        Ok(elapsed)
    }
}

struct Revision {
    source: Source,
    hidden: Buffer,
}

pub struct VulkanSirloinBackend {
    ctx: VkContext,
    manifest: SirloinManifest,
    days: Vec<f32>,
    mode: KvCacheMode,
    beam_draft: bool,
    revision_draft: bool,
    whisper: Whisper,
    frontend: Frontend,
    live: Stream,
    revision: Option<Revision>,
    silence: Option<Source>,
    day: i32,
    affine: Option<Calibration>,
    overridden: bool,
    active: bool,
    winners: Vec<u8>,
    capture: bool,
    candidates: Vec<LiveBeamCandidate>,
}
impl VulkanSirloinBackend {
    pub fn open(source: &PackSource, config: &RuntimeConfig) -> Result<Self> {
        let files = Files(source);
        let mut ctx = VkContext::new(config, "sirloin")?;
        let SpeechPack {
            manifest: m,
            arrays,
            days,
            tokenizer,
            weights,
        } = pack::sirloin(&mut ctx, &files)?;
        let mode = config.kv_cache_override.unwrap_or(m.kv_cache);
        let model = Model {
            d: m.d_model,
            heads: m.n_heads,
            enc: m.n_enc_layers,
            dec: m.n_dec_layers,
            ff: m.enc_ffn_dim.max(m.dec_ffn_dim),
            cache: m.cache_size,
            bits: kv_bits(mode, Kind::Step),
            offline: false,
        };
        let frontend = Frontend::new(&mut ctx, &m, &weights, &arrays, mode)?;
        let whisper = Whisper::new(
            &mut ctx,
            weights,
            tokenizer,
            &arrays,
            model,
            config.steps_per_submission,
        )?;
        ctx.save_cache();
        let live = Stream::new(
            &ctx.gpu,
            &m,
            mode,
            m.max_source_positions,
            config.reuse_frontend,
        )?;
        Ok(Self {
            ctx,
            manifest: m,
            days,
            mode,
            beam_draft: config.beam_draft,
            revision_draft: config.revision_draft,
            whisper,
            frontend,
            live,
            revision: None,
            silence: None,
            day: -1,
            affine: None,
            overridden: false,
            active: false,
            winners: Vec::new(),
            capture: false,
            candidates: Vec::new(),
        })
    }
    /// Binary argmax decisions, distinct from a probability threshold.
    pub fn ctc_blank_winners(&self) -> &[u8] {
        &self.winners
    }
    fn parameters(&self, id: i32) -> Result<Calibration> {
        Calibration::day(
            &self.ctx.gpu,
            &self.manifest.day_affines,
            &self.days,
            id,
            false,
        )?
        .ok_or_else(|| pack_error("Missing calibration"))
    }
    fn check_source(&self) -> Result<()> {
        self.ctx.gpu.healthy()?;
        if !self.active || self.live.last == 0 || self.live.deferred != 0 {
            return Err(invalid("Append a full arrival before decoder search"));
        }
        Ok(())
    }
    fn encode(
        &mut self,
        spikes: &[f32],
        count: u32,
        kind: ArrivalKind,
        search: Option<Search<'_>>,
    ) -> Result<(EncoderChunkResult, DecodeOutput)> {
        let start = Instant::now();
        self.ctx.gpu.healthy()?;
        let limit = if kind == ArrivalKind::Gate && self.live.last == 0 {
            PREROLL
        } else {
            QUANTUM
        };
        if !self.active
            || !(1..=limit).contains(&count)
            || self.live.source.visible != self.live.source.reserved
            || self.live.source.visible > u32::MAX - count.next_multiple_of(QUANTUM)
            || (self.live.deferred != 0 && kind != ArrivalKind::Gate)
        {
            return Err(invalid(
                "Invalid arrival, incomplete history or continuation after a partial quantum",
            ));
        }
        let prior = self.ctx.submissions;
        let result = (|| {
            let mut b = self.ctx.record()?;
            self.frontend.record(
                &mut b,
                &mut self.whisper,
                &mut self.live,
                Arrival {
                    samples: spikes,
                    count,
                    affine: self
                        .affine
                        .as_ref()
                        .ok_or_else(|| invalid("Reset before encoding"))?,
                    kind,
                },
            )?;
            let (gpu_ms, decoded) = if let Some(request) = search {
                self.candidates.clear();
                let capture =
                    (self.capture && capture_width(request.beam)).then_some(&mut self.candidates);
                self.whisper.search_batch(
                    b,
                    &self.live.source,
                    count,
                    Search { capture, ..request },
                )?
            } else {
                (b.submit()?, DecodeOutput::default())
            };
            let nonblank = self.frontend.nonblank.read::<f32>(count as usize, 0)?;
            let words = self.frontend.winner.read::<u32>(count as usize, 0)?;
            let blank = words
                .iter()
                .map(|&v| f16::from_bits(v as u16).to_f32())
                .collect::<Vec<_>>();
            if nonblank.iter().chain(&blank).any(|v| !v.is_finite()) {
                return Err(backend("Nonfinite CTC output"));
            }
            self.live.commit(count, kind == ArrivalKind::Gate);
            self.revision = None;
            self.winners.clear();
            self.winners.extend(words.iter().map(|&v| (v >> 16) as u8));
            let chunk = EncoderChunkResult {
                ctc_blank_prob_fp16: blank,
                ctc_nonblank_prob_fp32: nonblank,
                encode_ms: (start.elapsed().as_secs_f64() * 1000. - decoded.decode_ms).max(0.),
                gpu_ms,
            };
            Ok((chunk, decoded))
        })();
        if result.is_err() {
            // A rejected first submission never cleared these new halos.
            // Once a submission started, a failed wait or search may have
            // modified the ring. Only reset can make it readable again.
            if self.live.last == 0 {
                self.live.history.halos.clear();
            }
            if self.ctx.submissions != prior {
                self.active = false;
                self.candidates.clear();
            }
        }
        result
    }
    /// A Pass-2 search owns its source until the next arrival or reset.
    /// Keep the causal and silence-conditioned caches independent.
    fn encode_revision(&mut self, spikes: &[f32], count: u32, day: i32) -> Result<(Revision, f64)> {
        self.revision = None;
        self.check_source()?;
        let m = &self.manifest;
        let (sink, d) = (m.prefix_sink_bins, m.d_model);
        if day < -1
            || count == 0
            || count > m.pass2_max_bins
            || count > self.live.source.visible - sink
        {
            return Err(invalid("Invalid revision prefix, day or single-mode pack"));
        }
        let n = sink + count;
        let affine = if day == self.day {
            self.affine
                .clone()
                .ok_or_else(|| invalid("Missing recording day"))?
        } else {
            self.parameters(day)?
        };
        let mut b = self.ctx.record()?;
        let features = if spikes.is_empty() {
            if self.day != day {
                return Err(invalid("Saved frontend belongs to another day"));
            }
            self.live
                .saved
                .clone()
                .ok_or_else(|| invalid("No saved frontend"))?
        } else {
            self.frontend
                .features(&mut b, self.whisper.weights(), spikes, count, &affine, None)?
        };
        let input = b.gpu().floats(n * d)?;
        let hidden = b.gpu().host(n * d)?;
        let positions = self
            .frontend
            .revision
            .as_ref()
            .ok_or_else(|| invalid("Missing Pass-2 position table"))?;
        b.dispatch(
            k("sirloin_revision", if spikes.is_empty() { 4 } else { 3 }),
            bind![&features, None, positions, &input],
            &[n * d, sink * d, self.frontend.single, n * d],
            elements(n * d),
        )?;
        self.whisper.encode(&mut b, &input, &hidden, n, None)?;
        let kv = cache(b.gpu(), m, self.mode, n, Kind::Cross)?;
        self.whisper
            .project_cross(&mut b, &kv, &hidden, n, 0, true)?;
        let gpu = b.submit()?;
        let source = Source {
            kv,
            visible: n,
            reserved: n,
        };
        Ok((Revision { source, hidden }, gpu))
    }
    fn live_request<'a>(
        &self,
        prompt: &'a [i32],
        beam: u32,
        budget: u32,
        final_arrival: bool,
        draft: &'a [i32],
    ) -> Search<'a> {
        Search {
            prompt,
            beam,
            budget,
            final_arrival,
            // A slot-zero match cannot prove the other paths in a beam
            // lose after length penalties, termination and tie breaking.
            draft: if self.beam_draft && beam == 1 {
                draft
            } else {
                &[]
            },
            capture: None,
        }
    }
}
impl SirloinBackend for VulkanSirloinBackend {
    fn capabilities(&self) -> BackendCapabilities {
        self.ctx.caps()
    }
    fn manifest(&self) -> &SirloinManifest {
        &self.manifest
    }
    fn reset(&mut self, day: i32) -> Result<()> {
        if day < -1 {
            return Err(invalid("Invalid recording day"));
        }
        if self.overridden || self.affine.is_none() || self.day != day {
            self.affine = Some(self.parameters(day)?);
        }
        self.overridden = false;
        self.day = day;
        self.discard_turn()?;
        self.live.initialize(&mut self.ctx, &self.frontend)?;
        self.active = true;
        Ok(())
    }
    fn set_day_affine_override(&mut self, blocks: &[f32], bias: &[f32]) -> Result<()> {
        let c = self.manifest.in_channels as usize;
        let affine = if blocks.is_empty() && bias.is_empty() {
            self.parameters(self.day)?
        } else {
            if blocks.len() != 128 * c || bias.len() != c {
                return Err(invalid("Invalid physical block or native bias shape"));
            }
            Calibration::new(&self.ctx.gpu, blocks, bias, self.manifest.fp32_preprocess)?
        };
        self.affine = Some(affine);
        self.overridden = !blocks.is_empty();
        Ok(())
    }
    fn encode_chunk(
        &mut self,
        spikes: &[f32],
        count: u32,
        _is_flush: bool,
    ) -> Result<EncoderChunkResult> {
        self.encode(spikes, count, ArrivalKind::Full, None)
            .map(|(enc, _)| enc)
    }
    /// Closed-gate arrivals omit cross-KV, and with an adapter tap also
    /// omit the encoder. Wake by completing the buffered rows on the GPU.
    fn encode_chunk_gate_only(
        &mut self,
        spikes: &[f32],
        count: u32,
        _is_flush: bool,
    ) -> Result<EncoderChunkResult> {
        self.encode(spikes, count, ArrivalKind::Gate, None)
            .map(|(enc, _)| enc)
    }
    fn can_defer_gate_encode(&self) -> bool {
        true
    }
    fn finish_gate_encode(&mut self) -> Result<f64> {
        self.ctx.gpu.healthy()?;
        if !self.active {
            return Err(invalid("Reset before finishing a deferred arrival"));
        }
        if self.live.deferred == 0 {
            return Ok(0.);
        }
        let before = self.ctx.submissions;
        let mut b = self.ctx.record()?;
        self.frontend
            .finish_gate(&mut b, &mut self.whisper, &self.live)?;
        let result = b.submit();
        if result.is_ok() {
            self.live.deferred = 0;
        } else if self.ctx.submissions != before {
            // A failed wait may have already mutated the KV and residual.
            self.active = false;
            self.candidates.clear();
        }
        result
    }
    fn decode_live(
        &mut self,
        prompt: &[i32],
        beam: u32,
        budget: u32,
        final_arrival: bool,
    ) -> Result<DecodeOutput> {
        self.decode_live_with_draft(prompt, beam, budget, final_arrival, &[])
    }
    fn decode_live_with_draft(
        &mut self,
        prompt: &[i32],
        beam: u32,
        budget: u32,
        final_arrival: bool,
        draft: &[i32],
    ) -> Result<DecodeOutput> {
        self.candidates.clear();
        self.check_source()?;
        let request = self.live_request(prompt, beam, budget, final_arrival, draft);
        let capture = (self.capture && capture_width(beam)).then_some(&mut self.candidates);
        self.whisper.search(
            &mut self.ctx,
            &self.live.source,
            Search { capture, ..request },
        )
    }
    fn encode_and_decode_live(
        &mut self,
        spikes: &[f32],
        count: u32,
        is_flush: bool,
        prompt: &[i32],
        beam: u32,
        budget: u32,
        final_arrival: bool,
        draft: &[i32],
    ) -> Result<(EncoderChunkResult, DecodeOutput)> {
        if is_flush || count > QUANTUM {
            let enc = self.encode_chunk(spikes, count, is_flush)?;
            let out = self.decode_live_with_draft(prompt, beam, budget, final_arrival, draft)?;
            return Ok((enc, out));
        }
        let request = self.live_request(prompt, beam, budget, final_arrival, draft);
        self.encode(spikes, count, ArrivalKind::Full, Some(request))
    }
    fn set_capture_live_nbest(&mut self, enabled: bool) {
        self.capture = enabled;
        if !enabled {
            self.candidates.clear();
        }
    }
    fn last_live_candidates(&self) -> Vec<LiveBeamCandidate> {
        self.candidates.clone()
    }
    fn score_forced_tail(&mut self, prompt: &[i32], tail: &[i32]) -> Result<f32> {
        self.check_source()?;
        self.whisper
            .score_tail(&mut self.ctx, &self.live.source, prompt, tail)
    }
    fn revise_turn(
        &mut self,
        spikes: &[f32],
        count: u32,
        day: i32,
        beam: u32,
        budget: u32,
        draft: &[i32],
    ) -> Result<DecodeOutput> {
        let start = Instant::now();
        let (revision, gpu) = self.encode_revision(spikes, count, day)?;
        let encoded = start.elapsed().as_secs_f64() * 1000.;
        let prompt = self.whisper.prefix().to_vec();
        let mut out = self.whisper.search(
            &mut self.ctx,
            &revision.source,
            Search {
                prompt: &prompt,
                beam,
                budget,
                final_arrival: true,
                draft: if self.revision_draft { draft } else { &[] },
                capture: None,
            },
        )?;
        self.revision = Some(revision);
        out.encode_ms = encoded;
        out.gpu_ms += gpu;
        Ok(out)
    }
    fn discard_turn(&mut self) -> Result<()> {
        self.active = false;
        self.candidates.clear();
        self.live.last = 0;
        self.live.deferred = 0;
        self.revision = None;
        self.winners.clear();
        Ok(())
    }
    fn prepare_ilme_background(&mut self) -> Result<()> {
        self.ctx.gpu.healthy()?;
        if self.silence.is_some() {
            return Ok(());
        }
        let m = &self.manifest;
        let mut background =
            Stream::new(&self.ctx.gpu, m, self.mode, m.prefix_sink_bins + 64, false)?;
        let id = m
            .day_affines
            .day_ids
            .iter()
            .min()
            .copied()
            .ok_or_else(|| pack_error("Missing ILME background day"))?;
        let affine = self.parameters(id)?;
        let zeros = vec![0.; (QUANTUM * m.in_channels) as usize];
        background.initialize(&mut self.ctx, &self.frontend)?;
        for _ in 0..4 {
            self.frontend.advance(
                &mut self.ctx,
                &mut self.whisper,
                &mut background,
                Arrival {
                    samples: &zeros,
                    count: QUANTUM,
                    affine: &affine,
                    kind: ArrivalKind::Background,
                },
            )?;
        }
        self.silence = Some(background.source);
        Ok(())
    }
    fn turn_nbest(&mut self, beam: u32, max_new_tokens: u32) -> Result<Vec<TurnCandidate>> {
        self.check_source()?;
        self.whisper
            .turn(&mut self.ctx, &self.live.source, beam, max_new_tokens)
    }
    fn turn_nbest_revision(
        &mut self,
        spikes: &[f32],
        count: u32,
        day: i32,
        beam: u32,
        budget: u32,
    ) -> Result<Vec<TurnCandidate>> {
        if !matches!(beam, 8 | 16) || budget == 0 {
            return Err(invalid("Invalid Pass-2 TurnSearch beam or budget"));
        }
        let (revision, _) = self.encode_revision(spikes, count, day)?;
        let paths = self
            .whisper
            .turn(&mut self.ctx, &revision.source, beam, budget)?;
        self.revision = Some(revision);
        Ok(paths)
    }
    fn score_revision_paths(&mut self, paths: &[Vec<i32>]) -> Result<Vec<f64>> {
        self.check_source()?;
        let revision = self
            .revision
            .as_ref()
            .ok_or_else(|| invalid("Missing revision state"))?;
        self.whisper.teacher(&mut self.ctx, &revision.source, paths)
    }
    fn score_live_paths(&mut self, paths: &[Vec<i32>]) -> Result<Vec<f64>> {
        self.check_source()?;
        self.whisper
            .teacher(&mut self.ctx, &self.live.source, paths)
    }
    fn ilme_background_logprobs(&mut self, paths: &[Vec<i32>]) -> Result<Vec<f64>> {
        self.prepare_ilme_background()?;
        self.whisper
            .teacher(&mut self.ctx, self.silence.as_ref().unwrap(), paths)
    }
    fn probe_forced(&mut self, prompt: &[i32], bidirectional: bool) -> Result<ForcedLogitsResult> {
        self.check_source()?;
        let (source, hidden, n) = if bidirectional {
            let r = self
                .revision
                .as_ref()
                .ok_or_else(|| invalid("Missing revision state"))?;
            (&r.source, &r.hidden, r.source.visible)
        } else {
            (&self.live.source, &self.live.hidden, self.live.last)
        };
        let logits = self.whisper.forced(&mut self.ctx, source, prompt)?;
        let encoder_hidden = hidden.read((n * self.manifest.d_model) as usize, 0)?;
        Ok(ForcedLogitsResult {
            logits,
            encoder_hidden,
        })
    }
}

#[cfg(test)]
mod tests;
