//! Packed Whisper. SIRLOIN and FETTUCCINE share the transformer, but live
//! search, turn-end search and teacher forcing have independent histories.
use crate::{
    attention::{revision_attention, Kind, KvCache, Shape, Source, View},
    context::*,
    npz::Archive,
    search::{capture_width, Beam, Classify, Live, Turn},
    teacher::Teacher,
    tokenizer::WhisperTokenizer,
    unet::layer_norm,
    weights::{embedding, Activation, Fusion, Linear, Projection, Tensor, Weights},
    *,
};
use half::f16;
use std::{sync::Arc, time::Instant};

#[derive(Clone, Copy)]
pub(crate) struct Model {
    pub d: u32,
    pub heads: u32,
    pub enc: u32,
    pub dec: u32,
    pub ff: u32,
    pub cache: u32,
    pub bits: u32,
    pub offline: bool,
}
struct Graph {
    model: Model,
    fused_norm: bool,
    half_ffn: bool,
    weights: Weights,
    tok: WhisperTokenizer,
    positions: Buffer,
    mask: Buffer,
    ids: Buffer,
    targets: Buffer,
}
struct Scratch {
    capacity: u32,
    x: Buffer,
    norm: Buffer,
    qkv: Buffer,
    ffn: Buffer,
}
pub(crate) struct Whisper {
    graph: Graph,
    scratch: Option<Scratch>,
    steps: u32,
    live: [Option<Live>; 16],
    tail: Option<Live>,
    turns: [Option<Turn>; 2],
    live_self: Option<KvCache>,
    turn_self: Option<KvCache>,
}
#[derive(Clone, Copy)]
enum Decoder<'a> {
    Tokens(&'a KvCache, Option<&'a Beam>, Projection),
    Tree(&'a Teacher),
}
pub(crate) struct Search<'a> {
    pub prompt: &'a [i32],
    pub beam: u32,
    pub budget: u32,
    pub final_arrival: bool,
    pub draft: &'a [i32],
    pub capture: Option<&'a mut Vec<LiveBeamCandidate>>,
}
fn linear(order: Projection, fusion: Fusion) -> Linear {
    Linear {
        order,
        fusion,
        ..Default::default()
    }
}
/// Once attention has consumed QKV, the same storage holds the biased
/// projection delta. The next norm updates the FP32 residual in place.
struct Block<'a> {
    graph: &'a Graph,
    s: &'a Scratch,
    x: &'a Buffer,
    n: u32,
    residual_offset: u32,
    order: Projection,
}
impl Block<'_> {
    fn add_norm(
        &self,
        b: &mut Batch<'_>,
        (input, mut project): (&Buffer, Linear),
        weight: &Tensor,
        norm: &Tensor,
        output: &Buffer,
        last: u32,
    ) -> Result<()> {
        let first = self.n - last;
        if !self.graph.fused_norm {
            project.fusion = Fusion::Residual;
            project.run(b, weight, input, self.x, self.n)?;
            return layer_norm(b, norm, self.x, output, last, false, first);
        }
        project.run(b, weight, input, &self.s.qkv, self.n)?;
        // The last decoder layer needs only the prediction rows. Earlier
        // rows have no remaining readers once self-attention appended KV.
        b.dispatch(
            k("sirloin_frontend", 6),
            bind![&self.s.qkv, norm.single(), None, output, self.x],
            &[
                norm.spec.cols,
                0,
                first * norm.spec.cols,
                0,
                self.residual_offset,
            ],
            [last, 1, 1],
        )
    }
    fn attention_output(
        &self,
        b: &mut Batch<'_>,
        key: &str,
        projection: &str,
        next: &str,
    ) -> Result<()> {
        let w = &self.graph.weights;
        let input = Linear {
            order: self.order,
            x_offset: if projection == "out" {
                self.residual_offset
            } else {
                0
            },
            ..Default::default()
        };
        self.add_norm(
            b,
            (&self.s.norm, input),
            &w[&format!("{key}.{projection}")],
            &w[&format!("{key}.{next}")],
            &self.s.norm,
            self.n,
        )
    }
    fn ffn(
        &self,
        b: &mut Batch<'_>,
        key: &str,
        next: &str,
        output: &Buffer,
        last: u32,
    ) -> Result<()> {
        let w = &self.graph.weights;
        Linear {
            activation: self.graph.activation("fc1"),
            ..linear(self.order, Fusion::Gelu)
        }
        .run(
            b,
            &w[&format!("{key}.fc1")],
            &self.s.norm,
            &self.s.ffn,
            self.n,
        )?;
        let fc2 = Linear {
            activation: self.graph.activation("fc2"),
            order: self.order,
            ..Default::default()
        };
        self.add_norm(
            b,
            (&self.s.ffn, fc2),
            &w[&format!("{key}.fc2")],
            &w[next],
            output,
            last,
        )
    }
}

impl Graph {
    fn activation(&self, name: &str) -> Activation {
        match (self.half_ffn, name) {
            (true, "fc1") => Activation::HalfOutput,
            (true, "fc2") => Activation::HalfInput,
            _ => Activation::Fp32,
        }
    }
    fn warm(&self, ctx: &mut VkContext) -> Result<()> {
        let w = &self.weights;
        let residual = if self.fused_norm {
            ctx.prewarm(k("sirloin_frontend", 6))?;
            Fusion::None
        } else {
            Fusion::Residual
        };
        for (stack, n) in [("enc", self.model.enc), ("dec", self.model.dec)] {
            for l in 0..n {
                for (name, fusion) in [
                    ("qkv", Fusion::None),
                    ("out", residual),
                    ("fc1", Fusion::Gelu),
                    ("fc2", residual),
                    ("cross_q", Fusion::None),
                    ("cross_out", residual),
                ] {
                    if stack == "enc" && name.starts_with("cross") {
                        continue;
                    }
                    Linear {
                        activation: self.activation(name),
                        ..linear(Projection::Auto, fusion)
                    }
                    .warm(ctx, &w[&format!("{stack}.{l}.{name}")])?;
                }
            }
        }
        Linear::default().warm(ctx, &w["cross_kv"])?;
        let vocab = &w["vocab"];
        let bits = vocab.spec.bits;
        ctx.prewarm(k("sirloin_frontend", 3))?;
        for precision in [self.model.bits, 32] {
            for op in [0, 1, 3, 4] {
                ctx.prewarm(k("sirloin_attention", op).bits(precision))?;
            }
        }
        ctx.prewarm(k("gemv_gemm", 2).bits(bits))?;
        linear(Projection::Vocabulary, Fusion::None).warm(ctx, vocab)?;
        ctx.prewarm(
            k("sirloin_classifier", 0)
                .bits(bits)
                .fusion(if self.model.offline { 0 } else { 3 }),
        )?;
        for op in 2..=3 {
            ctx.prewarm(k("sirloin_classifier", op))?;
        }
        if !self.model.offline {
            linear(Projection::Vocabulary, Fusion::RoundLogits).warm(ctx, vocab)?;
            ctx.prewarm(k("sirloin_classifier", 4))?;
            for op in 0..=6 {
                ctx.prewarm(k("turn_search", op).bits(if op == 3 || op == 5 { bits } else { 16 }))?;
            }
        }
        Ok(())
    }
    fn reserve<'a>(
        &self,
        gpu: &Arc<Device>,
        slot: &'a mut Option<Scratch>,
        n: u32,
    ) -> Result<&'a Scratch> {
        if !slot.as_ref().is_some_and(|s| s.capacity >= n) {
            let capacity = n.max(self.model.cache.min(128)).next_multiple_of(16);
            let words = u64::from(capacity) * u64::from(self.model.d);
            *slot = Some(Scratch {
                capacity,
                x: gpu.floats(words)?,
                norm: gpu.floats(words)?,
                qkv: gpu.floats(3 * words)?,
                ffn: gpu.allocate(
                    u64::from(capacity)
                        * u64::from(self.model.ff)
                        * if self.half_ffn { 2 } else { 4 },
                    Memory::Device,
                )?,
            });
        }
        Ok(slot.as_ref().unwrap())
    }
    fn reserve_self<'a>(
        &self,
        gpu: &Arc<Device>,
        slot: &'a mut Option<KvCache>,
        n: u32,
        width: u32,
        bits: u32,
    ) -> Result<&'a KvCache> {
        let (rows, slots, prior_bits) = slot.as_ref().map_or((0, 0, 0), |kv| {
            (kv.shape.capacity, kv.shape.slots, kv.shape.bits)
        });
        if rows < n || slots < width || bits != prior_bits {
            let minimum = if width <= 3 && bits == self.model.bits {
                128
            } else {
                0
            };
            let capacity = n
                .max(rows)
                .max(minimum)
                .next_multiple_of(16)
                .min(self.model.cache);
            let shape = Shape {
                d: self.model.d,
                heads: self.model.heads,
                layers: self.model.dec,
                capacity,
                slots: slots.max(width),
                sink: 0,
                bits,
            };
            *slot = Some(KvCache::new(gpu, shape)?);
        }
        Ok(slot.as_ref().unwrap())
    }
    fn check(&self, ids: &[i32]) -> Result<()> {
        if ids.is_empty()
            || ids.len() > self.model.cache as usize
            || ids.iter().any(|&id| id as usize >= self.tok.mask.len())
        {
            return Err(invalid("Invalid Whisper input token or context length"));
        }
        Ok(())
    }
    fn decode(
        &self,
        b: &mut Batch<'_>,
        s: &Scratch,
        (cross, view): (&KvCache, View<'_>),
        decoder: Decoder<'_>,
        n: u32,
        last: u32,
    ) -> Result<()> {
        if n > s.capacity || n < last || last == 0 || view.visible == 0 {
            return Err(invalid("Invalid decoder rows or source"));
        }
        let Model { d, heads, dec, .. } = self.model;
        let w = &self.weights;
        // A proposed draft must not alter the summation order of the prompt.
        let (order, slice) = match decoder {
            Decoder::Tree(tree) => {
                tree.embed(b, &w["vocab"], &self.positions, &s.x)?;
                (Projection::Auto, true)
            }
            Decoder::Tokens(_, step, order) => {
                embedding(
                    b,
                    &w["vocab"],
                    &self.ids,
                    &self.positions,
                    &s.x,
                    n,
                    step.map(|t| &t.control),
                )?;
                // Keep the entire live prefill (up to 16 predictions) with
                // its arrival, even for long committed prompts. Large forced
                // and offline passes may still yield between layers.
                (
                    order,
                    step.is_none() && n > 16 && (self.model.offline || last > 16),
                )
            }
        };
        let project = linear(order, Fusion::None);
        layer_norm(b, &w["dec.0.self_ln"], &s.x, &s.norm, n, false, 0)?;
        for l in 0..dec {
            if slice && l > 0 && l % 2 == 0 {
                b.split()?;
            }
            let key = format!("dec.{l}");
            project.run(b, &w[&format!("{key}.qkv")], &s.norm, &s.qkv, n)?;
            match decoder {
                Decoder::Tree(tree) => tree.attend(b, d, heads, &s.qkv, &s.norm)?,
                Decoder::Tokens(kv, step, _) => {
                    let view = View::prompt(n, step);
                    kv.append(b, l, &s.qkv, n, view, [d, 3 * d])?;
                    kv.attend(b, l, &s.qkv, &s.norm, n, view)?;
                }
            }
            // After the last self-KV append the prompt-only rows are dead.
            // Compact the fused norm's output for cross-attention and FFN,
            // keeping the residual at its original offset. Warp projections
            // preserve the per-row reduction order at every batch size.
            let active = if self.fused_norm && l + 1 == dec && order == Projection::Warp {
                last
            } else {
                n
            };
            let block = Block {
                graph: self,
                s,
                x: &s.x,
                n: active,
                residual_offset: (n - active) * d,
                order,
            };
            block.attention_output(b, &key, "out", "cross_ln")?;
            project.run(b, &w[&format!("{key}.cross_q")], &s.norm, &s.qkv, active)?;
            cross.attend(b, l, &s.qkv, &s.norm, active, view)?;
            block.attention_output(b, &key, "cross_out", "ff_ln")?;
            if l + 1 == dec {
                block.ffn(b, &key, "dec.ln", &s.norm, last)?;
            } else {
                block.ffn(b, &key, &format!("dec.{}.self_ln", l + 1), &s.norm, n)?;
            }
        }
        Ok(())
    }
}

impl Whisper {
    pub fn new(
        ctx: &mut VkContext,
        weights: Weights,
        tok: WhisperTokenizer,
        archive: &Archive,
        model: Model,
        steps: u32,
    ) -> Result<Self> {
        let Model {
            d,
            heads,
            cache,
            offline,
            ..
        } = model;
        if heads == 0 || d % heads != 0 || d / heads > 256 || tok.prefix.len() >= cache as usize {
            return Err(pack_error(
                "Unsupported Whisper head width or prefix length",
            ));
        }
        let mut positions = archive["dec_embed_positions"].floats()?;
        if !offline {
            for v in &mut positions {
                *v = f16::from_f32(*v).to_f32();
            }
        }
        let gpu = &ctx.gpu;
        let graph = Graph {
            model,
            fused_norm: d % 4 == 0,
            half_ffn: ctx.features().fp16_activations,
            weights,
            positions: gpu.upload(&positions)?,
            mask: gpu.upload(&tok.mask)?,
            ids: gpu.host(cache)?,
            targets: gpu.host(cache + 1)?,
            tok,
        };
        graph.warm(ctx)?;
        Ok(Self {
            graph,
            scratch: None,
            steps,
            live: std::array::from_fn(|_| None),
            turns: [None, None],
            tail: None,
            live_self: None,
            turn_self: None,
        })
    }
    #[cfg(test)]
    pub fn set_fused_norm(&mut self, enabled: bool) {
        self.graph.fused_norm = enabled && self.graph.model.d % 4 == 0;
    }
    #[cfg(test)]
    pub fn force_fp32_scratch(&mut self) {
        self.graph.half_ffn = false;
        self.scratch = None;
    }
    #[cfg(test)]
    pub fn ffn_bytes(&self) -> u64 {
        self.scratch.as_ref().unwrap().ffn.size()
    }
    pub fn weights(&self) -> &Weights {
        &self.graph.weights
    }
    pub fn prefix(&self) -> &[i32] {
        &self.graph.tok.prefix
    }
    pub fn encode(
        &mut self,
        b: &mut Batch<'_>,
        x: &Buffer,
        hidden: &Buffer,
        n: u32,
        live: Option<(&KvCache, u32)>,
    ) -> Result<()> {
        let g = &self.graph;
        let Model { d, heads, enc, .. } = g.model;
        let s = g.reserve(b.gpu(), &mut self.scratch, n)?;
        let w = &g.weights;
        let block = Block {
            graph: g,
            s,
            x,
            n,
            residual_offset: 0,
            order: Projection::Auto,
        };
        for l in 0..enc {
            if live.is_none() {
                b.split()?;
            }
            let key = format!("enc.{l}");
            if l == 0 {
                layer_norm(b, &w["enc.0.self_ln"], x, &s.norm, n, false, 0)?;
            }
            Linear::default().run(b, &w[&format!("{key}.qkv")], &s.norm, &s.qkv, n)?;
            if let Some((kv, first)) = live {
                kv.causal(b, l, &s.qkv, &s.norm, n, first)?;
            } else {
                revision_attention(b, &s.qkv, &s.norm, d, heads, n)?;
            }
            block.attention_output(b, &key, "out", "ff_ln")?;
            if l + 1 == enc {
                block.ffn(b, &key, "enc.ln", hidden, n)?;
            } else {
                block.ffn(b, &key, &format!("enc.{}.self_ln", l + 1), &s.norm, n)?;
            }
        }
        Ok(())
    }
    pub fn project_cross(
        &mut self,
        b: &mut Batch<'_>,
        kv: &KvCache,
        hidden: &Buffer,
        n: u32,
        first: u32,
        sliced: bool,
    ) -> Result<()> {
        let g = &self.graph;
        let s = g.reserve(b.gpu(), &mut self.scratch, n)?;
        let d = g.model.d;
        for l in 0..g.model.dec {
            if sliced && l % 2 == 0 {
                b.split()?;
            }
            Linear {
                first: l * 2 * d,
                rows: 2 * d,
                ..Default::default()
            }
            .run(b, &g.weights["cross_kv"], hidden, &s.qkv, n)?;
            // A deferred block can span a short ring more than once.
            // Keep the writes to any physical slot strictly ordered.
            let span = if first == 0 {
                n
            } else {
                kv.shape.capacity - kv.shape.sink
            };
            for row in (0..n).step_by(span as usize) {
                let len = (n - row).min(span);
                kv.append(
                    b,
                    l,
                    &s.qkv,
                    len,
                    View::stream(Kind::Cross, first + row, len),
                    [row * 2 * d, 2 * d],
                )?;
            }
        }
        Ok(())
    }

    pub fn search(
        &mut self,
        ctx: &mut VkContext,
        source: &Source,
        request: Search<'_>,
    ) -> Result<DecodeOutput> {
        self.search_batch(ctx.record()?, source, 0, request)
            .map(|(_, out)| out)
    }
    /// Append search to a recorded arrival. Visibility is prospective until
    /// the caller publishes the stream after successful CTC and path reads.
    pub fn search_batch(
        &mut self,
        mut batch: Batch<'_>,
        source: &Source,
        pending: u32,
        request: Search<'_>,
    ) -> Result<(f64, DecodeOutput)> {
        let start = Instant::now();
        let Search {
            prompt,
            beam,
            budget,
            final_arrival,
            draft,
            capture,
        } = request;
        let g = &self.graph;
        if capture.is_some() && (!capture_width(beam) || g.model.offline) {
            return Err(invalid("Live capture requires Beam-3, 5 or 8"));
        }
        g.check(prompt)?;
        let committed = prompt
            .strip_prefix(g.tok.prefix.as_slice())
            .ok_or_else(|| invalid("Invalid Whisper prefix"))?;
        if !(1..=16).contains(&beam) {
            return Err(invalid("Invalid Whisper beam"));
        }
        let pre = prompt.len() as u32;
        let limit = g.model.cache + u32::from(g.model.offline);
        let budget = budget.min(limit - pre);
        if budget == 0 {
            let out = DecodeOutput {
                token_ids: committed.to_vec(),
                token_logprobs: vec![0.; committed.len()],
                text: g.tok.text(committed)?,
                stop: Some(StopReason::Budget),
                ..Default::default()
            };
            // An exhausted prompt still consumes its arrival.
            return Ok((if pending == 0 { 0. } else { batch.submit()? }, out));
        }
        let proposal = if beam == 1 && !g.model.offline {
            &draft[..draft.len().min(15).min(budget as usize - 1)]
        } else {
            &[]
        };
        if !proposal.is_empty() {
            g.check(proposal)?;
        }
        let rows = pre + proposal.len() as u32;
        let predictions = proposal.len() as u32 + 1;
        let gpu = batch.gpu();
        let s = g.reserve(gpu, &mut self.scratch, beam.max(rows))?;
        let kv = g.reserve_self(
            gpu,
            &mut self.live_self,
            pre + budget - 1,
            beam,
            g.model.bits,
        )?;
        g.ids.write(prompt, 0)?;
        g.ids.write(proposal, prompt.len())?;
        let slot = &mut self.live[beam as usize - 1];
        let live = if let Some(t) = slot.as_mut().filter(|t| t.capacity >= predictions) {
            t.beam.restart(budget, pre)?;
            t
        } else {
            let control = Beam::new(gpu, limit, beam, pre, budget)?;
            slot.insert(Live::new(gpu, control, &g.tok, &g.mask, predictions)?)
        };
        if pending != 0 {
            batch.mark_encode_end();
        }
        let cross = source.view(pending);
        let (encode_gpu, gpu) = live.beam.run(batch, self.steps, |b, j| {
            let (count, last, step) = if j == 0 {
                (rows, predictions, None)
            } else {
                (beam, beam, Some(&live.beam))
            };
            g.decode(
                b,
                s,
                cross,
                Decoder::Tokens(kv, step, Projection::Warp),
                count,
                last,
            )?;
            live.classify(
                b,
                &g.weights["vocab"],
                &s.norm,
                last,
                Classify {
                    first: j == 0 && committed.is_empty(),
                    final_arrival,
                    ..Default::default()
                },
            )?;
            live.advance(
                b,
                (j == 0 && !proposal.is_empty()).then_some((&g.ids, predictions)),
                capture.is_some(),
            )
        })?;
        let mut out = live.result(committed)?;
        out.text = g.tok.text(&out.token_ids)?;
        if let Some(capture) = capture {
            let mut terminals = live.candidates(committed)?;
            for candidate in &mut terminals {
                candidate.hypothesis.text = g.tok.text(&candidate.hypothesis.token_ids)?;
            }
            *capture = terminals;
        }
        out.gpu_ms = gpu;
        out.decode_ms = (start.elapsed().as_secs_f64() * 1000. - encode_gpu).max(0.);
        Ok((encode_gpu, out))
    }
    pub fn forced(
        &mut self,
        ctx: &mut VkContext,
        source: &Source,
        prompt: &[i32],
    ) -> Result<Vec<f32>> {
        let g = &self.graph;
        g.check(prompt)?;
        let n = prompt.len() as u32;
        let s = g.reserve(&ctx.gpu, &mut self.scratch, n)?;
        let kv = g.reserve_self(&ctx.gpu, &mut self.live_self, n, 1, g.model.bits)?;
        g.ids.write(prompt, 0)?;
        let vocab = &g.weights["vocab"];
        let width = vocab.spec.rows;
        let band = n
            .min(16)
            .min((ctx.gpu.caps.max_storage_buffer_range / (4 * u64::from(width))) as u32);
        if band == 0 {
            return Err(backend("Vocabulary row exceeds Vulkan storage range"));
        }
        let output = ctx.gpu.host(band * width)?;
        let mut logits = Vec::with_capacity(n as usize * width as usize);
        for j in (0..n).step_by(band as usize) {
            let mut b = ctx.record()?;
            if j == 0 {
                g.decode(
                    &mut b,
                    s,
                    source.view(0),
                    Decoder::Tokens(kv, None, Projection::Warp),
                    n,
                    n,
                )?;
            }
            let count = (n - j).min(band);
            let fusion = if g.model.offline {
                Fusion::None
            } else {
                Fusion::RoundLogits
            };
            Linear {
                x_offset: j * g.model.d,
                ..linear(Projection::Vocabulary, fusion)
            }
            .run(&mut b, vocab, &s.norm, &output, count)?;
            b.submit()?;
            logits.extend(output.read::<f32>((count * width) as usize, 0)?);
        }
        if logits.iter().any(|x| !x.is_finite()) {
            return Err(backend("Nonfinite forced logits"));
        }
        Ok(logits)
    }
    pub fn score_tail(
        &mut self,
        ctx: &mut VkContext,
        source: &Source,
        prompt: &[i32],
        tail: &[i32],
    ) -> Result<f32> {
        let g = &self.graph;
        g.check(prompt)?;
        if g.model.offline || tail.len() > g.model.cache as usize - prompt.len() {
            return Err(invalid("Invalid forced tail"));
        }
        if !tail.is_empty() {
            g.check(tail)?;
        }
        let n = (prompt.len() + tail.len()) as u32;
        let count = tail.len() as u32 + 1;
        let s = g.reserve(&ctx.gpu, &mut self.scratch, n)?;
        let kv = g.reserve_self(&ctx.gpu, &mut self.live_self, n, 1, g.model.bits)?;
        g.ids.write(prompt, 0)?;
        g.ids.write(tail, prompt.len())?;
        g.targets.write(tail, 0)?;
        g.targets.write(&[g.tok.wait], tail.len())?;
        if self.tail.is_none() {
            let cache = g.model.cache + 1;
            let beam = Beam::new(&ctx.gpu, cache, 1, prompt.len() as u32, 1)?;
            self.tail = Some(Live::new(&ctx.gpu, beam, &g.tok, &g.mask, cache)?);
        }
        let scorer = self.tail.as_ref().unwrap();
        let mut b = ctx.record()?;
        g.decode(
            &mut b,
            s,
            source.view(0),
            Decoder::Tokens(kv, None, Projection::Warp),
            n,
            count,
        )?;
        for start in (0..count).step_by(16) {
            if start > 0 {
                b.split()?;
            }
            scorer.classify(
                &mut b,
                &g.weights["vocab"],
                &s.norm,
                (count - start).min(16),
                Classify {
                    start,
                    targets: Some(&g.targets),
                    ..Default::default()
                },
            )?;
        }
        b.submit()?;
        scorer.forced_average(count)
    }
    pub fn turn(
        &mut self,
        ctx: &mut VkContext,
        source: &Source,
        beam: u32,
        budget: u32,
    ) -> Result<Vec<TurnCandidate>> {
        let g = &self.graph;
        let pre = g.tok.prefix.len() as u32;
        let budget = budget.min(48).min(g.model.cache - pre);
        if !matches!(beam, 8 | 16) || budget == 0 {
            return Err(invalid("Invalid TurnSearch beam or budget"));
        }
        let slot = &mut self.turns[usize::from(beam == 16)];
        let turn = if let Some(t) = slot {
            t.restart(budget)?;
            t
        } else {
            let control = Beam::new(&ctx.gpu, g.model.cache, beam, pre, budget)?;
            slot.insert(Turn::new(&ctx.gpu, control, &g.tok, &g.mask)?)
        };
        let s = g.reserve(&ctx.gpu, &mut self.scratch, beam.max(pre))?;
        // Keep the FP32 TurnSearch ancestry entirely separate from the
        // (possibly quantized) live prompt, including for beam 16.
        let kv = g.reserve_self(&ctx.gpu, &mut self.turn_self, pre + budget - 1, beam, 32)?;
        g.ids.write(&g.tok.prefix, 0)?;
        turn.beam.run(ctx.record()?, self.steps, |b, j| {
            let (n, last, step) = if j == 0 {
                (pre, 1, None)
            } else {
                (beam, beam, Some(&turn.beam))
            };
            // Only FP32 TurnSearch steps use the small tile at beam 8/16.
            let order = if j == 0 {
                Projection::Warp
            } else {
                Projection::Auto
            };
            g.decode(
                b,
                s,
                source.view(0),
                Decoder::Tokens(kv, step, order),
                n,
                last,
            )?;
            linear(Projection::Vocabulary, Fusion::None).run(
                b,
                &g.weights["vocab"],
                &s.norm,
                &turn.logits,
                last,
            )?;
            turn.advance(b, last)
        })?;
        turn.finished(&g.tok)
    }
    pub fn teacher(
        &mut self,
        ctx: &mut VkContext,
        source: &Source,
        paths: &[Vec<i32>],
    ) -> Result<Vec<f64>> {
        let g = &self.graph;
        let mut scores = Vec::with_capacity(paths.len());
        while scores.len() < paths.len() {
            // A two-source Beam-16 union can have 32 distinct paths. Each
            // teacher dispatch has just 16 outgoing slots per trie node.
            let end = (scores.len() + 16).min(paths.len());
            let tree = Teacher::build(&ctx.gpu, &paths[scores.len()..end], &g.tok, g.model.cache)?;
            let s = g.reserve(&ctx.gpu, &mut self.scratch, tree.count)?;
            let mut b = ctx.record()?;
            g.decode(
                &mut b,
                s,
                source.view(0),
                Decoder::Tree(&tree),
                tree.count,
                tree.count,
            )?;
            b.split()?;
            tree.project(&mut b, &g.weights["vocab"], &s.norm, &g.mask, g.tok.eos)?;
            b.submit()?;
            scores.extend(tree.results()?);
        }
        Ok(scores)
    }
}
