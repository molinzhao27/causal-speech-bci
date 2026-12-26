//! Packed Whisper. SIRLOIN and FETTUCCINE share the transformer, but live
//! search, turn-end search and teacher forcing have independent histories.
use crate::{
    attention::{revision_attention, Kind, KvCache, Shape, Source, View},
    context::*,
    npz::Archive,
    search::{Beam, Classify, Live, Turn},
    teacher::Teacher,
    tokenizer::WhisperTokenizer,
    unet::layer_norm,
    weights::{embedding, Fusion, Linear, Projection, Weights},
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
impl Graph {
    fn warm(&self, ctx: &mut VkContext) -> Result<()> {
        let w = &self.weights;
        for (stack, n) in [("enc", self.model.enc), ("dec", self.model.dec)] {
            for l in 0..n {
                for (name, fusion) in [
                    ("qkv", Fusion::None),
                    ("out", Fusion::Residual),
                    ("fc1", Fusion::Gelu),
                    ("fc2", Fusion::Residual),
                    ("cross_q", Fusion::None),
                    ("cross_out", Fusion::Residual),
                ] {
                    if stack == "enc" && name.starts_with("cross") {
                        continue;
                    }
                    linear(Projection::Auto, fusion)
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
                ffn: gpu.floats(u64::from(capacity) * u64::from(self.model.ff))?,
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
    fn ffn(
        &self,
        b: &mut Batch<'_>,
        s: &Scratch,
        key: &str,
        residual: &Buffer,
        n: u32,
        order: Projection,
    ) -> Result<()> {
        let w = &self.weights;
        layer_norm(
            b,
            &w[&format!("{key}.ff_ln")],
            residual,
            &s.norm,
            n,
            false,
            0,
        )?;
        linear(order, Fusion::Gelu).run(b, &w[&format!("{key}.fc1")], &s.norm, &s.ffn, n)?;
        linear(order, Fusion::Residual).run(b, &w[&format!("{key}.fc2")], &s.ffn, residual, n)
    }
    fn decode(
        &self,
        b: &mut Batch<'_>,
        s: &Scratch,
        source: &Source,
        decoder: Decoder<'_>,
        n: u32,
        last: u32,
    ) -> Result<()> {
        if n > s.capacity || n < last || last == 0 || source.visible == 0 {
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
                (order, step.is_none() && n > 16)
            }
        };
        let project = linear(order, Fusion::None);
        let residual = linear(order, Fusion::Residual);
        for l in 0..dec {
            if slice && l > 0 && l % 2 == 0 {
                b.split()?;
            }
            let key = format!("dec.{l}");
            layer_norm(b, &w[&format!("{key}.self_ln")], &s.x, &s.norm, n, false, 0)?;
            project.run(b, &w[&format!("{key}.qkv")], &s.norm, &s.qkv, n)?;
            match decoder {
                Decoder::Tree(tree) => tree.attend(b, d, heads, &s.qkv, &s.norm)?,
                Decoder::Tokens(kv, step, _) => {
                    let view = View::prompt(n, step);
                    kv.append(b, l, &s.qkv, n, view, [d, 3 * d])?;
                    kv.attend(b, l, &s.qkv, &s.norm, n, view)?;
                }
            }
            residual.run(b, &w[&format!("{key}.out")], &s.norm, &s.x, n)?;
            layer_norm(
                b,
                &w[&format!("{key}.cross_ln")],
                &s.x,
                &s.norm,
                n,
                false,
                0,
            )?;
            project.run(b, &w[&format!("{key}.cross_q")], &s.norm, &s.qkv, n)?;
            source.kv.attend(b, l, &s.qkv, &s.norm, n, source.view())?;
            residual.run(b, &w[&format!("{key}.cross_out")], &s.norm, &s.x, n)?;
            self.ffn(b, s, &key, &s.x, n, order)?;
        }
        layer_norm(b, &w["dec.ln"], &s.x, &s.norm, last, false, n - last)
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
        for l in 0..enc {
            if live.is_none() {
                b.split()?;
            }
            let key = format!("enc.{l}");
            layer_norm(b, &w[&format!("{key}.self_ln")], x, &s.norm, n, false, 0)?;
            Linear::default().run(b, &w[&format!("{key}.qkv")], &s.norm, &s.qkv, n)?;
            if let Some((kv, first)) = live {
                let view = View {
                    reserved: first + 16,
                    ..View::stream(Kind::Encoder, first, n)
                };
                kv.append(b, l, &s.qkv, n, view, [d, 3 * d])?;
                kv.attend(b, l, &s.qkv, &s.norm, n, view)?;
            } else {
                revision_attention(b, &s.qkv, &s.norm, d, heads, n)?;
            }
            linear(Projection::Auto, Fusion::Residual).run(
                b,
                &w[&format!("{key}.out")],
                &s.norm,
                x,
                n,
            )?;
            g.ffn(b, s, &key, x, n, Projection::Auto)?;
        }
        layer_norm(b, &w["enc.ln"], x, hidden, n, false, 0)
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
            kv.append(
                b,
                l,
                &s.qkv,
                n,
                View::stream(Kind::Cross, first, n),
                [0, 2 * d],
            )?;
        }
        Ok(())
    }

    pub fn search(
        &mut self,
        ctx: &mut VkContext,
        source: &Source,
        request: Search<'_>,
    ) -> Result<DecodeOutput> {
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
        if capture.is_some() && (beam != 3 || g.model.offline) {
            return Err(invalid("Live capture requires Beam-3"));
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
            return Ok(DecodeOutput {
                token_ids: committed.to_vec(),
                token_logprobs: vec![0.; committed.len()],
                text: g.tok.text(committed)?,
                stop: Some(StopReason::Budget),
                ..Default::default()
            });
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
        let s = g.reserve(&ctx.gpu, &mut self.scratch, beam.max(rows))?;
        let kv = g.reserve_self(
            &ctx.gpu,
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
            let control = Beam::new(&ctx.gpu, limit, beam, pre, budget)?;
            slot.insert(Live::new(&ctx.gpu, control, &g.tok, &g.mask, predictions)?)
        };
        let gpu = live.beam.run(ctx, self.steps, |b, j| {
            let (count, last, step) = if j == 0 {
                (rows, predictions, None)
            } else {
                (beam, beam, Some(&live.beam))
            };
            g.decode(
                b,
                s,
                source,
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
        out.decode_ms = start.elapsed().as_secs_f64() * 1000.;
        Ok(out)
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
                    source,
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
            source,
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
        turn.beam.run(ctx, self.steps, |b, j| {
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
            g.decode(b, s, source, Decoder::Tokens(kv, step, order), n, last)?;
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
            let tree = Teacher::build(&ctx.gpu, &paths[scores.len()..], &g.tok, g.model.cache)?;
            let s = g.reserve(&ctx.gpu, &mut self.scratch, tree.count)?;
            let mut b = ctx.record()?;
            g.decode(
                &mut b,
                s,
                source,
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
