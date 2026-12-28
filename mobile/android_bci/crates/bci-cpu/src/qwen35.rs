//! Qwen3.5 Base rescoring. The trie contains input prefixes. A candidate's
//! score is the sum of log-probabilities on its requested outgoing edges.
use crate::kernels::{dot, half, Matrix, Tensor, Weights};
use crate::tokenizer::QwenTokenizer;
use crate::{
    invalid, pack, pool, probe_cpu_capabilities, BackendCapabilities, PackSource, Qwen35Backend,
    Qwen35Format, Qwen35IncrementalRun, Qwen35IncrementalSession, Qwen35Manifest, Result,
    RuntimeConfig,
};
use bci_types::incremental::QWEN_MEMO_LIMIT;
use std::collections::HashMap;
use std::sync::Arc;

type Sequence = (Vec<i32>, usize);

fn tokenize(
    tokenizer: &QwenTokenizer,
    candidates: &[String],
    format: Qwen35Format,
    suffix: bool,
) -> Result<Vec<Sequence>> {
    if candidates.len() > 64 {
        return Err(invalid("Too many Qwen candidates"));
    }
    candidates
        .iter()
        .map(|text| {
            if text.len() > 4096 {
                return Err(invalid("Overlong Qwen candidate"));
            }
            let (ids, start) = tokenizer.sequence(text, format, suffix);
            if start == 0 || start > ids.len() || ids.len() > 257 {
                return Err(invalid("Invalid or overlong Qwen turn"));
            }
            Ok((ids, start))
        })
        .collect()
}

struct Edge {
    token: usize,
    index: usize,
}

struct Node {
    token: usize,
    parent: Option<usize>,
    depth: usize,
    outgoing: Vec<Edge>,
}

#[derive(Default)]
struct Trie {
    nodes: Vec<Node>,
    boundary: Vec<Edge>,
    gather: Vec<usize>,
    paths: Vec<Vec<usize>>,
    edges: usize,
    prefix: usize,
    advance: usize,
}

impl Trie {
    fn outgoing(&self, row: usize) -> &[Edge] {
        if row == self.nodes.len() {
            &self.boundary
        } else {
            &self.nodes[row].outgoing
        }
    }

    fn target(&mut self, parent: Option<usize>, token: i32) -> usize {
        let out = match parent {
            Some(i) => &mut self.nodes[i].outgoing,
            None => &mut self.boundary,
        };
        let token = token as usize;
        if let Some(e) = out.iter().find(|e| e.token == token) {
            return e.index;
        }
        let index = self.edges;
        self.edges += 1;
        out.push(Edge { token, index });
        index
    }

    fn new(
        sequences: &[Sequence],
        share: bool,
        prefix: usize,
        advance: usize,
        prefill: bool,
    ) -> Result<Self> {
        let mut trie = Self {
            prefix,
            advance,
            ..Default::default()
        };
        let mut index = HashMap::new();
        for (ids, start) in sequences {
            let mut path = Vec::with_capacity(ids.len().saturating_sub(prefix.max(*start)));
            if (*start < ids.len() || prefill) && ids.len() > prefix {
                // Even a suffix-only query can have an outgoing edge from
                // the last cached residual, after all ordinary gather rows.
                if prefix >= *start {
                    path.push(trie.target(None, ids[prefix]));
                }
                let mut parent = None;
                let end = ids.len() - usize::from(!prefill);
                for depth in prefix..end {
                    let key = (parent, ids[depth]);
                    let node = if let Some(&found) = index.get(&key) {
                        found
                    } else {
                        let at = trie.nodes.len();
                        if at >= 4096 {
                            return Err(invalid("Qwen turn exceeds node budget"));
                        }
                        trie.nodes.push(Node {
                            token: ids[depth] as usize,
                            parent,
                            depth,
                            outgoing: Vec::new(),
                        });
                        if share {
                            index.insert(key, at);
                        }
                        at
                    };
                    parent = Some(node);
                    if depth + 1 >= *start && depth + 1 < ids.len() {
                        path.push(trie.target(parent, ids[depth + 1]));
                    }
                }
            }
            trie.paths.push(path);
        }
        if advance > trie.nodes.len() || prefix + advance > 256 {
            return Err(invalid("Invalid Qwen prefix advance"));
        }
        for (i, node) in trie.nodes.iter().enumerate() {
            if !node.outgoing.is_empty() {
                trie.gather.push(i);
            }
        }
        if !trie.boundary.is_empty() {
            trie.gather.push(trie.nodes.len());
        }
        Ok(trie)
    }

    fn ancestors(&self, i: usize) -> impl Iterator<Item = usize> + '_ {
        std::iter::successors(Some(i), |&row| self.nodes[row].parent)
    }
}

#[derive(Default)]
struct LayerCache {
    conv: Vec<f32>,
    kv: Vec<f32>,
    factors: Vec<f32>,
}

// An uneven advance (e.g. 190 to 201 tokens) must not double the
// allocation beyond the maximum length of a turn.
fn grow(rows: &mut Vec<f32>, n: usize, stride: usize) {
    let size = n * stride;
    if size > rows.capacity() {
        let capacity = (256 * stride).min(size.max(2 * rows.capacity()));
        rows.reserve_exact(capacity - rows.len());
    }
    rows.resize(size, 0.);
}

struct Cache {
    layers: Vec<LayerCache>,
    last_residual: Vec<f32>,
}

impl Cache {
    fn new(m: &Qwen35Manifest) -> Self {
        let layers = m
            .layer_types
            .iter()
            .map(|kind| {
                if kind == "linear_attention" {
                    LayerCache {
                        conv: vec![0.; 3 * m.linear_qkv_dim() as usize],
                        ..Default::default()
                    }
                } else {
                    LayerCache {
                        kv: vec![0.; 64 * (2 * m.num_key_value_heads() * m.head_dim()) as usize],
                        ..Default::default()
                    }
                }
            })
            .collect();
        Self {
            layers,
            last_residual: vec![0.; m.hidden as usize],
        }
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}
#[inline]
fn inv_rms(x: &[f32]) -> f32 {
    1.0 / (dot(x, x) / x.len() as f32 + 1e-6).sqrt()
}

// The exporter folds 1 + weight into all RMS scales except the DeltaNet
// output gate. Both schema versions use these same on-disk conventions.
fn norm(x: &Tensor, scale: &[f32], gather: &[usize]) -> Tensor {
    let mut out = Tensor::new(
        if gather.is_empty() {
            x.rows
        } else {
            gather.len()
        },
        x.cols,
    );
    for (i, row) in out.data.chunks_exact_mut(x.cols).enumerate() {
        let src = x.row(gather.get(i).copied().unwrap_or(i));
        let inv = inv_rms(src);
        for j in 0..x.cols {
            row[j] = half(src[j] * inv * scale[j]);
        }
    }
    out
}

const DELTA: usize = 128;
const GQA: usize = 256;
const QUERY_SCALE: f32 = 0.088_388_346; // 1/sqrt(128)

#[derive(Clone, Copy)]
struct DeltaShape {
    keys: usize,
    values: usize,
}

impl DeltaShape {
    fn qkv(self) -> usize {
        (2 * self.keys + self.values) * DELTA
    }

    // Only K,V,decay,beta are kept for committed nodes. Queries are
    // transient and both Q and K are shared by adjacent value heads.
    fn cached_stride(self) -> usize {
        (self.keys + self.values) * DELTA + 2 * self.values
    }
}

/// Multiply q through each ancestor's rank-one transition in reverse.
/// This computes q^T S_i without copying recurrent 128x128 matrices at
/// a branch. Ancestor keys and values stay immutable for sibling paths.
fn reverse_delta_head(
    shape: DeltaShape,
    trie: &Trie,
    factors: &Tensor,
    prefix: &[f32],
    i: usize,
    h: usize,
    y: &mut [f32],
) {
    // The larger models repeat_interleave each normalized Q/K head twice
    // after the convolution. Index it directly without expanding either row.
    let at = h / (shape.values / shape.keys) * DELTA;
    let width = shape.keys * DELTA;
    let value = width + h * DELTA;
    let params = width + shape.values * DELTA;
    let mut q = [0.0; DELTA];
    q.copy_from_slice(&factors.row(i)[at..at + DELTA]);
    let rows = trie
        .ancestors(i)
        .map(|p| &factors.row(p)[width..])
        .chain(prefix.rchunks_exact(shape.cached_stride()));
    for row in rows {
        let k = &row[at..at + DELTA];
        let v = &row[value..value + DELTA];
        let decay = row[params + h];
        let c = row[params + shape.values + h] * dot(&q, k);
        crate::kernels::axpy(c, v, y);
        for j in 0..DELTA {
            q[j] = decay * (-c).mul_add(k[j], q[j]);
        }
    }
}

fn delta(
    shape: DeltaShape,
    trie: &Trie,
    w: &Weights,
    key: &str,
    x: &Tensor,
    mixed: &Tensor,
    cache: Option<&mut LayerCache>,
) -> Tensor {
    let history = cache.as_ref().map_or(&[][..], |c| c.conv.as_slice());
    let conv = w.raw(&format!("{key}conv"));
    let gate = w.raw(&format!("{key}gate"));
    let ab = w.linear(&format!("{key}ab"), x);
    let qkv_width = shape.qkv();
    let key_width = shape.keys * DELTA;
    let stride = qkv_width + 2 * shape.values;
    let mut factors = Tensor::new(x.rows, stride);
    pool::chunks(&mut factors.data, 4 * stride, |first, part| {
        for (j, row) in part.chunks_mut(stride).enumerate() {
            let i = first / stride + j;
            let (qkv, params) = row.split_at_mut(qkv_width);
            let sources = trie
                .ancestors(i)
                .map(|row| mixed.row(row))
                .chain(history.rchunks_exact(qkv_width).take(trie.prefix));
            for (tap, src) in (0..4).rev().zip(sources) {
                let filter = &conv[tap * qkv_width..];
                for k in 0..qkv_width {
                    qkv[k] = src[k].mul_add(filter[k], qkv[k]);
                }
            }
            for v in &mut *qkv {
                *v = silu(*v);
            }
            for h in 0..shape.keys {
                let (q, kv) = qkv.split_at_mut(key_width);
                let q = &mut q[h * DELTA..(h + 1) * DELTA];
                let k = &mut kv[h * DELTA..(h + 1) * DELTA];
                let qs = QUERY_SCALE / (dot(q, q) + 1e-6).sqrt();
                let ks = 1.0 / (dot(k, k) + 1e-6).sqrt();
                for v in q {
                    *v *= qs;
                }
                for v in k {
                    *v *= ks;
                }
            }
            for h in 0..shape.values {
                let u = ab.row(i)[h] + gate[shape.values + h];
                let z = (-u.abs()).exp();
                let dt = u.max(0.0) + if z < 1e-4 { z } else { (1.0 + z).ln() };
                params[h] = (-gate[h].exp() * dt).exp();
                params[shape.values + h] = sigmoid(ab.row(i)[shape.values + h]);
            }
        }
    });

    let width = shape.values * DELTA;
    let mut result = Tensor::new(x.rows, width);
    let mut heads: Vec<Vec<&mut [f32]>> = (0..shape.values)
        .map(|_| Vec::with_capacity(x.rows))
        .collect();
    let mut prefix = &[][..];
    if let Some(c) = cache {
        let stride = shape.cached_stride();
        if trie.advance > 0 {
            grow(&mut c.factors, trie.prefix + trie.advance, stride);
            for i in 0..trie.advance {
                let start = (trie.prefix + i) * stride;
                c.factors[start..start + stride].copy_from_slice(&factors.row(i)[key_width..]);
            }
            let n = 3.min(trie.advance);
            c.conv.copy_within(n * qkv_width.., 0);
            for j in 0..n {
                c.conv[(3 - n + j) * qkv_width..(4 - n + j) * qkv_width]
                    .copy_from_slice(&mixed.row(trie.advance - n + j)[..qkv_width]);
            }
        }
        prefix = &c.factors[..trie.prefix * stride];
    }
    for row in result.data.chunks_exact_mut(width) {
        for (h, part) in heads.iter_mut().zip(row.as_chunks_mut::<DELTA>().0) {
            h.push(part);
        }
    }
    pool::chunks(&mut heads, 1, |first, part| {
        for (at, rows) in part.iter_mut().enumerate() {
            let h = first + at;
            for (i, y) in rows.iter_mut().enumerate() {
                reverse_delta_head(shape, trie, &factors, prefix, i, h, y);
                let inv = inv_rms(y);
                let z = &mixed.row(i)[qkv_width + h * DELTA..];
                for j in 0..DELTA {
                    y[j] = half(y[j] * inv * gate[2 * shape.values + j] * silu(z[j]));
                }
            }
        }
    });
    result
}

fn gqa(
    queries: usize,
    keys: usize,
    trie: &Trie,
    qk: &[f32],
    mixed: &mut Tensor,
    cache: Option<&mut LayerCache>,
) -> Tensor {
    let width = queries * GQA;
    let kv_start = 2 * width;
    let kv_width = 2 * keys * GQA;
    let mixed_width = kv_start + kv_width;
    let prior = cache
        .as_ref()
        .map_or(&[][..], |c| &c.kv[..trie.prefix * kv_width]);
    // log2(10^7). Only the first 64 dimensions of each 256-wide Q/K
    // receive rotary embeddings. The adjacent query gate remains untouched.
    let frequencies: [f32; 32] = std::array::from_fn(|i| (i as f32 * (-23.253_496 / 32.0)).exp2());
    pool::chunks(&mut mixed.data, 8 * mixed_width, |first, part| {
        for (i, row) in part.chunks_mut(mixed_width).enumerate() {
            let depth = trie.nodes[first / mixed_width + i].depth;
            let mut sine = [0.0; 32];
            let mut cosine = [0.0; 32];
            for j in 0..32 {
                let angle = depth as f32 * frequencies[j];
                sine[j] = angle.sin();
                cosine[j] = angle.cos();
            }
            for h in 0..queries + keys {
                let (offset, scale) = if h < queries {
                    (h * 2 * GQA, &qk[..GQA])
                } else {
                    (kv_start + (h - queries) * GQA, &qk[GQA..])
                };
                let v = &mut row[offset..offset + GQA];
                let inv = inv_rms(v);
                for j in 0..GQA {
                    v[j] *= inv * scale[j];
                }
                for j in 0..32 {
                    let (a, b) = (v[j], v[32 + j]);
                    v[j] = a * cosine[j] - b * sine[j];
                    v[32 + j] = b * cosine[j] + a * sine[j];
                }
            }
        }
    });

    let mut result = Tensor::new(mixed.rows, width);
    pool::chunks(&mut result.data, 2 * width, |first, part| {
        for (t, y) in part.chunks_mut(GQA).enumerate() {
            let (i, h) = (first / width + t / queries, t % queries);
            let kv = h / (queries / keys) * GQA;
            let (q, gate) = mixed.row(i)[h * 2 * GQA..(h + 1) * 2 * GQA].split_at(GQA);
            let (mut peak, mut total) = (f32::NEG_INFINITY, 0.0);
            let rows = trie
                .ancestors(i)
                .map(|p| &mixed.row(p)[kv_start..])
                .chain(prior.rchunks_exact(kv_width));
            for src in rows {
                let (k, v) = (
                    &src[kv..kv + GQA],
                    &src[kv + keys * GQA..kv + (keys + 1) * GQA],
                );
                let score = dot(q, k) * 0.0625;
                let high = peak.max(score);
                let (a, b) = ((peak - high).exp(), (score - high).exp());
                for j in 0..GQA {
                    y[j] = y[j] * a + v[j] * b;
                }
                total = total * a + b;
                peak = high;
            }
            for j in 0..GQA {
                y[j] = half(y[j] / total * sigmoid(gate[j]));
            }
        }
    });
    if trie.advance > 0 {
        let kv = &mut cache.unwrap().kv;
        let capacity = (trie.prefix + trie.advance).next_multiple_of(64);
        if kv.len() < capacity * kv_width {
            grow(kv, capacity, kv_width);
        }
        for i in 0..trie.advance {
            let at = (trie.prefix + i) * kv_width;
            kv[at..at + kv_width].copy_from_slice(&mixed.row(i)[kv_start..]);
        }
    }
    result
}

#[derive(Clone, Copy)]
struct Mass {
    peak: f32,
    total: f32,
}

impl Mass {
    const EMPTY: Self = Self {
        peak: f32::NEG_INFINITY,
        total: 0.0,
    };

    fn add(&mut self, hi: f32, count: f32) {
        if count == 0.0 {
            return;
        }
        if hi > self.peak {
            self.total = if self.total == 0. {
                count
            } else {
                self.total * (self.peak - hi).exp() + count
            };
            self.peak = hi;
        } else {
            self.total += count * (hi - self.peak).exp();
        }
    }
}

fn vocab_scores(vocab: Matrix<'_>, x: &Tensor, trie: &Trie) -> Result<Vec<f32>> {
    // Keep only selected edge logits and the small LSE plane. The lane and
    // tile orders remain fixed regardless of how many prefixes are shared.
    let rows = vocab.spec.rows as usize;
    let lanes = 256.min(rows / 16);
    let mut mass = vec![Mass::EMPTY; x.rows * lanes];
    let mut logp = vec![0.0; trie.edges];
    let mut block = Tensor::default();
    // One sweep across all gather rows, two full lane cycles per slab.
    // Bound the scratch plane for large flat-control batches.
    let slab = match x.rows {
        ..=128 => 8192,
        129..=256 => 4096,
        _ => 1024,
    };
    for begin in (0..rows).step_by(slab) {
        let width = slab.min(rows - begin);
        block.resize(x.rows, width);
        vocab.project(x, &mut block, begin, 1, false);
        for (t, &node) in trie.gather.iter().enumerate() {
            for e in trie.outgoing(node) {
                if (begin..begin + width).contains(&e.token) {
                    logp[e.index] = block.row(t)[e.token - begin];
                }
            }
        }
        pool::chunks(&mut mass, (4096 / width).max(1) * lanes, |first, part| {
            for (t, acc) in part.chunks_exact_mut(lanes).enumerate() {
                let row = block.row(first / lanes + t);
                for (j, tile) in row.chunks(16).enumerate() {
                    let peak = tile.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut partial = [0.0; 4];
                    for (k, &v) in tile.iter().enumerate() {
                        partial[(k % 8) / 2] += (v - peak).exp();
                    }
                    let sum = (partial[0] + partial[1]) + (partial[2] + partial[3]);
                    acc[(begin / 16 + j) % lanes].add(peak, sum);
                }
            }
        });
    }
    for (t, acc) in mass.chunks_exact(lanes).enumerate() {
        let mut total = Mass::EMPTY;
        for v in acc {
            total.add(v.peak, v.total);
        }
        let logz = total.peak + total.total.ln();
        if !logz.is_finite() {
            return Err(invalid("Nonfinite Qwen softmax"));
        }
        for e in trie.outgoing(trie.gather[t]) {
            logp[e.index] -= logz;
        }
    }
    Ok(logp)
}

mod olmo2;

struct Model {
    m: Qwen35Manifest,
    tokens: QwenTokenizer,
    w: Weights,
}

impl Model {
    fn evaluate(&self, trie: &Trie, mut cache: Option<&mut Cache>) -> Result<Vec<f32>> {
        let w = &self.w;
        let vocab = w.matrix("vocab");
        let mut x = Tensor::new(trie.nodes.len(), self.m.hidden as usize);
        for (i, node) in trie.nodes.iter().enumerate() {
            vocab.unpack(node.token, x.row_mut(i));
        }
        let splits = if self.m.hidden == 1024 { 8 } else { 1 };
        for (i, kind) in self.m.layer_types.iter().enumerate() {
            if x.rows == 0 {
                break;
            }
            let key = format!("{i}.");
            let layer = cache.as_deref_mut().map(|c| &mut c.layers[i]);
            {
                if self.m.is_olmo2() {
                    olmo2::block(trie, w, &key, &mut x, layer);
                    continue;
                }
                let normalized = norm(&x, w.raw(&format!("{key}pre")), &[]);
                let mut mixed = w.linear(&format!("{key}in"), &normalized);
                let attn = if kind == "linear_attention" {
                    let shape = DeltaShape {
                        keys: self.m.linear_num_key_heads() as usize,
                        values: self.m.linear_num_value_heads() as usize,
                    };
                    delta(shape, trie, w, &key, &normalized, &mixed, layer)
                } else {
                    gqa(
                        self.m.num_attention_heads() as usize,
                        self.m.num_key_value_heads() as usize,
                        trie,
                        w.raw(&format!("{key}qk")),
                        &mut mixed,
                        layer,
                    )
                };
                w.matrix(&format!("{key}out"))
                    .project(&attn, &mut x, 0, splits, true);
            }
            let mut ff = w.linear(
                &format!("{key}ff"),
                &norm(&x, w.raw(&format!("{key}post")), &[]),
            );
            // Adjacent gate/up channels allow in-place SwiGLU compression.
            for j in 0..ff.data.len() / 2 {
                ff.data[j] = half(silu(ff.data[j * 2]) * ff.data[j * 2 + 1]);
            }
            ff.resize(ff.rows, ff.cols / 2);
            w.matrix(&format!("{key}down"))
                .project(&ff, &mut x, 0, splits, true);
        }
        if let Some(c) = cache {
            // Score the old boundary before replacing it with the residual
            // from the last newly committed node.
            if !trie.boundary.is_empty() {
                x.data.extend_from_slice(&c.last_residual);
                x.rows += 1;
            }
            if trie.advance > 0 {
                c.last_residual.copy_from_slice(x.row(trie.advance - 1));
            }
        }
        if trie.gather.is_empty() {
            return Ok(Vec::new());
        }
        let output = if self.m.has_separate_lm_head() {
            w.matrix("lm_head")
        } else {
            vocab
        };
        vocab_scores(output, &norm(&x, w.raw("norm"), &trie.gather), trie)
    }
}

type MemoKey = (Qwen35Format, bool, bool, Vec<String>);

struct Session {
    model: Arc<Model>,
    cache: Cache,
    context: Vec<i32>,
    context_format: Option<Qwen35Format>,
    cached_format: Option<Qwen35Format>,
    cached_start: usize,
    cached_tokens: Vec<i32>,
    cached_token_logprobs: Vec<f32>,
    valid: bool,
    memo: HashMap<MemoKey, Qwen35IncrementalRun>,
}

impl Session {
    fn new(model: Arc<Model>) -> Self {
        Self {
            cache: Cache::new(&model.m),
            context: Vec::new(),
            context_format: None,
            model,
            cached_format: None,
            cached_start: 0,
            cached_tokens: Vec::new(),
            cached_token_logprobs: Vec::new(),
            valid: true,
            memo: HashMap::new(),
        }
    }

    fn safe(&self, words: &[String], format: Qwen35Format) -> Sequence {
        if words.len() < 2 {
            let ids = self.model.tokens.prefix_tokens(format);
            (ids.to_vec(), ids.len())
        } else {
            self.model
                .tokens
                .sequence(&words[..words.len() - 1].join(" "), format, false)
        }
    }

    fn context_tail(&self, format: Qwen35Format, room: usize) -> &[i32] {
        if self.context_format == Some(format) {
            &self.context[self.context.len().saturating_sub(room)..]
        } else {
            &[]
        }
    }

    fn prepend((ids, start): &mut Sequence, prior: &[i32]) {
        if !prior.is_empty() {
            ids.splice(1..1, prior.iter().copied());
            *start += prior.len();
        }
    }

    fn clear_cache(&mut self) {
        // A zero prefix makes old KV and convolution rows unreachable.
        // Keep the allocations and, on a within-turn rollback, the context.
        for layer in &mut self.cache.layers {
            layer.factors.clear();
        }
        self.cached_format = None;
        self.cached_start = 0;
        self.cached_tokens.clear();
        self.cached_token_logprobs.clear();
        self.valid = true;
        self.memo.clear();
    }

    fn prepare(&mut self, format: Qwen35Format, start: usize, common: Option<&[i32]>) -> bool {
        let rollback = !self.valid
            || self
                .cached_format
                .is_some_and(|f| f != format || self.cached_start != start)
            || common.is_some_and(|ids| !ids.starts_with(&self.cached_tokens));
        if rollback {
            self.clear_cache();
        }
        self.cached_format = Some(format);
        self.cached_start = start;
        rollback
    }

    fn run(
        &mut self,
        seqs: &[Sequence],
        target: usize,
        prefill: bool,
    ) -> Result<Qwen35IncrementalRun> {
        let length = self.cached_tokens.len();
        let trie = Trie::new(seqs, true, length, target - length, prefill)?;
        if trie.advance > 0 {
            // On an error the next operation must ignore partially written layers.
            self.valid = false;
        }
        let probabilities = self.model.evaluate(&trie, Some(&mut self.cache))?;
        let mut result = Qwen35IncrementalRun {
            nodes: trie.nodes.len() as u32,
            rows: trie.gather.len() as u32,
            advanced_tokens: trie.advance as u32,
            ..Default::default()
        };
        let mut first = None;
        for (i, (ids, start)) in seqs.iter().enumerate() {
            let mut terms = Vec::new();
            if prefill || ids.len() > *start {
                first.get_or_insert(i);
                terms.extend_from_slice(&self.cached_token_logprobs);
                terms.extend(trie.paths[i].iter().map(|&edge| probabilities[edge]));
            }
            let sum = terms.iter().map(|&lp| f64::from(lp)).sum::<f64>();
            if !sum.is_finite() {
                return Err(invalid("Nonfinite Qwen path"));
            }
            result
                .scores
                .push(if terms.is_empty() { -50. } else { sum });
            result.tokens.push(terms);
        }
        if trie.advance > 0 {
            // The first scored path inserts the advancing chain before forks.
            let i = first.unwrap();
            self.cached_tokens = seqs[i].0[..target].to_vec();
            self.cached_token_logprobs = result.tokens[i][..target - self.cached_start].to_vec();
            self.valid = true;
        }
        Ok(result)
    }
}

impl Qwen35IncrementalSession for Session {
    fn reset_turn(&mut self) {
        self.clear_cache();
        self.context.clear();
        self.context_format = None;
    }

    fn set_conversation_context(
        &mut self,
        previous: &[String],
        format: Qwen35Format,
    ) -> Result<()> {
        if previous.len() > 2 || previous.iter().any(|text| text.len() > 4096) {
            return Err(invalid("Invalid Qwen conversation history"));
        }
        self.reset_turn();
        self.context = self.model.tokens.conversation_tokens(previous, format);
        if !self.context.is_empty() {
            self.context_format = Some(format);
            // Prior turns and the current prompt are conditioning only.
            // Their logits never contribute to a candidate's score.
            self.prefill_prefix(&[], format)?;
        }
        Ok(())
    }

    fn cached_token_count(&self) -> u32 {
        if self.valid {
            self.cached_tokens.len() as u32
        } else {
            0
        }
    }
    fn prefill_prefix(&mut self, words: &[String], format: Qwen35Format) -> Result<()> {
        let mut seq = self.safe(words, format);
        if seq.0.len() > 256 {
            return Err(invalid("Qwen prefix exceeds the token budget"));
        }
        let prior = self.context_tail(format, 256 - seq.0.len());
        Self::prepend(&mut seq, prior);
        let target = seq.0.len();
        self.prepare(format, seq.1, Some(&seq.0));
        if target > self.cached_tokens.len() {
            self.run(&[seq], target, true)?;
        }
        Ok(())
    }

    fn score_incremental(
        &mut self,
        candidates: &[String],
        format: Qwen35Format,
        suffix: bool,
        words: Option<&[String]>,
    ) -> Result<Qwen35IncrementalRun> {
        self.score_incremental_with_punct(candidates, format, suffix, false, words)
    }

    fn score_incremental_with_punct(
        &mut self,
        candidates: &[String],
        format: Qwen35Format,
        suffix: bool,
        allow_question: bool,
        words: Option<&[String]>,
    ) -> Result<Qwen35IncrementalRun> {
        let tokenizer = &self.model.tokens;
        let punct = allow_question && suffix && format != Qwen35Format::RawLower;
        let mut seqs = tokenize(tokenizer, candidates, format, suffix && !punct)?;
        if punct {
            let question = tokenizer.question_suffix(format);
            let period = tokenizer.suffix(format);
            // Both completions enter the same trie and gather the same
            // final residual when the suffix is a single token.
            for i in 0..candidates.len() {
                let (mut alternative, start) = seqs[i].clone();
                if alternative.len() == start && self.model.m.is_olmo2() {
                    seqs.push((alternative, start));
                    continue;
                }
                seqs[i].0.extend_from_slice(period);
                alternative.extend_from_slice(&question);
                seqs.push((alternative, start));
            }
        }
        let longest = seqs.iter().map(|(ids, _)| ids.len()).max().unwrap_or(0);
        if longest > 257 {
            return Err(invalid("Invalid or overlong Qwen turn"));
        }
        // All candidates must compete under exactly the same context.
        let prior = self.context_tail(format, 257 - longest);
        let prior_len = prior.len();
        let start = tokenizer.prefix_tokens(format).len() + prior_len;
        for seq in &mut seqs {
            Self::prepend(seq, prior);
        }
        let mut common: Option<&[i32]> = None;
        let mut shortest = 257;
        for (ids, start) in &seqs {
            if ids.len() <= *start {
                continue;
            }
            shortest = shortest.min(ids.len());
            common = Some(match common {
                None => ids,
                Some(prev) => {
                    let n = prev.iter().zip(ids).take_while(|(a, b)| a == b).count();
                    &prev[..n]
                }
            });
        }
        let rollback = self.prepare(format, start, common);
        let length = self.cached_tokens.len();
        let mut target = length;
        if let (Some(words), Some(common)) = (words, common) {
            let mut safe = self.safe(words, format);
            Self::prepend(&mut safe, self.context_tail(format, prior_len));
            let safe = safe.0;
            let n = common.len().min(safe.len());
            // Compare the terminal token too, even if it is only an edge.
            if n > length && common.starts_with(&safe[..n]) {
                target = length.max(n.min(shortest - 1).min(256));
            }
        }
        let key = (format, suffix, punct, candidates.to_vec());
        let hits = if common.is_some() { length as u32 } else { 0 };
        if target == length {
            if let Some(hit) = self.memo.get(&key) {
                return Ok(Qwen35IncrementalRun {
                    scores: hit.scores.clone(),
                    tokens: hit.tokens.clone(),
                    cache_hit_tokens: hits,
                    memo_hit: true,
                    ..Default::default()
                });
            }
        }
        let mut result = self.run(&seqs, target, false)?;
        if punct {
            let n = candidates.len();
            for i in 0..n {
                if result.scores[i + n] > result.scores[i] {
                    result.scores.swap(i, i + n);
                    result.tokens.swap(i, i + n);
                }
            }
            result.scores.truncate(n);
            result.tokens.truncate(n);
        }
        result.cache_hit_tokens = hits;
        result.rolled_back = rollback;
        if self.memo.len() >= QWEN_MEMO_LIMIT && !self.memo.contains_key(&key) {
            self.memo.clear();
        }
        self.memo.insert(key, result.clone());
        Ok(result)
    }
}

/// The model is immutable and shared by independently owned turn caches.
pub struct CpuQwen35Backend {
    model: Arc<Model>,
    token_scores: Vec<Vec<f64>>,
}

impl CpuQwen35Backend {
    /// Exact model inputs for validation, including the unscored prompt.
    pub fn token_ids(&self, text: &str, format: Qwen35Format, include_suffix: bool) -> Vec<u32> {
        self.model
            .tokens
            .sequence(text, format, include_suffix)
            .0
            .into_iter()
            .map(|id| id as u32)
            .collect()
    }
    /// Scored edges of the last batch, in input candidate and token order.
    pub fn token_scores(&self) -> &[Vec<f64>] {
        &self.token_scores
    }
    pub fn new(source: &PackSource, _config: &RuntimeConfig) -> Result<Self> {
        let pack = pack::qwen(source)?;
        let w = Weights::new(&pack.manifest.tensors, pack.weights, true, false)?;
        Ok(Self {
            model: Arc::new(Model {
                m: pack.manifest,
                tokens: pack.tokens,
                w,
            }),
            token_scores: Vec::new(),
        })
    }
}

impl Qwen35Backend for CpuQwen35Backend {
    fn capabilities(&self) -> BackendCapabilities {
        probe_cpu_capabilities()
    }
    fn manifest(&self) -> &Qwen35Manifest {
        &self.model.m
    }
    fn weight_bytes(&self) -> u64 {
        self.model.m.weight_bytes
    }
    fn create_incremental_session(&mut self) -> Result<Option<Box<dyn Qwen35IncrementalSession>>> {
        Ok(Some(Box::new(Session::new(self.model.clone()))))
    }

    fn score_candidates(
        &mut self,
        candidates: &[String],
        format: Qwen35Format,
        flat: bool,
    ) -> Result<Vec<f64>> {
        let seqs = tokenize(&self.model.tokens, candidates, format, true)?;
        let trie = Trie::new(&seqs, !flat, 0, 0, false)?;
        let probabilities = self.model.evaluate(&trie, None)?;
        self.token_scores = trie
            .paths
            .iter()
            .map(|path| path.iter().map(|&i| f64::from(probabilities[i])).collect())
            .collect();
        self.token_scores
            .iter()
            .map(|path| {
                if path.is_empty() {
                    return Ok(-50.0);
                }
                let score: f64 = path.iter().sum();
                if score.is_finite() {
                    Ok(score)
                } else {
                    Err(invalid("Nonfinite Qwen path"))
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{pack::WeightBytes, TensorEntry};

    fn branched() -> Trie {
        let mut trie = Trie::default();
        for parent in [None, Some(0), Some(1), Some(0), Some(3), Some(2)] {
            let depth = parent.map_or(0, |p: usize| trie.nodes[p].depth + 1);
            trie.nodes.push(Node {
                parent,
                depth,
                token: 0,
                outgoing: Vec::new(),
            });
        }
        trie
    }

    #[test]
    fn reverse_delta_matches_dense_forward_state_on_forks() {
        const HIDDEN: usize = 2048;
        const FACTORS: usize = HIDDEN * 3;
        const H: usize = 5;
        const OFFSET: usize = H * DELTA;
        let trie = branched();
        let mut factors = Tensor::new(trie.nodes.len(), FACTORS + 32);
        let mut history: Vec<Vec<f64>> = Vec::new();
        for (i, node) in trie.nodes.iter().enumerate() {
            let row = factors.row_mut(i);
            for j in 0..DELTA {
                row[OFFSET + j] = (0.05 * (i * 17 + j) as f32).cos() * 0.03;
                row[HIDDEN + OFFSET + j] = (0.12 * (i * 41 + j) as f32).sin() * 0.12;
                row[2 * HIDDEN + OFFSET + j] = (0.19 * (i * 13 + j) as f32).cos();
            }
            row[FACTORS + H] = 0.9 - 0.02 * i as f32;
            row[FACTORS + 16 + H] = 0.3 + 0.08 * i as f32;
            let decay = f64::from(row[FACTORS + H]);
            let beta = f64::from(row[FACTORS + 16 + H]);
            let q = |j: usize| f64::from(row[OFFSET + j]);
            let k = |j: usize| f64::from(row[HIDDEN + OFFSET + j]);
            let v = |j: usize| f64::from(row[2 * HIDDEN + OFFSET + j]);
            // Independent forward update, materializing S with the first
            // dimension indexing keys and the second dimension values.
            let mut state = node
                .parent
                .map(|p| history[p].clone())
                .unwrap_or_else(|| vec![0.0; DELTA * DELTA]);
            let mut expected = [0.0; DELTA];
            for j in 0..DELTA {
                let prior: f64 = (0..DELTA).map(|t| k(t) * state[t * DELTA + j]).sum();
                for t in 0..DELTA {
                    let value = &mut state[t * DELTA + j];
                    *value = decay * (*value - beta * k(t) * prior) + beta * k(t) * v(j);
                    expected[j] += q(t) * *value;
                }
            }
            history.push(state);
            let mut actual = [0.0; DELTA];
            reverse_delta_head(
                DeltaShape {
                    keys: 16,
                    values: 16,
                },
                &trie,
                &factors,
                &[],
                i,
                H,
                &mut actual,
            );
            for (a, b) in actual.into_iter().zip(expected) {
                assert!((f64::from(a) - b).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn partial_rope_leaves_gate_and_last_192_channels_untouched() {
        let trie = branched();
        const N_QUERY: usize = 8;
        const KV_START: usize = N_QUERY * 2 * GQA;
        const GQA_WIDTH: usize = KV_START + 4 * GQA;
        let mut mixed = Tensor::new(trie.nodes.len(), GQA_WIDTH);
        for i in 0..mixed.rows {
            let row = mixed.row_mut(i);
            for h in 0..N_QUERY {
                let start = h * 2 * GQA;
                row[start..start + GQA].fill(1.0);
                row[start + GQA..start + 2 * GQA].fill(h as f32 - 3.0);
            }
            // Zero keys produce uniform attention over only the ancestors.
            row[KV_START + 2 * GQA..KV_START + 3 * GQA].fill(i as f32 + 1.0);
            row[KV_START + 3 * GQA..].fill(i as f32 + 11.0);
        }
        let y = gqa(N_QUERY, 2, &trie, &[1.0; 512], &mut mixed, None);
        let norm = 1.0 / (1.0f32 + 1e-6).sqrt();
        for (i, node) in trie.nodes.iter().enumerate() {
            let average =
                trie.ancestors(i).map(|p| p as f32 + 1.0).sum::<f32>() / (node.depth + 1) as f32;
            for h in 0..N_QUERY {
                let first = h * 2 * GQA;
                let row = &mixed.row(i)[first..first + 2 * GQA];
                for j in 0..32 {
                    let angle = node.depth as f64 * 1e7_f64.powf(-(j as f64) / 32.0);
                    let (s, c) = angle.sin_cos();
                    assert!((row[j] - norm * (c - s) as f32).abs() < 2e-6);
                    assert!((row[32 + j] - norm * (c + s) as f32).abs() < 2e-6);
                }
                assert!(row[64..GQA].iter().all(|&v| v == norm));
                assert!(row[GQA..].iter().all(|&v| v == h as f32 - 3.0));
                let expected = half((average + 10.0 * (h / 4) as f32) * sigmoid(h as f32 - 3.0));
                assert!(y.row(i)[h * GQA..(h + 1) * GQA]
                    .iter()
                    .all(|&v| v == expected));
            }
        }
    }

    #[test]
    fn tiled_vocab_lse_matches_dense_across_tile_and_lane_wraps() {
        // Two complete 256-lane passes and a partial final vocabulary slab.
        const V: usize = 8208;
        const C: usize = 32;
        let logits = |token: usize| ((token * 37) % 331) as f32 / 16.0 - 9.0;
        let mut bytes = vec![0u8; 4 * V * C];
        for t in 0..V {
            bytes[4 * C * t..4 * C * t + 4].copy_from_slice(&logits(t).to_le_bytes());
        }
        let spec = TensorEntry {
            offset: 0,
            rows: V as u32,
            cols: C as u32,
            raw: true,
            bits: 0,
            group: 0,
            bytes: bytes.len() as u64,
        };
        let w = Weights::new(
            &HashMap::from([("vocab".to_string(), spec)]),
            WeightBytes::Linear(bytes),
            true,
            false,
        )
        .unwrap();
        let tokens = [0, 15, 16, 1023, 1024, 2916, 4095, 4096, 8191, 8192, V - 1];
        let mut trie = Trie::default();
        let mut x = Tensor::new(19, C);
        for t in 0..x.rows {
            trie.gather.push(t);
            let outgoing = tokens
                .iter()
                .enumerate()
                .map(|(i, &token)| Edge {
                    token,
                    index: t * tokens.len() + i,
                })
                .collect();
            trie.nodes.push(Node {
                parent: None,
                depth: 0,
                token: 0,
                outgoing,
            });
            trie.edges += tokens.len();
            x.row_mut(t)[0] = (t as f32 - 9.0) / 4.0;
        }
        let actual = vocab_scores(w.matrix("vocab"), &x, &trie).unwrap();
        for (i, row) in actual.chunks_exact(tokens.len()).enumerate() {
            let y = |t| f64::from(x.row(i)[0] * logits(t));
            let z = (0..V).map(|t| y(t).exp()).sum::<f64>().ln();
            for (&lp, token) in row.iter().zip(tokens) {
                assert!((f64::from(lp) - (y(token) - z)).abs() < 5e-6);
            }
        }
    }
}

#[cfg(test)]
mod large_tests;
