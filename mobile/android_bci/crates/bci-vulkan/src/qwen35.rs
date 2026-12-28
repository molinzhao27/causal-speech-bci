//! Qwen3.5 Base. Flat, shared and prefix-cached tries use the same ordered
//! projections. Turn sessions own their state and share the model's queue.
use crate::{
    context::*,
    pack::{self, Files},
    tokenizer::{QwenTokenizer, Sequence},
    weights::{Tensor, Weights, SLAB_LIMIT},
    *,
};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, MutexGuard},
};

mod graph;
mod incremental;
use graph::{CacheLayout, PrefixCache, Workspace};

const MAX_NODES: u32 = 4096;
const MAX_PREFIX: u32 = 256;
const NONE: u32 = u32::MAX;

fn attention_kernel(m: &Qwen35Manifest, op: u32) -> Kernel {
    k("qwen35_attention", op).fusion(u32::from(m.linear_num_value_heads() != 16))
}

#[derive(Default)]
struct Trie {
    nodes: Vec<[u32; 4]>,
    gather: Vec<u32>,
    starts: Vec<u32>,
    tokens: Vec<u32>,
    paths: Vec<Vec<usize>>,
}
impl Trie {
    fn build(
        inputs: &[Sequence],
        vocab: u32,
        share: bool,
        prefix: usize,
        prefill: bool,
    ) -> Result<Self> {
        let mut trie = Self {
            starts: vec![0],
            ..Default::default()
        };
        let mut nodes = HashMap::new();
        let mut edges = HashMap::new();
        let mut outgoing = Vec::<Vec<(u32, usize)>>::new();
        let mut boundary = Vec::new();
        let mut target = |parent, id, row: &mut Vec<(u32, usize)>| {
            let next = edges.len();
            *edges.entry((parent, id)).or_insert_with(|| {
                row.push((id, next));
                next
            })
        };
        for sequence in inputs {
            let ids = &sequence.ids;
            let start = sequence.start;
            if start == 0
                || start > ids.len()
                || ids.len() > 257
                || ids.iter().any(|id| *id >= vocab)
            {
                return Err(invalid(
                    "Invalid Qwen token sequence or context exceeds 257 tokens",
                ));
            }
            let mut parent = NONE;
            let mut path = Vec::new();
            if (prefill || ids.len() > start) && ids.len() > prefix {
                if prefix >= start {
                    path.push(target(NONE, ids[prefix], &mut boundary));
                }
                let end = ids.len() - usize::from(!prefill);
                if end > MAX_PREFIX as usize {
                    return Err(invalid("Qwen position exceeds RoPE table"));
                }
                for pos in prefix..end {
                    let key = (parent, ids[pos]);
                    parent = if let Some(&prev) = nodes.get(&key) {
                        prev
                    } else {
                        if trie.nodes.len() >= MAX_NODES as usize {
                            return Err(invalid("Qwen trie exceeds 4096 nodes"));
                        }
                        let idx = trie.nodes.len() as u32;
                        if share {
                            nodes.insert(key, idx);
                        }
                        trie.nodes.push([ids[pos], parent, pos as u32, 0]);
                        outgoing.push(Vec::new());
                        idx
                    };
                    if pos + 1 >= start && pos + 1 < ids.len() {
                        path.push(target(parent, ids[pos + 1], &mut outgoing[parent as usize]));
                    }
                }
            }
            trie.paths.push(path);
        }
        // Row N is the saved boundary residual, never a transformer node.
        if !boundary.is_empty() {
            outgoing.push(boundary);
        }
        // Group edges by the predicting row. Prefix-only nodes have no
        // outgoing score and never enter the expensive vocabulary head.
        let mut permutation = vec![0; edges.len()];
        for (i, out) in outgoing.into_iter().enumerate() {
            if out.is_empty() {
                continue;
            }
            trie.gather.push(i as u32);
            for (token, edge) in out {
                permutation[edge] = trie.tokens.len();
                trie.tokens.push(token);
            }
            trie.starts.push(trie.tokens.len() as u32);
        }
        for edge in trie.paths.iter_mut().flatten() {
            *edge = permutation[*edge];
        }
        Ok(trie)
    }

    /// Retain whole prediction rows and exactly the ancestors needed to
    /// evaluate them. A cached boundary is the sentinel just past nodes.
    /// Keep the advancing chain in its original order in the first batch.
    fn subset(&self, rows: std::ops::Range<usize>, advance: u32) -> Self {
        let n = self.nodes.len();
        let mut keep = vec![false; n + 1];
        keep[..advance as usize].fill(true);
        for &i in &self.gather[rows.clone()] {
            keep[i as usize] = true;
        }
        for (i, &[_, parent, ..]) in self.nodes.iter().enumerate().rev() {
            if keep[i] && parent != NONE {
                keep[parent as usize] = true;
            }
        }
        let mut index = vec![NONE; n + 1];
        let mut nodes = Vec::new();
        for (i, mut node) in self.nodes.iter().copied().enumerate() {
            if keep[i] {
                if node[1] != NONE {
                    node[1] = index[node[1] as usize];
                }
                index[i] = nodes.len() as u32;
                nodes.push(node);
            }
        }
        index[n] = nodes.len() as u32;
        let edges = &self.starts[rows.start..=rows.end];
        let base = edges[0];
        Self {
            nodes,
            gather: self.gather[rows.clone()]
                .iter()
                .map(|&i| index[i as usize])
                .collect(),
            starts: edges.iter().map(|&i| i - base).collect(),
            tokens: self.tokens[base as usize..self.starts[rows.end] as usize].to_vec(),
            // The caller indexes the reassembled target scores with the
            // original paths. No path can change the order of these edges.
            paths: Vec::new(),
        }
    }
}

fn rope() -> Vec<f32> {
    let mut table = vec![0.; 256 * 64];
    for j in 0..32 {
        let frequency = 1.0e7_f64.powf(-(j as f64) / 32.);
        for pos in 0..256 {
            let angle = pos as f64 * frequency;
            table[pos * 64 + j] = angle.cos() as f32;
            table[pos * 64 + 32 + j] = angle.sin() as f32;
        }
    }
    table
}

fn embed(
    batch: &mut Batch<'_>,
    table: &Tensor,
    ids: &Buffer,
    dst: &Buffer,
    nodes: &[[u32; 4]],
) -> Result<usize> {
    let mut active = vec![false; table.shards.len()];
    for &[id, ..] in nodes {
        let page = (id / table.shards[0].rows) as usize;
        let shard = table
            .shards
            .get(page)
            .ok_or_else(|| invalid("Unknown Qwen vocabulary page"))?;
        if active[page] {
            continue;
        }
        if id < shard.first || id - shard.first >= shard.rows {
            return Err(invalid("Invalid Qwen embedding row"));
        }
        active[page] = true;
        batch.dispatch(
            k("qwen35_projection", 0).bits(table.spec.bits),
            bind![&shard.buf, ids, dst],
            &[table.spec.cols, shard.rows, nodes.len() as u32, shard.first],
            [nodes.len() as u32, 1, 1],
        )?;
    }
    Ok(active.into_iter().filter(|v| *v).count())
}

struct Head {
    gather: Buffer,
    starts: Buffer,
    tokens: Buffer,
    targets: Buffer,
    rows: u32,
}
enum Product<'a> {
    Linear(u32),
    // Keep the K-ordered FMA kernel even if cooperative matrices are
    // available. A cached single row and a wide trie must round alike.
    Ordered,
    SwiGlu,
    Vocabulary(&'a Head, u32),
}
impl Product<'_> {
    fn run(&self, b: &mut Batch<'_>, w: &Tensor, x: &Buffer, y: &Buffer, count: u32) -> Result<()> {
        let (op, splits, first, head) = match *self {
            Self::Linear(s) => (1, s, 0, None),
            Self::Ordered => (1, 1, 0, None),
            Self::SwiGlu => (2, 1, 0, None),
            Self::Vocabulary(h, start) => (3, 1, start, Some(h)),
        };
        let a = &w.spec;
        let bytes = u64::from(count) * u64::from(a.rows);
        let required = match op {
            2 => bytes,
            3 => bytes / 2,
            _ => 4 * bytes * u64::from(splits),
        };
        if count == 0
            || a.cols == 0
            || a.cols % 32 != 0
            || a.rows % 4 != 0
            || (head.is_some() && a.rows % 32 != 0)
            || !matches!(splits, 1 | 8)
            || 2 * u64::from(first + count) * u64::from(a.cols) > x.size()
            || required > y.size()
        {
            return Err(invalid("Invalid Qwen projection bounds"));
        }
        const LIMIT: u64 = 1 << 30;
        let narrow = count <= 8;
        let channels = match (narrow, op) {
            (false, _) => 64,
            (true, 2) => 128,
            _ => 32,
        };
        let tile_rows = if narrow { 4 } else { 32 };
        let mut products = 0;
        for shard in &w.shards {
            let per_row = u64::from(a.cols) * u64::from(shard.rows);
            if per_row == 0 {
                return Err(invalid("Empty Qwen projection shard"));
            }
            // Dispatch whole tiles while keeping the full count as the
            // split-K plane stride. All vocabulary shards contribute to LSE.
            let limit = ((LIMIT / per_row) as u32 & !31).max(32);
            let rows = if head.is_some() {
                limit
            } else {
                limit.min(128)
            };
            let (kernel, cols, tile) = if self.cooperative(b, a, shard.rows, count) {
                (k("coopmat", 0), 16, 16)
            } else {
                (
                    k("qwen35_projection", op).fusion(u32::from(narrow)),
                    channels,
                    tile_rows,
                )
            };
            for start in (0..count).step_by(rows as usize) {
                let active = rows.min(count - start);
                let dispatch = if head.is_some() {
                    let cost = u64::from(active) * per_row;
                    if products != 0 && products + cost > LIMIT {
                        b.split()?;
                        products = 0;
                    }
                    // Shards own distinct vocabulary tiles and only the one
                    // containing an edge's token can write its target logit.
                    let first_in_slice = products == 0;
                    products += cost;
                    if first_in_slice {
                        Batch::dispatch
                    } else {
                        Batch::dispatch_independent
                    }
                } else {
                    if start != 0 {
                        b.split()?;
                    }
                    Batch::dispatch
                };
                dispatch(
                    b,
                    kernel.bits(a.bits),
                    bind![
                        &shard.buf,
                        x,
                        y,
                        head.map(|h| &h.starts),
                        head.map(|h| &h.tokens),
                        head.map(|h| &h.targets)
                    ],
                    &[
                        a.cols,
                        shard.rows,
                        count,
                        shard.first,
                        a.rows,
                        first,
                        splits,
                        start,
                    ],
                    [shard.rows.div_ceil(cols), active.div_ceil(tile), splits],
                )?;
            }
        }
        Ok(())
    }
}
struct Activations {
    count: u32,
    hidden: u32,
    x: Buffer,
    norm: Buffer,
}
impl Activations {
    fn normalize(
        &self,
        b: &mut Batch<'_>,
        scale: &Buffer,
        factors: Option<&Buffer>,
        splits: u32,
        head: Option<&Head>,
    ) -> Result<()> {
        if self.hidden == 0
            || self.hidden > 4096
            || self.hidden % 32 != 0
            || head.is_some_and(|h| h.rows == 0 || h.rows > self.count + 1)
            || (splits != 0 && (factors.is_none() || !matches!(splits, 1 | 8)))
        {
            return Err(invalid("Invalid Qwen RMSNorm shape"));
        }
        b.dispatch(
            k("qwen35_projection", 5).fusion(u32::from(self.hidden > 2048)),
            bind![scale, &self.x, &self.norm, head.map(|h| &h.gather), factors],
            &[self.hidden, u32::from(head.is_some()), splits, self.count],
            [head.map_or(self.count, |h| h.rows), 1, 1],
        )
    }
}

/// Each model has one blocking queue. All sessions use the same scratch
/// allocations and immutable weights, even if the original backend is dropped.
struct Model {
    m: Qwen35Manifest,
    tokenizer: QwenTokenizer,
    caps: BackendCapabilities,
    engine: Mutex<Engine>,
}

struct Engine {
    ctx: VkContext,
    weights: Weights,
    rope: Buffer,
    workspace: Workspace,
}

impl Model {
    fn lock(&self) -> Result<MutexGuard<'_, Engine>> {
        let engine = self
            .engine
            .lock()
            .map_err(|_| backend("Poisoned Qwen queue"))?;
        engine.ctx.gpu.healthy()?;
        Ok(engine)
    }

    fn sequences(
        &self,
        texts: &[String],
        format: Qwen35Format,
        suffix: bool,
    ) -> Result<Vec<Sequence>> {
        if texts.len() > 64 || texts.iter().any(|s| s.len() > 4096) {
            return Err(invalid(
                "Qwen accepts up to 64 candidates of at most 4096 bytes",
            ));
        }
        texts
            .iter()
            .map(|s| {
                let seq = self.tokenizer.sequence(s, format, suffix);
                if seq.ids.len() > MAX_PREFIX as usize + 1 {
                    return Err(invalid("Qwen context exceeds 257 tokens"));
                }
                Ok(seq)
            })
            .collect()
    }
}

pub struct VulkanQwen35Backend {
    model: Arc<Model>,
    token_scores: Vec<Vec<f64>>,
}
impl VulkanQwen35Backend {
    /// Exact model inputs for validation, including the unscored prompt.
    pub fn token_ids(&self, text: &str, format: Qwen35Format, include_suffix: bool) -> Vec<u32> {
        self.model
            .tokenizer
            .sequence(text, format, include_suffix)
            .ids
    }
    /// Scored edges of the last stateless batch, in input candidate and token order.
    pub fn token_scores(&self) -> &[Vec<f64>] {
        &self.token_scores
    }

    pub fn open(src: &PackSource, cfg: &RuntimeConfig) -> Result<Self> {
        let files = Files(src);
        let mut ctx = VkContext::new(cfg, "qwen35")?;
        let (m, tokenizer, weights) = pack::qwen(&mut ctx, &files)?;
        Self::from_parts(ctx, m, tokenizer, weights)
    }

    fn from_parts(
        mut ctx: VkContext,
        m: Qwen35Manifest,
        tokenizer: QwenTokenizer,
        weights: Weights,
    ) -> Result<Self> {
        let rope = if m.is_olmo2() {
            let mut table = vec![0.; 256 * 128];
            for pos in 0..256 {
                for j in 0..64 {
                    let angle = pos as f64 * 500000_f64.powf(-(j as f64) / 64.);
                    table[pos * 128 + j] = angle.cos() as f32;
                    table[pos * 128 + j + 64] = angle.sin() as f32;
                }
            }
            ctx.gpu.upload(&table)?
        } else {
            ctx.gpu.upload(&rope())?
        };
        let output = if m.has_separate_lm_head() {
            "lm_head"
        } else {
            "vocab"
        };
        ctx.prewarm(k("qwen35_projection", 0).bits(weights["vocab"].spec.bits))?;
        for op in 4..=7 {
            ctx.prewarm(k("qwen35_projection", op).fusion(u32::from(op == 5 && m.hidden > 2048)))?;
        }
        for fusion in 0..=1 {
            ctx.prewarm(
                k("qwen35_projection", 3)
                    .bits(weights[output].spec.bits)
                    .fusion(fusion),
            )?;
            for i in 0..m.num_layers {
                for (part, op) in [("in", 1), ("out", 1), ("down", 1), ("ff", 2)] {
                    let bits = weights[&format!("{i}.{part}")].spec.bits;
                    ctx.prewarm(k("qwen35_projection", op).bits(bits).fusion(fusion))?;
                }
            }
        }
        if m.is_olmo2() {
            for op in 0..=4 {
                ctx.prewarm(k("olmo2", op))?;
            }
        } else {
            for op in 0..=9 {
                ctx.prewarm(attention_kernel(&m, op))?;
            }
        }
        ctx.save_cache();
        Ok(Self {
            model: Arc::new(Model {
                m,
                tokenizer,
                caps: ctx.caps(),
                engine: Mutex::new(Engine {
                    ctx,
                    weights,
                    rope,
                    workspace: Workspace::default(),
                }),
            }),
            token_scores: Vec::new(),
        })
    }

    fn execute(&self, trie: &Trie) -> Result<Vec<f32>> {
        Ok(self
            .model
            .lock()?
            .execute(&self.model.m, trie, None, 0, 0)?
            .0)
    }
}

impl Qwen35Backend for VulkanQwen35Backend {
    fn capabilities(&self) -> BackendCapabilities {
        self.model.caps.clone()
    }
    fn manifest(&self) -> &Qwen35Manifest {
        &self.model.m
    }
    fn weight_bytes(&self) -> u64 {
        self.model.m.weight_bytes
    }
    fn score_candidates(
        &mut self,
        candidates: &[String],
        format: Qwen35Format,
        force_flat_control: bool,
    ) -> Result<Vec<f64>> {
        let sequences = self.model.sequences(candidates, format, true)?;
        let trie = Trie::build(
            &sequences,
            self.model.m.vocabulary,
            !force_flat_control,
            0,
            false,
        )?;
        let scores = self.execute(&trie)?;
        self.token_scores = trie
            .paths
            .iter()
            .map(|path| path.iter().map(|&e| f64::from(scores[e])).collect())
            .collect();
        Ok(self
            .token_scores
            .iter()
            .map(|path| {
                if path.is_empty() {
                    -50.0
                } else {
                    path.iter().sum()
                }
            })
            .collect())
    }
    fn create_incremental_session(&mut self) -> Result<Option<Box<dyn Qwen35IncrementalSession>>> {
        Ok(Some(Box::new(incremental::Session::new(Arc::clone(
            &self.model,
        ))?)))
    }
}

#[cfg(test)]
mod tests;
