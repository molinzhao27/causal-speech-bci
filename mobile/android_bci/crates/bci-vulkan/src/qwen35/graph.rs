//! Persistent prefix buffers and the shared, sliced Qwen compute graph.
use super::*;

const FACTOR_WORDS: u64 = 16 * 65 * 4; // 16 heads, 65 vec4s per head
const DENSE_BYTES: u64 = 16 * 128 * 128 * 4;
const COMPACT_LIMIT: u32 = 4096 / 65;

impl Product<'_> {
    /// Only the in/out/down matrices use cooperative tiles. Vocabulary,
    /// interleaved SwiGLU and short incremental tails keep their own kernels.
    pub(super) fn cooperative(
        &self,
        b: &Batch<'_>,
        a: &TensorEntry,
        rows: u32,
        count: u32,
    ) -> bool {
        b.features().coopmat_enabled
            && count >= 16
            && matches!(self, Self::Linear(_))
            && crate::weights::cooperative_shape(a.bits, a.cols, rows)
    }
}

/// Only the first P positions are valid. Starting a turn at P=0 makes stale
/// rows unreachable, even when a prior submission failed during an advance.
pub(super) struct PrefixCache {
    delta_state: Option<Buffer>,
    delta_conv: Buffer,
    gqa_kv: Buffer,
    last_residual: Buffer,
    full_layers: u32,
    gqa_capacity: u32,
    factor_layers: u32,
    factor_capacity: u32,
}

impl PrefixCache {
    pub(super) fn new(gpu: &Arc<Device>, m: &Qwen35Manifest, compact: bool) -> Result<Self> {
        let full_layers = m
            .layer_types
            .iter()
            .filter(|s| *s == "full_attention")
            .count() as u32;
        let delta = m.num_layers - full_layers;
        let max_bytes = u64::from(MAX_PREFIX) * u64::from(delta) * FACTOR_WORDS * 4;
        let compact = compact || max_bytes > gpu.caps.max_storage_buffer_range;
        // The first 4096 * 16 vec2s hold the current graph's decay and beta.
        // The last three unfiltered Q/K/V rows per DeltaNet layer follow.
        Ok(Self {
            delta_state: compact
                .then(|| gpu.allocate(DENSE_BYTES * u64::from(delta), Memory::Device))
                .transpose()?,
            delta_conv: gpu.floats(MAX_NODES * 32 + delta * 3 * 6144)?,
            gqa_kv: gpu.floats(64 * full_layers * 1024)?,
            last_residual: gpu.floats(m.hidden)?,
            full_layers,
            gqa_capacity: 64,
            factor_layers: if compact { 0 } else { delta },
            factor_capacity: 0,
        })
    }

    fn grow(&mut self, b: &mut Batch<'_>, prefix: u32, advance: u32) -> Result<()> {
        if prefix > self.gqa_capacity || advance > MAX_PREFIX - prefix {
            return Err(invalid("Invalid Qwen prefix extent"));
        }
        let need = prefix + advance;
        if self.factor_layers != 0 && need > self.factor_capacity {
            let next = if need <= 32 {
                need.next_power_of_two().max(16)
            } else {
                need.next_multiple_of(64)
            };
            let stride = u64::from(self.factor_layers) * FACTOR_WORDS;
            let next_state = b.gpu().floats(u64::from(next) * stride)?;
            if prefix != 0 {
                b.copy(
                    self.state()?,
                    &next_state,
                    u64::from(prefix) * stride * 4,
                    0,
                    0,
                )?;
            }
            self.delta_state = Some(next_state);
            self.factor_capacity = next;
        }
        if need > self.gqa_capacity {
            let next = need.next_multiple_of(64);
            let stride = u64::from(self.full_layers) * 1024;
            let next_kv = b.gpu().floats(u64::from(next) * stride)?;
            if prefix != 0 {
                b.copy(&self.gqa_kv, &next_kv, u64::from(prefix) * stride * 4, 0, 0)?;
            }
            self.gqa_kv = next_kv;
            self.gqa_capacity = next;
        }
        Ok(())
    }

    fn state(&self) -> Result<&Buffer> {
        self.delta_state
            .as_ref()
            .ok_or_else(|| backend("Missing Qwen DeltaNet state"))
    }
}

/// Keep each binding alive between arrivals, growing only when required.
/// Buffer clones retain storage until the last submission's fence completes.
#[derive(Default)]
struct Slot(Option<Buffer>);
impl Slot {
    fn reserve(&mut self, gpu: &Arc<Device>, bytes: u64, memory: Memory) -> Result<Buffer> {
        if let Some(buf) = self.0.as_ref().filter(|b| b.size() >= bytes) {
            return Ok(buf.clone());
        }
        let buf = gpu.allocate(bytes, memory)?;
        self.0 = Some(buf.clone());
        Ok(buf)
    }
    fn device(&mut self, gpu: &Arc<Device>, bytes: u64) -> Result<Buffer> {
        self.reserve(gpu, bytes, Memory::Device)
    }
    fn host(&mut self, gpu: &Arc<Device>, words: u32) -> Result<Buffer> {
        self.reserve(gpu, 4 * u64::from(words), Memory::Host)
    }
}

#[derive(Default)]
pub(super) struct Workspace {
    nodes: Slot,
    gather: Slot,
    starts: Slot,
    tokens: Slot,
    targets: Slot,
    x: Slot,
    norm: Slot,
    work: Slot,
    factors: Slot,
    params: Slot,
    attention: Slot,
}
impl Workspace {
    fn head(&mut self, gpu: &Arc<Device>, trie: &Trie, extent: u32) -> Result<Head> {
        let edges = (trie.tokens.len() as u32).next_multiple_of(64);
        let head = Head {
            rows: trie.gather.len() as u32,
            gather: self.gather.host(gpu, extent)?,
            starts: self.starts.host(gpu, extent + 1)?,
            tokens: self.tokens.host(gpu, edges)?,
            targets: self.targets.host(gpu, edges)?,
        };
        head.gather.write(&trie.gather, 0)?;
        head.starts.write(&trie.starts, 0)?;
        head.tokens.write(&trie.tokens, 0)?;
        Ok(head)
    }
}

struct Attention<'a> {
    nodes: &'a Buffer,
    mixed: &'a Buffer,
    output: &'a Buffer,
    factors: &'a Buffer,
    params: &'a Buffer,
    transition: Option<&'a Buffer>,
    cache: Option<&'a PrefixCache>,
    prefix: u32,
    advance: u32,
    count: u32,
}
impl Attention<'_> {
    fn delta<'w>(
        &self,
        b: &mut Batch<'_>,
        layer: u32,
        a: &Activations,
        part: impl Fn(&str) -> &'w Tensor,
    ) -> Result<()> {
        let gate = part("gate").single();
        let prefix = self.prefix;
        let layers = self.cache.map_or(0, |c| c.factor_layers);
        let state = self
            .cache
            .filter(|_| prefix != 0)
            .map(PrefixCache::state)
            .transpose()?;
        b.dispatch(
            k("qwen35_attention", if prefix == 0 { 0 } else { 4 }),
            bind![
                self.mixed,
                self.nodes,
                part("conv").single(),
                &a.norm,
                part("ab").single(),
                gate,
                self.factors,
                self.params
            ],
            &[a.hidden, layer, prefix],
            [16, self.count, 1],
        )?;
        b.dispatch(
            k("qwen35_attention", if prefix == 0 { 1 } else { 5 }),
            bind![
                self.mixed,
                self.nodes,
                state,
                self.output,
                None,
                gate,
                self.factors,
                self.params
            ],
            &[layer, prefix, layers],
            [16, self.count, 1],
        )?;
        if let Some(cache) = self.cache.filter(|_| self.advance != 0) {
            let state = cache.state()?;
            // At the compact 63->64 promotion both half-head workgroups
            // need the old factors before either can overwrite the matrix.
            if let Some(tmp) = self.transition {
                b.copy(state, tmp, DENSE_BYTES, u64::from(layer) * DENSE_BYTES, 0)?;
            }
            b.dispatch(
                k("qwen35_attention", 6),
                bind![
                    None,
                    None,
                    state,
                    None,
                    self.transition,
                    None,
                    self.factors,
                    self.params
                ],
                &[layer, prefix, self.advance, layers],
                [16, 2, 1],
            )?;
            b.dispatch(
                k("qwen35_attention", 7),
                bind![self.mixed, None, None, None, None, None, None, self.params],
                &[layer, prefix, self.advance],
                [48, 1, 1],
            )?;
        }
        Ok(())
    }

    fn gqa(&self, b: &mut Batch<'_>, layer: u32, scale: &Buffer, rope: &Buffer) -> Result<()> {
        let args = [layer, self.prefix, self.cache.map_or(0, |c| c.full_layers)];
        b.dispatch(
            k("qwen35_attention", 2),
            bind![self.mixed, self.nodes, scale, None, rope],
            &[],
            [10, self.count, 1],
        )?;
        let kv = self.cache.filter(|_| self.prefix != 0).map(|c| &c.gqa_kv);
        b.dispatch(
            k("qwen35_attention", if self.prefix == 0 { 3 } else { 8 }),
            bind![self.mixed, self.nodes, kv, self.output],
            &args,
            [8, self.count, 1],
        )?;
        if let Some(cache) = self.cache.filter(|_| self.advance != 0) {
            b.dispatch(
                k("qwen35_attention", 9),
                bind![self.mixed, None, &cache.gqa_kv],
                &args,
                [8, self.advance, 1],
            )?;
        }
        Ok(())
    }
}

impl Engine {
    pub(super) fn execute(
        &mut self,
        m: &Qwen35Manifest,
        trie: &Trie,
        mut cache: Option<&mut PrefixCache>,
        prefix: u32,
        advance: u32,
    ) -> Result<(Vec<f32>, f64)> {
        let count = trie.nodes.len() as u32;
        let rows = trie.gather.len() as u32;
        let boundary = trie.gather.last() == Some(&count);
        if (cache.is_none() && (prefix != 0 || advance != 0))
            || advance > count
            || (boundary && prefix == 0)
        {
            return Err(invalid("Invalid Qwen prefix or boundary"));
        }
        if count == 0 && rows == 0 {
            return Ok((Vec::new(), 0.));
        }

        let hidden = m.hidden;
        let splits = if hidden == 1024 { 8 } else { 1 };
        let tiles = m.vocabulary / 16;
        let limit = SLAB_LIMIT.min(self.ctx.gpu.caps.max_storage_buffer_range);
        let chunk = rows.min(64).min((limit / (8 * u64::from(tiles))) as u32);
        if (rows != 0 && chunk == 0) || count > MAX_NODES || u64::from(count) * 8192 * 4 > limit {
            return Err(invalid("Qwen projection exceeds descriptor range"));
        }

        // A failed wait may have left an in-flight read of a mapped slot.
        self.ctx.drain()?;
        let gpu = &self.ctx.gpu;
        let ws = &mut self.workspace;
        let n = count.next_multiple_of(16);
        let extent = (count + u32::from(boundary)).next_multiple_of(16);
        let elements = u64::from(extent) * u64::from(hidden);
        let a = Activations {
            count,
            hidden,
            x: ws.x.device(gpu, 4 * elements)?,
            norm: ws.norm.device(gpu, 2 * elements)?,
        };
        let work = ws.work.device(
            gpu,
            4 * u64::from((8192 * n).max(2 * chunk.next_multiple_of(16) * tiles)),
        )?;
        let head = (rows != 0)
            .then(|| ws.head(gpu, trie, extent))
            .transpose()?;
        let mut factors = None;
        let mut b = self.ctx.record()?;
        if let Some(c) = cache.as_deref_mut() {
            c.grow(&mut b, prefix, advance)?;
        }
        let cache = cache.as_deref();
        let w = &self.weights;
        if count != 0 {
            let gpu = b.gpu();
            let nodes = ws.nodes.host(gpu, n * 4)?;
            nodes.write(trie.nodes.as_flattened(), 0)?;
            let partials = ws
                .factors
                .device(gpu, 4 * u64::from(n) * u64::from(6144.max(splits * hidden)))?;
            let params = match cache {
                Some(c) => c.delta_conv.clone(),
                None => ws.params.device(gpu, 4 * 32 * u64::from(n))?,
            };
            let output = ws.attention.device(gpu, 4096 * u64::from(n))?;
            let transition = (cache.is_some_and(|c| c.factor_layers == 0)
                && prefix != 0
                && prefix <= COMPACT_LIMIT
                && prefix + advance > COMPACT_LIMIT)
                .then(|| gpu.allocate(DENSE_BYTES, Memory::Device))
                .transpose()?;
            let attention = Attention {
                nodes: &nodes,
                mixed: &work,
                output: &output,
                factors: &partials,
                params: &params,
                transition: transition.as_ref(),
                cache,
                prefix,
                advance,
                count,
            };
            embed(&mut b, &w["vocab"], &nodes, &a.x, &trie.nodes)?;
            let (mut delta, mut full) = (0, 0);
            for (layer, kind) in m.layer_types.iter().enumerate() {
                let part = |key: &str| &w[&format!("{layer}.{key}")];
                let residual = if layer == 0 { 0 } else { splits };
                a.normalize(
                    &mut b,
                    part("pre").single(),
                    Some(&partials),
                    residual,
                    None,
                )?;
                Product::Linear(1).run(&mut b, part("in"), &a.norm, &work, count)?;
                if kind == "linear_attention" {
                    attention.delta(&mut b, delta, &a, part)?;
                    delta += 1;
                } else {
                    attention.gqa(&mut b, full, part("qk").single(), &self.rope)?;
                    full += 1;
                }
                Product::Linear(splits).run(&mut b, part("out"), &output, &partials, count)?;
                a.normalize(&mut b, part("post").single(), Some(&partials), splits, None)?;
                Product::SwiGlu.run(&mut b, part("ff"), &a.norm, &work, count)?;
                Product::Linear(splits).run(&mut b, part("down"), &work, &partials, count)?;
                b.split()?;
            }
            factors = Some(partials);
        }

        if let Some(c) = cache {
            // Preserve the OLD boundary prediction before advancing the saved
            // residual. The latter folds in the last layer's split-K partials.
            if boundary {
                b.dispatch(
                    k("qwen35_projection", 6),
                    bind![None, &c.last_residual, &a.x],
                    &[hidden, count],
                    [hidden / 32, 1, 1],
                )?;
            }
            if advance != 0 {
                b.dispatch(
                    k("qwen35_projection", 7),
                    bind![None, &a.x, &c.last_residual, None, factors.as_ref()],
                    &[hidden, advance - 1, splits, count],
                    [hidden / 32, 1, 1],
                )?;
            }
        }
        if let Some(h) = &head {
            let residual = if count == 0 { 0 } else { splits };
            a.normalize(
                &mut b,
                w["norm"].single(),
                factors.as_ref(),
                residual,
                Some(h),
            )?;
            for base in (0..rows).step_by(chunk as usize) {
                if base != 0 {
                    b.split()?;
                }
                let width = chunk.min(rows - base);
                Product::Vocabulary(h, base).run(&mut b, &w["vocab"], &a.norm, &work, width)?;
                // q35Finish consumes the whole set of independent shards.
                // A regular dispatch publishes all tile and target writes.
                b.dispatch(
                    k("qwen35_projection", 4),
                    bind![None, &work, None, &h.starts, None, &h.targets],
                    &[tiles, base],
                    [width, 1, 1],
                )?;
            }
        }
        let elapsed = b.submit()?;
        let scores = match head {
            Some(h) => h.targets.read::<f32>(trie.tokens.len(), 0)?,
            None => Vec::new(),
        };
        if scores.iter().any(|x| !x.is_finite()) {
            return Err(backend("Nonfinite Qwen token likelihood"));
        }
        Ok((scores, elapsed))
    }
}
