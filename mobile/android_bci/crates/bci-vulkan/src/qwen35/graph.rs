//! Persistent prefix buffers and the shared, sliced Qwen compute graph.
use super::*;

const DENSE_FACTOR_LIMIT: u32 = 4096 / 65;
fn dense_bytes(m: &Qwen35Manifest) -> u64 {
    u64::from(m.linear_num_value_heads()) * 128 * 128 * 4
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum CacheLayout {
    Factors,
    Compact,
    Dense,
}

/// Save the exact packed activations that feed each Delta projection.
/// Rebuild one layer's factors at a time, keeping the reverse FMA order
/// even for long histories. GQA, convolution and the boundary stay cached.
struct Compact {
    inputs: Buffer,
    chain: Buffer,
}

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
    compact: Option<Compact>,
    delta_conv: Option<Buffer>,
    gqa_kv: Buffer,
    last_residual: Buffer,
    full_layers: u32,
    kv_stride: u64,
    gqa_capacity: u32,
    factor_layers: u32,
    factor_stride: u64,
    factor_capacity: u32,
}

impl PrefixCache {
    pub(super) fn new(gpu: &Arc<Device>, m: &Qwen35Manifest, layout: CacheLayout) -> Result<Self> {
        let full_layers = m
            .layer_types
            .iter()
            .filter(|s| *s == "full_attention")
            .count() as u32;
        let delta = m.num_layers - full_layers;
        let heads = m.linear_num_value_heads();
        let factor_stride = u64::from(delta) * u64::from(heads) * 65 * 4;
        let kv_stride = u64::from(full_layers * 2 * m.num_key_value_heads() * m.head_dim());
        let max_bytes = u64::from(MAX_PREFIX) * factor_stride * 4;
        let layout = if delta == 0 {
            CacheLayout::Factors
        } else if layout == CacheLayout::Factors && max_bytes > gpu.caps.max_storage_buffer_range {
            CacheLayout::Compact
        } else {
            layout
        };
        let (delta_state, compact, factor_layers) = match layout {
            CacheLayout::Factors => (None, None, delta),
            CacheLayout::Dense => (
                Some(gpu.allocate(dense_bytes(m) * u64::from(delta), Memory::Device)?),
                None,
                0,
            ),
            CacheLayout::Compact => {
                let nodes = (0..MAX_PREFIX)
                    .map(|i| [0, i.wrapping_sub(1), i, 0])
                    .collect::<Vec<_>>();
                let compact = Compact {
                    inputs: gpu
                        .allocate(u64::from(delta * MAX_PREFIX * m.hidden) * 2, Memory::Device)?,
                    chain: gpu.upload(nodes.as_flattened())?,
                };
                (
                    Some(gpu.floats(MAX_PREFIX * heads * 65 * 4)?),
                    Some(compact),
                    1,
                )
            }
        };
        // One vec2 per (node, value head) holds decay and beta.
        // The last three unfiltered Q/K/V rows per DeltaNet layer follow.
        Ok(Self {
            delta_state,
            compact,
            delta_conv: (delta != 0)
                .then(|| gpu.floats(MAX_NODES * 2 * heads + delta * 3 * m.linear_qkv_dim()))
                .transpose()?,
            gqa_kv: gpu.floats(64 * kv_stride)?,
            last_residual: gpu.floats(m.hidden)?,
            full_layers,
            kv_stride,
            gqa_capacity: 64,
            factor_layers,
            factor_stride,
            factor_capacity: 0,
        })
    }

    fn grow(&mut self, b: &mut Batch<'_>, prefix: u32, advance: u32) -> Result<()> {
        if prefix > self.gqa_capacity || advance > MAX_PREFIX - prefix {
            return Err(invalid("Invalid Qwen prefix extent"));
        }
        let need = prefix + advance;
        if self.compact.is_none() && self.factor_layers != 0 && need > self.factor_capacity {
            let next = if need <= 32 {
                need.next_power_of_two().max(16)
            } else {
                need.next_multiple_of(64)
            };
            let stride = self.factor_stride;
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
            let stride = self.kv_stride;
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
    m: &'a Qwen35Manifest,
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
        let m = self.m;
        let heads = m.linear_num_value_heads();
        // The four operation-specific words precede the shape shared by
        // all Delta kernels. Shader strides after the head counts are vec4s.
        let args = |op: [u32; 4]| {
            [
                op[0],
                op[1],
                op[2],
                op[3],
                heads,
                m.linear_num_key_heads(),
                m.linear_qkv_dim() / 4,
                m.linear_in_dim() / 4,
                m.attn_out_dim() / 4,
                MAX_NODES * heads,
            ]
        };
        let prepare = |b: &mut Batch<'_>, nodes: &Buffer, input: &Buffer, count, cached| {
            Product::Linear(1).run(b, part("in"), input, self.mixed, count)?;
            b.dispatch(
                attention_kernel(m, if cached == 0 { 0 } else { 4 }),
                bind![
                    self.mixed,
                    nodes,
                    part("conv").single(),
                    input,
                    part("ab").single(),
                    gate,
                    self.factors,
                    self.params
                ],
                &args([a.hidden, layer, cached, 0]),
                [heads, count, 1],
            )
        };
        let append = |b: &mut Batch<'_>, state: &Buffer, op| {
            b.dispatch(
                attention_kernel(m, 6),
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
                &args(op),
                [heads, 2, 1],
            )
        };
        let state = self
            .cache
            .filter(|_| prefix != 0)
            .map(PrefixCache::state)
            .transpose()?;
        let compact = self.cache.and_then(|c| c.compact.as_ref());
        if let Some(history) = compact {
            let row = u64::from(a.hidden) * 2;
            let offset = row * u64::from(layer * MAX_PREFIX);
            if let Some(state) = state {
                // Attention outputs are not live yet and O >= D for every
                // geometry. Reuse their packed buffer to stage this layer.
                b.copy(
                    &history.inputs,
                    self.output,
                    row * u64::from(prefix),
                    offset,
                    0,
                )?;
                prepare(b, &history.chain, self.output, prefix, 0)?;
                append(b, state, [0, 0, prefix, 1])?;
            }
            if self.advance != 0 {
                b.copy(
                    &a.norm,
                    &history.inputs,
                    row * u64::from(self.advance),
                    0,
                    offset + row * u64::from(prefix),
                )?;
            }
        }
        prepare(b, self.nodes, &a.norm, self.count, prefix)?;
        let state_layer = if compact.is_some() { 0 } else { layer };
        b.dispatch(
            attention_kernel(m, if prefix == 0 { 1 } else { 5 }),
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
            &args([state_layer, prefix, layers, 0]),
            [heads, self.count, 1],
        )?;
        if let Some(cache) = self.cache.filter(|_| self.advance != 0) {
            if compact.is_none() {
                let state = cache.state()?;
                // During dense promotion both half-head workgroups need
                // the old factors before either can overwrite the matrix.
                if let Some(tmp) = self.transition {
                    let bytes = dense_bytes(m);
                    b.copy(state, tmp, bytes, u64::from(layer) * bytes, 0)?;
                }
                append(b, state, [layer, prefix, self.advance, layers])?;
            }
            b.dispatch(
                attention_kernel(m, 7),
                bind![self.mixed, None, None, None, None, None, None, self.params],
                &args([layer, prefix, self.advance, 0]),
                [m.linear_qkv_dim() / 128, 1, 1],
            )?;
        }
        Ok(())
    }

    fn gqa(&self, b: &mut Batch<'_>, layer: u32, scale: &Buffer, rope: &Buffer) -> Result<()> {
        let m = self.m;
        let q = m.num_attention_heads();
        let kv_heads = m.num_key_value_heads();
        let args = [
            layer,
            self.prefix,
            self.cache.map_or(0, |c| c.full_layers),
            q,
            kv_heads,
            m.head_dim() / 4,
            m.gqa_in_dim() / 4,
            m.attn_out_dim() / 4,
        ];
        b.dispatch(
            attention_kernel(m, 2),
            bind![self.mixed, self.nodes, scale, None, rope],
            &args,
            [q + kv_heads, self.count, 1],
        )?;
        let kv = self.cache.filter(|_| self.prefix != 0).map(|c| &c.gqa_kv);
        b.dispatch(
            attention_kernel(m, if self.prefix == 0 { 3 } else { 8 }),
            bind![self.mixed, self.nodes, kv, self.output],
            &args,
            [q, self.count, 1],
        )?;
        if let Some(cache) = self.cache.filter(|_| self.advance != 0) {
            b.dispatch(
                attention_kernel(m, 9),
                bind![self.mixed, None, &cache.gqa_kv],
                &args,
                [2 * kv_heads * m.head_dim() / 128, self.advance, 1],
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
        cache: Option<&mut PrefixCache>,
        prefix: u32,
        advance: u32,
    ) -> Result<(Vec<f32>, f64)> {
        self.execute_limited(
            m,
            trie,
            cache,
            prefix,
            advance,
            self.ctx.gpu.caps.max_storage_buffer_range,
        )
    }

    pub(super) fn execute_limited(
        &mut self,
        m: &Qwen35Manifest,
        trie: &Trie,
        mut cache: Option<&mut PrefixCache>,
        prefix: u32,
        advance: u32,
        limit: u64,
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
        let chunk = rows
            .min(64)
            .min((SLAB_LIMIT.min(limit) / (8 * u64::from(tiles))) as u32);
        let width = m
            .linear_in_dim()
            .max(m.gqa_in_dim())
            .max(m.intermediate.div_ceil(2));
        // Q/K are shared in the input projection but expanded in the
        // recurrence. Its temporary factors therefore use three V widths.
        let factor_width = if m.is_olmo2() {
            hidden
        } else {
            (3 * m.attn_out_dim()).max(splits * hidden)
        };
        let scratch_rows = if cache.as_ref().is_some_and(|c| c.compact.is_some()) {
            count.max(prefix)
        } else {
            count
        }
        .next_multiple_of(16);
        if (rows != 0 && chunk == 0) || count > MAX_NODES {
            return Err(invalid("Qwen projection exceeds descriptor range"));
        }
        // At 32 Delta heads a 4096-node mixed projection occupies 192 MiB,
        // above Vulkan's minimum 128 MiB maxStorageBufferRange. Keep all
        // targets from the same row (including both suffixes) together.
        if u64::from(scratch_rows) * u64::from(width.max(factor_width)) * 4 > limit {
            if rows < 2 {
                return Err(invalid("Qwen path exceeds descriptor range"));
            }
            let mid = rows as usize / 2;
            // The first batch owns the prefix advance. Submit it last so
            // every branch reads the same unmodified KV and convolution.
            let (last, tail_ms) = self.execute_limited(
                m,
                &trie.subset(mid..rows as usize, 0),
                cache.as_deref_mut(),
                prefix,
                0,
                limit,
            )?;
            let (mut first, head_ms) = self.execute_limited(
                m,
                &trie.subset(0..mid, advance),
                cache,
                prefix,
                advance,
                limit,
            )?;
            first.extend(last);
            return Ok((first, head_ms + tail_ms));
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
            4 * u64::from((width * scratch_rows).max(2 * chunk.next_multiple_of(16) * tiles)),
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
                .device(gpu, 4 * u64::from(scratch_rows) * u64::from(factor_width))?;
            let output = ws.attention.device(
                gpu,
                2 * u64::from(m.attn_out_dim()) * u64::from(scratch_rows),
            )?;
            embed(&mut b, &w["vocab"], &nodes, &a.x, &trie.nodes)?;
            if m.is_olmo2() {
                let graph = OlmoGraph {
                    a: &a,
                    nodes: &nodes,
                    work: &work,
                    output: &output,
                    branch: &partials,
                    rope: &self.rope,
                    cache,
                    prefix,
                    advance,
                };
                graph.run(&mut b, w)?;
            } else {
                let gpu = b.gpu();
                let params = match cache {
                    Some(c) => c
                        .delta_conv
                        .clone()
                        .ok_or_else(|| backend("Missing DeltaNet history"))?,
                    None => ws.params.device(
                        gpu,
                        8 * u64::from(m.linear_num_value_heads()) * u64::from(n),
                    )?,
                };
                let transition = (cache.is_some_and(|c| c.factor_layers == 0)
                    && prefix != 0
                    && prefix <= DENSE_FACTOR_LIMIT
                    && prefix + advance > DENSE_FACTOR_LIMIT)
                    .then(|| gpu.allocate(dense_bytes(m), Memory::Device))
                    .transpose()?;
                let attention = Attention {
                    m,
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
                    if kind == "linear_attention" {
                        attention.delta(&mut b, delta, &a, part)?;
                        delta += 1;
                    } else {
                        Product::Linear(1).run(&mut b, part("in"), &a.norm, &work, count)?;
                        attention.gqa(&mut b, full, part("qk").single(), &self.rope)?;
                        full += 1;
                    }
                    Product::Linear(splits).run(&mut b, part("out"), &output, &partials, count)?;
                    a.normalize(&mut b, part("post").single(), Some(&partials), splits, None)?;
                    Product::SwiGlu.run(&mut b, part("ff"), &a.norm, &work, count)?;
                    Product::Linear(splits).run(&mut b, part("down"), &work, &partials, count)?;
                    b.split()?;
                }
            }
            factors = Some(partials);
        }

        // OLMo has already added the normalized last branch in FP32.
        let pending = if m.is_olmo2() || count == 0 {
            0
        } else {
            splits
        };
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
                    &[hidden, advance - 1, pending, count],
                    [hidden / 32, 1, 1],
                )?;
            }
        }
        if let Some(h) = &head {
            let residual = pending;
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
                let table = if m.has_separate_lm_head() {
                    "lm_head"
                } else {
                    "vocab"
                };
                Product::Vocabulary(h, base).run(&mut b, &w[table], &a.norm, &work, width)?;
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

/// OLMo reuses the linear W8/W4 projections, vocabulary reduction and
/// boundary storage. Only the active path's K and V survive a commit.
struct OlmoGraph<'a> {
    a: &'a Activations,
    nodes: &'a Buffer,
    work: &'a Buffer,
    output: &'a Buffer,
    branch: &'a Buffer,
    rope: &'a Buffer,
    cache: Option<&'a PrefixCache>,
    prefix: u32,
    advance: u32,
}
impl OlmoGraph<'_> {
    fn run(&self, b: &mut Batch<'_>, w: &Weights) -> Result<()> {
        let a = self.a;
        let n = a.count;
        let kv = self.cache.map(|c| &c.gqa_kv);
        b.dispatch(
            k("olmo2", 0),
            bind![&a.x, None, None, &a.norm],
            &[],
            [n, 1, 1],
        )?;
        for layer in 0..16 {
            let part = |key: &str| &w[&format!("{layer}.{key}")];
            let args = [layer, self.prefix];
            Product::Ordered.run(b, part("in"), &a.norm, self.work, n)?;
            b.dispatch(
                k("olmo2", 2),
                bind![
                    self.work,
                    None,
                    part("qk").single(),
                    None,
                    self.nodes,
                    self.rope
                ],
                &args,
                [2, n, 1],
            )?;
            b.dispatch(
                k("olmo2", 3),
                bind![self.work, None, None, self.output, self.nodes, None, kv],
                &args,
                [16, n, 1],
            )?;
            if self.advance != 0 {
                b.dispatch(
                    k("olmo2", 4),
                    bind![self.work, None, None, None, None, None, kv],
                    &args,
                    [32, self.advance, 1],
                )?;
            }
            for (matrix, post) in [("out", "post_attention"), ("down", "post_feedforward")] {
                let input = if matrix == "out" {
                    self.output
                } else {
                    Product::SwiGlu.run(b, part("ff"), &a.norm, self.work, n)?;
                    self.work
                };
                Product::Ordered.run(b, part(matrix), input, self.branch, n)?;
                b.dispatch(
                    k("olmo2", 1),
                    bind![&a.x, self.branch, part(post).single(), &a.norm],
                    &[],
                    [n, 1, 1],
                )?;
            }
            b.split()?;
        }
        Ok(())
    }
}
