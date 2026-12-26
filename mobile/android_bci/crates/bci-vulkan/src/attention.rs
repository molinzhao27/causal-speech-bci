//! KV slabs share storage across layers. Offsets in the shader ABI are words,
//! never byte offsets into a Vulkan descriptor.
use crate::{context::*, search::Beam, weights::SLAB_LIMIT, *};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Prompt,
    Step,
    Encoder,
    Cross,
}
pub(crate) fn kv_bits(mode: KvCacheMode, kind: Kind) -> u32 {
    use KvCacheMode::*;
    match mode {
        Fp16 => 16,
        Q11_0 => 11,
        Q8CrossBlocks if kind == Kind::Cross => 9,
        _ if kind == Kind::Cross
            || (kind == Kind::Encoder && mode.packs_encoder())
            || (matches!(kind, Kind::Prompt | Kind::Step) && mode.packs_decoder()) =>
        {
            8
        }
        _ => 16,
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Shape {
    pub d: u32,
    pub heads: u32,
    pub layers: u32,
    pub capacity: u32,
    pub slots: u32,
    pub sink: u32,
    pub bits: u32,
}
pub(crate) struct KvCache {
    pub shape: Shape,
    layers: Vec<(Buffer, u32)>,
    partials: Option<Buffer>,
    #[cfg(test)]
    layer_words: u64,
}
// Peak, mass, two padding words and the 64 unnormalized values per query.
const PART_WORDS: u64 = 16 * 68;

pub(crate) fn revision_op(head_width: u32) -> u32 {
    if head_width == 64 {
        5
    } else {
        6
    }
}

pub(crate) fn revision_attention(
    b: &mut Batch<'_>,
    qkv: &Buffer,
    output: &Buffer,
    d: u32,
    heads: u32,
    n: u32,
) -> Result<()> {
    let width = d / heads;
    let groups = if width == 64 { n.div_ceil(16) } else { n };
    b.dispatch(
        k("sirloin_revision", revision_op(width)),
        bind![qkv, None, None, output],
        &[d, n, width],
        [heads, groups, 1],
    )
}

pub(crate) struct Source {
    pub kv: KvCache,
    pub visible: u32,
    pub reserved: u32,
}
#[derive(Clone, Copy)]
pub(crate) struct View<'a> {
    pub kind: Kind,
    pub start: u32,
    pub visible: u32,
    pub reserved: u32,
    pub step: Option<&'a Beam>,
}
impl Source {
    /// A recorded arrival may extend the readable range before its fence
    /// has committed the host counters. A partial arrival still reserves 16.
    pub fn view(&self, pending: u32) -> (&KvCache, View<'_>) {
        (
            &self.kv,
            View {
                kind: Kind::Cross,
                start: 0,
                visible: self.visible + pending,
                reserved: if pending == 0 {
                    self.reserved
                } else {
                    self.visible + 16
                },
                step: None,
            },
        )
    }
}
impl<'a> View<'a> {
    pub fn prompt(n: u32, step: Option<&'a Beam>) -> Self {
        Self {
            kind: if step.is_some() {
                Kind::Step
            } else {
                Kind::Prompt
            },
            start: 0,
            visible: n,
            reserved: n,
            step,
        }
    }
    pub fn stream(kind: Kind, start: u32, n: u32) -> Self {
        Self {
            kind,
            start,
            visible: start + n,
            reserved: start + n,
            step: None,
        }
    }
}

impl KvCache {
    pub fn new(gpu: &Arc<Device>, shape: Shape) -> Result<Self> {
        let Shape {
            d,
            heads,
            layers,
            capacity,
            slots,
            sink,
            bits,
        } = shape;
        if heads == 0
            || d == 0
            || d % heads != 0
            || d / heads > 256
            || capacity <= sink
            || layers == 0
            || slots == 0
        {
            return Err(invalid("Invalid KV cache geometry"));
        }
        let hd = d / heads;
        let head_words = match bits {
            32 => hd,
            16 => hd.div_ceil(2),
            11 if hd == 64 => 23,
            9 if hd == 64 => 17,
            8 => hd.div_ceil(4) + 1,
            _ => return Err(invalid("Unsupported KV encoding or head width")),
        };
        let words =
            u64::from(capacity) * u64::from(slots) * 2 * u64::from(heads) * u64::from(head_words);
        let limit = SLAB_LIMIT.min(gpu.caps.max_storage_buffer_range);
        if words > limit / 4 {
            return Err(backend("One KV layer exceeds the GPU storage range"));
        }
        let partials = if hd == 64 && slots == 1 && capacity > 128 {
            let stride = u64::from(heads) * PART_WORDS;
            let parts = u64::from(capacity.div_ceil(128))
                .min(64)
                .min(limit / (4 * stride));
            (parts > 1)
                .then(|| gpu.floats(stride * parts))
                .transpose()?
        } else {
            None
        };
        let per_slab = (limit / (4 * words)) as u32;
        let mut slabs = Vec::with_capacity(layers as usize);
        for first in (0..layers).step_by(per_slab as usize) {
            let n = (layers - first).min(per_slab);
            let buf = gpu.floats(u64::from(n) * words)?;
            for j in 0..n {
                slabs.push((buf.clone(), j * words as u32));
            }
        }
        Ok(Self {
            shape,
            layers: slabs,
            partials,
            #[cfg(test)]
            layer_words: words,
        })
    }
    #[cfg(test)]
    pub fn packed_rows(&self, ctx: &mut VkContext, visible: u32) -> Result<Vec<u32>> {
        let rows = visible.min(self.shape.capacity);
        let count = self.layer_words / u64::from(self.shape.capacity) * u64::from(rows);
        let total = count * u64::from(self.shape.layers);
        let snapshot = ctx.gpu.host(total)?;
        let mut b = ctx.record()?;
        for (i, (slab, base)) in self.layers.iter().enumerate() {
            b.copy(
                slab,
                &snapshot,
                4 * count,
                4 * u64::from(*base),
                4 * i as u64 * count,
            )?;
        }
        b.submit()?;
        snapshot.read(total as usize, 0)
    }
    pub fn append(
        &self,
        b: &mut Batch<'_>,
        layer: u32,
        input: &Buffer,
        count: u32,
        view: View<'_>,
        [offset, pitch]: [u32; 2],
    ) -> Result<()> {
        let (buf, base) = &self.layers[layer as usize];
        let Shape {
            d,
            heads,
            capacity,
            slots,
            sink,
            bits,
            ..
        } = self.shape;
        if count == 0
            || (view.kind == Kind::Step && (count > slots || view.step.is_none()))
            || (view.kind != Kind::Step
                && count > capacity - if view.start == 0 { 0 } else { sink })
            || 4 * (u64::from(offset) + u64::from(count - 1) * u64::from(pitch) + 2 * u64::from(d))
                > input.size()
        {
            return Err(invalid("KV append outside cache"));
        }
        b.dispatch(
            k("sirloin_attention", 0).bits(bits),
            bind![input, buf, None, None, view.step.map(|s| &s.control)],
            &[
                d,
                heads,
                capacity,
                slots,
                sink,
                view.start,
                0,
                0,
                view.kind as u32,
                offset,
                pitch,
                0,
                0,
                0,
                *base,
            ],
            [2 * heads, count, 1],
        )
    }
    pub fn attend(
        &self,
        b: &mut Batch<'_>,
        layer: u32,
        q: &Buffer,
        out: &Buffer,
        n: u32,
        view: View<'_>,
    ) -> Result<()> {
        self.attend_rows(b, layer, (q, 0), out, n, view)
    }
    /// A batched encoder still advances the FIFO one quantum at a time.
    /// Later writes must not evict keys needed by an earlier query, and
    /// each quantum must retain its own split-softmax partition.
    pub fn causal(
        &self,
        b: &mut Batch<'_>,
        layer: u32,
        qkv: &Buffer,
        out: &Buffer,
        n: u32,
        first: u32,
    ) -> Result<()> {
        let d = self.shape.d;
        for row in (0..n).step_by(16) {
            let len = (n - row).min(16);
            let view = View {
                reserved: first + row + 16,
                ..View::stream(Kind::Encoder, first + row, len)
            };
            self.append(b, layer, qkv, len, view, [(3 * row + 1) * d, 3 * d])?;
            self.attend_rows(b, layer, (qkv, row), out, len, view)?;
        }
        Ok(())
    }
    fn attend_rows(
        &self,
        b: &mut Batch<'_>,
        layer: u32,
        (q, row): (&Buffer, u32),
        out: &Buffer,
        n: u32,
        view: View<'_>,
    ) -> Result<()> {
        let (buf, base) = &self.layers[layer as usize];
        let Shape {
            d,
            heads,
            capacity,
            slots,
            sink,
            bits,
            ..
        } = self.shape;
        let View {
            kind,
            start,
            visible,
            reserved,
            step,
        } = view;
        if n == 0
            || visible == 0
            || reserved < visible
            || reserved - visible > capacity - sink
            || (kind == Kind::Step && step.is_none())
            || (kind == Kind::Encoder && reserved.saturating_sub(capacity) > start)
        {
            return Err(invalid("Invalid KV visibility"));
        }
        let bindings = bind![
            q,
            buf,
            step.map(|s| &s.ancestry),
            out,
            step.map(|s| &s.control),
            self.partials.as_ref()
        ];
        let mut push = [
            d,
            heads,
            capacity,
            slots,
            sink,
            start,
            visible,
            reserved,
            kind as u32,
            row * 3 * d,
            0,
            row * d,
            step.map_or(0, |s| s.width),
            step.map_or(0, |s| s.cache),
            *base,
            0,
            0,
            0,
            0,
            0,
        ];
        if !matches!(kind, Kind::Encoder | Kind::Cross) || d / heads != 64 {
            return b.dispatch(
                k("sirloin_attention", 1).bits(bits),
                bindings,
                &push,
                [heads, n, 1],
            );
        }
        let skip = reserved.saturating_sub(capacity);
        if visible <= skip || (kind == Kind::Encoder && visible.checked_sub(start) != Some(n)) {
            return Err(invalid("No visible keys in attention block"));
        }
        // Partition by keys only. Extending a draft must preserve the softmax
        // reduction order for queries already in the prefix.
        let keys = visible - skip;
        let max_parts = self.partials.as_ref().map_or(1, |p| {
            (p.size() / (4 * u64::from(heads) * PART_WORDS)) as u32
        });
        let span = keys.div_ceil(max_parts).next_multiple_of(16).max(128);
        let parts = keys.div_ceil(span);
        for first in (0..n).step_by(16) {
            push[15..].copy_from_slice(&[n, skip, first, span, parts]);
            b.dispatch(
                k("sirloin_attention", 3).bits(bits),
                bindings,
                &push,
                [heads, 1, parts],
            )?;
            if parts > 1 {
                b.dispatch(
                    k("sirloin_attention", 4).bits(bits),
                    bindings,
                    &push,
                    [heads, (n - first).min(16), 1],
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
