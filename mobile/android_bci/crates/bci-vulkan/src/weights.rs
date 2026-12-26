//! Verify the original byte stream in cached host memory, then scatter
//! code/scale/bias planes into independently addressable GPU shards.
use crate::{context::*, *};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, fs::File, ops::Index, os::unix::fs::FileExt};

pub(crate) const SLAB_LIMIT: u64 = 128 << 20;
const STRIP: usize = 4 << 20;
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Layout {
    Speech,
    Linear,
    MetalSimd,
}

pub(crate) struct Shard {
    pub buf: Buffer,
    pub first: u32,
    pub rows: u32,
}
pub(crate) struct Tensor {
    pub spec: TensorEntry,
    pub shards: Vec<Shard>,
}
impl Tensor {
    /// Only raw (validated unsharded) parameters are accessed this way.
    pub fn single(&self) -> &Buffer {
        debug_assert_eq!(self.shards.len(), 1);
        &self.shards[0].buf
    }
}
pub(crate) struct Weights(HashMap<String, Tensor>);
impl Index<&str> for Weights {
    type Output = Tensor;
    fn index(&self, key: &str) -> &Self::Output {
        &self.0[key]
    }
}
impl Weights {
    pub fn optional(&self, key: &str) -> Option<Buffer> {
        self.0.get(key).map(|t| t.single().clone())
    }
}

struct Reader {
    file: File,
    buf: Vec<u8>,
    pos: u64,
    hash: Sha256,
}
impl Reader {
    fn read(&mut self, dst: &mut [u8]) -> Result<()> {
        self.file.read_exact_at(dst, self.pos)?;
        self.hash.update(&*dst);
        self.pos += dst.len() as u64;
        Ok(())
    }
    fn pad_to(&mut self, next: u64) -> Result<()> {
        if next < self.pos || next - self.pos > 16384 {
            return Err(pack_error("Invalid weight padding or overlap"));
        }
        let mut padding = [0; 16384];
        self.read(&mut padding[..(next - self.pos) as usize])
    }
    fn send(&mut self, ctx: &mut VkContext, dst: &Buffer, offset: u64, n: u64) -> Result<()> {
        // read_exact_at is pread on Unix. Never read back or hash a BAR or
        // write-combined LPDDR mapping, even on a unified memory device.
        let mut copied = 0;
        while copied < n {
            let len = ((n - copied) as usize).min(self.buf.len());
            let chunk = &mut self.buf[..len];
            self.file.read_exact_at(chunk, self.pos)?;
            self.hash.update(&*chunk);
            ctx.fill(dst, offset + copied, chunk)?;
            copied += len as u64;
            self.pos += len as u64;
        }
        Ok(())
    }
}

/// The three byte counts per row. In each shard all code rows come first,
/// followed by all scale rows, followed by all binary16 biases.
pub(crate) fn planes(t: &TensorEntry, layout: Layout) -> Result<[u64; 3]> {
    let qwen = layout != Layout::Speech;
    let cols = u64::from(t.cols);
    let stride = cols.next_multiple_of(32);
    if t.raw {
        if t.group != 0 || (qwen && t.bits != 0) || (!qwen && !matches!(t.bits, 16 | 32)) {
            return Err(pack_error("Invalid raw parameter precision"));
        }
        return Ok([cols * if qwen || t.bits == 32 { 4 } else { 2 }, 0, 0]);
    }
    if !matches!(t.bits, 4 | 6 | 8 | 16) || (qwen && (cols % 32 != 0 || t.rows % 8 != 0)) {
        return Err(pack_error("Invalid packed tensor geometry"));
    }
    let group = if t.bits == 16 {
        0
    } else if t.bits == 8 && !qwen {
        stride as u32
    } else {
        32
    };
    if t.group != group {
        return Err(pack_error("Invalid packed tensor group size"));
    }
    let meta = if group == 0 {
        0
    } else {
        stride / u64::from(group) * if qwen && t.bits == 8 { 2 } else { 4 }
    };
    Ok([
        stride * u64::from(t.bits) / 8,
        meta,
        if qwen { 0 } else { 2 },
    ])
}

pub(crate) fn validate_directory(
    entries: &HashMap<String, TensorEntry>,
    size: u64,
    layout: Layout,
) -> Result<()> {
    // A 9B pack spans more than 4 GiB. File offsets stay u64 all the
    // way to pread. Only the independently bounded GPU shards use u32.
    if entries.is_empty()
        || entries.len() >= 4096
        || size == 0
        || size > i64::MAX as u64
        || (layout == Layout::Speech && size > u32::MAX as u64)
    {
        return Err(pack_error("Invalid tensor directory or weight size"));
    }
    let mut sorted = entries.iter().collect::<Vec<_>>();
    sorted.sort_unstable_by_key(|(_, t)| t.offset);
    let mut end = 0u64;
    for (name, t) in sorted {
        if !(1..=1048576).contains(&t.rows)
            || !(1..=65536).contains(&t.cols)
            || t.offset != end.next_multiple_of(256)
            || t.offset >= size
            || t.bytes == 0
            || t.bytes > size - t.offset
            || planes(t, layout)?.iter().sum::<u64>() * u64::from(t.rows) != t.bytes
        {
            return Err(pack_error(format!(
                "Bad alignment, tensor extent or byte count for {name}"
            )));
        }
        end = t.offset + t.bytes;
    }
    if end.next_multiple_of(16384) != size {
        return Err(pack_error("Invalid weight page padding"));
    }
    Ok(())
}

impl Weights {
    pub fn load(
        ctx: &mut VkContext,
        file: File,
        entries: &HashMap<String, TensorEntry>,
        size: u64,
        digest: &str,
        layout: Layout,
    ) -> Result<Self> {
        validate_directory(entries, size, layout)?;
        if file.metadata()?.len() != size {
            return Err(pack_error("Wrong weight file length"));
        }
        let mut reader = Reader {
            file,
            buf: vec![0; STRIP.min(size as usize)],
            pos: 0,
            hash: Sha256::new(),
        };
        let mut sorted = entries.iter().collect::<Vec<_>>();
        sorted.sort_unstable_by_key(|(_, t)| t.offset);
        let mut map = HashMap::with_capacity(entries.len());
        let limit = SLAB_LIMIT.min(ctx.gpu.caps.max_storage_buffer_range);
        for (name, t) in sorted {
            reader.pad_to(t.offset)?;
            let plane = planes(t, layout)?;
            let pitch = plane.iter().sum::<u64>();
            let pages = layout != Layout::Speech && matches!(name.as_str(), "vocab" | "lm_head");
            let step = if pages || t.bytes > limit {
                if t.raw || pitch * 512 > limit {
                    return Err(pack_error("Parameter cannot fit a Vulkan weight page"));
                }
                let max_rows = (limit / pitch / 512 * 512) as u32;
                if pages {
                    // Group contiguous pages for full-width vocabulary tiles.
                    max_rows.min(if t.cols >= 1024 { 16384 } else { 512 })
                } else {
                    max_rows
                }
            } else {
                t.rows
            };
            let mut shards = Vec::new();
            for first in (0..t.rows).step_by(step as usize) {
                let rows = step.min(t.rows - first);
                let n = pitch * u64::from(rows);
                let bytes = if pages { n.next_multiple_of(16384) } else { n };
                let buf = ctx.gpu.allocate(bytes, Memory::Weights)?;
                shards.push(Shard { buf, first, rows });
            }
            if layout == Layout::MetalSimd && !t.raw {
                let mut packed = Vec::new();
                let mut linear = Vec::new();
                for shard in &shards {
                    for start in (0..shard.rows).step_by(128) {
                        let rows = 128.min(shard.rows - start) as u64;
                        packed.resize((pitch * rows) as usize, 0);
                        linear.resize(packed.len(), 0);
                        reader.read(&mut packed)?;
                        unswizzle(&packed, &mut linear, t.bits, t.cols);
                        let (code, meta) = linear.split_at((rows * plane[0]) as usize);
                        ctx.fill(&shard.buf, u64::from(start) * plane[0], code)?;
                        if !meta.is_empty() {
                            ctx.fill(
                                &shard.buf,
                                u64::from(shard.rows) * plane[0] + u64::from(start) * plane[1],
                                meta,
                            )?;
                        }
                    }
                }
            } else {
                let mut base = 0;
                for length in plane {
                    if length == 0 {
                        continue;
                    }
                    for s in &shards {
                        reader.send(
                            ctx,
                            &s.buf,
                            base * u64::from(s.rows),
                            length * u64::from(s.rows),
                        )?;
                    }
                    base += length;
                }
            }
            map.insert(
                name.clone(),
                Tensor {
                    spec: t.clone(),
                    shards,
                },
            );
        }
        reader.pad_to(size)?;
        if format!("{:x}", reader.hash.finalize()) != digest {
            return Err(pack_error("Weight SHA-256 mismatch"));
        }
        Ok(Self(map))
    }
}

fn unswizzle(packed: &[u8], linear: &mut [u8], bits: u32, cols: u32) {
    let bits = bits as usize;
    let groups = cols as usize / 32;
    let params = match bits {
        16 => 0,
        8 => 1,
        _ => 2,
    };
    let tile = 32 * bits + 16 * params;
    let code_size = 4 * bits;
    let plane = packed.len() / tile * 32 * bits;
    linear.fill(0);
    for (i, src) in packed.chunks_exact(tile).enumerate() {
        for r in 0..8 {
            let group = (i / groups * 8 + r) * groups + i % groups;
            for j in 0..params {
                let from = 32 * bits + 2 * ((r / 2 * params + j) * 2 + r % 2);
                let to = plane + 2 * (group * params + j);
                linear[to..to + 2].copy_from_slice(&src[from..from + 2]);
            }
            let out = &mut linear[group * code_size..(group + 1) * code_size];
            for k in 0..32 {
                let lane = ((k & 4) << 5)
                    | ((r & 4) << 4)
                    | ((k & 3) << 4)
                    | ((r & 2) << 2)
                    | ((k >> 3) << 1)
                    | (r & 1);
                match bits {
                    16 => out[k * 2..k * 2 + 2].copy_from_slice(&src[lane * 2..lane * 2 + 2]),
                    8 => out[k] = src[lane],
                    _ => {
                        let mut q = (src[lane / 2] >> (4 * (lane % 2))) & 15;
                        if bits == 6 {
                            q |= ((src[128 + lane / 4] >> (2 * (lane % 4))) & 3) << 4;
                        }
                        let bit = k * bits;
                        out[bit / 8] |= q << (bit % 8);
                        if bit % 8 + bits > 8 {
                            out[bit / 8 + 1] |= q >> (8 - bit % 8);
                        }
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq)]
pub(crate) enum Projection {
    #[default]
    Auto,
    Warp,
    Tile,
    /// A decimated live U-Net stage stays below the cooperative tile
    /// per quantum, even when a preroll groups several quanta.
    PortableTile,
    Vocabulary,
}
#[derive(Clone, Copy, Default)]
pub(crate) enum Fusion {
    #[default]
    None,
    Residual,
    Gelu,
    RoundLogits,
}
#[derive(Clone, Copy, Default, PartialEq)]
#[repr(u32)]
pub(crate) enum Activation {
    #[default]
    Fp32,
    HalfInput,
    HalfOutput,
}

/// Only whole output-column tiles and whole K tiles. Token tails are
/// zero-padded in the shader. A Vulkan 1.3 device permits at least 65535 X groups.
pub(super) fn cooperative_shape(bits: u32, cols: u32, rows: u32) -> bool {
    matches!(bits, 4 | 8 | 16) && cols % 16 == 0 && rows % 16 == 0 && rows / 16 <= 65535
}
impl Activation {
    fn shader(self) -> &'static str {
        match self {
            Self::Fp32 => "gemv_gemm",
            Self::HalfInput => "gemv_gemm_half_in",
            Self::HalfOutput => "gemv_gemm_half_out",
        }
    }
}
#[derive(Clone, Copy, Default)]
pub(crate) struct Linear {
    pub order: Projection,
    pub fusion: Fusion,
    pub activation: Activation,
    pub x_offset: u32,
    pub y_offset: u32,
    pub first: u32,
    pub rows: u32,
}
impl Linear {
    fn cooperative(self, a: &TensorEntry, n: u32, out: u32, stride: u32) -> bool {
        matches!(self.order, Projection::Auto | Projection::Tile)
            && !matches!(self.fusion, Fusion::RoundLogits)
            && cooperative_shape(a.bits, a.cols, n)
            && (self.activation != Activation::HalfInput || self.x_offset % 2 == 0)
            && (self.activation != Activation::HalfOutput || (out | stride) % 2 == 0)
    }
    pub fn warm(self, ctx: &mut VkContext, t: &Tensor) -> Result<()> {
        let ops: &[u32] = match self.order {
            Projection::Auto => &[0, 1, 4],
            Projection::Warp => &[0],
            Projection::Tile | Projection::PortableTile => &[1, 4],
            Projection::Vocabulary => &[3],
        };
        for &op in ops {
            ctx.prewarm(
                k(self.activation.shader(), op)
                    .bits(t.spec.bits)
                    .fusion(self.fusion as u32),
            )?;
        }
        if ctx.features().coopmat_enabled && self.cooperative(&t.spec, t.spec.rows, 0, t.spec.rows)
        {
            ctx.prewarm(k("coopmat", 1).bits(t.spec.bits).fusion(self.fusion as u32))?;
        }
        Ok(())
    }
    pub fn run(
        self,
        b: &mut Batch<'_>,
        t: &Tensor,
        x: &Buffer,
        y: &Buffer,
        count: u32,
    ) -> Result<()> {
        let a = &t.spec;
        let first = self.first;
        let rows = if self.rows == 0 { a.rows } else { self.rows };
        let x_bytes = if self.activation == Activation::HalfInput {
            2
        } else {
            4
        };
        let y_bytes = if self.activation == Activation::HalfOutput {
            2
        } else {
            4
        };
        if a.raw
            || (self.activation != Activation::Fp32 && !b.features().fp16_activations)
            || (self.activation == Activation::HalfOutput && !matches!(self.fusion, Fusion::Gelu))
            || first >= a.rows
            || rows > a.rows - first
            || count == 0
            || x_bytes * (u64::from(self.x_offset) + u64::from(count) * u64::from(a.cols))
                > x.size()
            || y_bytes * (u64::from(self.y_offset) + u64::from(count) * u64::from(rows)) > y.size()
        {
            return Err(invalid("Invalid linear projection bounds"));
        }
        for s in &t.shards {
            let begin = first.max(s.first);
            let end = (first + rows).min(s.first + s.rows);
            if end <= begin {
                continue;
            }
            let n = end - begin;
            let out = self.y_offset + (begin - first);
            let shader = self.activation.shader();
            let (kernel, grid) =
                if b.features().coopmat_enabled && count >= 16 && self.cooperative(a, n, out, rows)
                {
                    (k("coopmat", 1), [n / 16, count.div_ceil(16), 1])
                } else if self.order == Projection::Warp
                    || (self.order == Projection::Auto && count <= 4)
                {
                    let quads = n.div_ceil(4);
                    (
                        k(shader, 0),
                        [quads.min(65535), count.div_ceil(4), quads.div_ceil(65535)],
                    )
                } else if self.order == Projection::Vocabulary {
                    (k(shader, 3), [n.div_ceil(32), count.div_ceil(4), 1])
                } else if count <= 16 {
                    (k(shader, 4), [n.div_ceil(32), 1, 1])
                } else {
                    (k(shader, 1), [n.div_ceil(64), count.div_ceil(64), 1])
                };
            b.dispatch(
                kernel.bits(a.bits).fusion(self.fusion as u32),
                bind![&s.buf, x, y, None, None, None, x],
                &[
                    a.cols,
                    s.rows,
                    count,
                    self.x_offset,
                    out,
                    rows,
                    begin - s.first,
                    n,
                    self.activation as u32,
                ],
                grid,
            )?;
        }
        Ok(())
    }
}
pub(crate) fn embedding(
    b: &mut Batch<'_>,
    t: &Tensor,
    tokens: &Buffer,
    pos: &Buffer,
    out: &Buffer,
    count: u32,
    control: Option<&Buffer>,
) -> Result<()> {
    for s in &t.shards {
        b.dispatch(
            k("gemv_gemm", 2).bits(t.spec.bits),
            bind![&s.buf, None, out, tokens, pos, control],
            &[
                t.spec.cols,
                s.rows,
                count,
                0,
                0,
                0,
                0,
                0,
                s.first,
                0,
                u32::from(control.is_some()),
            ],
            [t.spec.cols.div_ceil(32), count, 1],
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
