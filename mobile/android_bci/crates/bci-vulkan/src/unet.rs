//! Shared U-Net dispatch graph. Causal arrivals retain a per-layer halo;
//! offline normalization and revision windows consume the whole sequence.
use crate::{
    context::*,
    weights::{Linear, Projection, Tensor, Weights},
    *,
};
use half::f16;
use std::{collections::HashMap, sync::Arc};

#[derive(Clone)]
pub(crate) struct Calibration {
    pub weight: Buffer,
    pub bias: Buffer,
}
impl Calibration {
    pub fn new(gpu: &Arc<Device>, blocks: &[f32], bias: &[f32], fp32: bool) -> Result<Self> {
        if bias.is_empty()
            || blocks.len() != 128 * bias.len()
            || blocks
                .iter()
                .chain(bias)
                .any(|v| !v.is_finite() || (!fp32 && v.abs() >= 65520.))
        {
            return Err(invalid("Invalid calibration matrix, bias or precision"));
        }
        let (weight, bias) = if fp32 {
            (gpu.upload(blocks)?, gpu.upload(bias)?)
        } else {
            let weights = blocks
                .iter()
                .map(|&v| f16::from_f32(v).to_bits())
                .collect::<Vec<_>>();
            let bias = bias
                .iter()
                .map(|&v| f16::from_f32(v).to_f32())
                .collect::<Vec<_>>();
            (gpu.upload(&weights)?, gpu.upload(&bias)?)
        };
        Ok(Self { weight, bias })
    }
    pub fn day(
        gpu: &Arc<Device>,
        spec: &DayAffinesSpec,
        values: &[f32],
        day: i32,
        offline: bool,
    ) -> Result<Option<Self>> {
        if day < -1 {
            return Err(invalid("Invalid recording day"));
        }
        let c = spec.channel_order.len();
        if let Some(i) = spec.day_ids.iter().position(|&v| v == day) {
            let first = i * c * 129;
            let coeff = values
                .get(first..first + 129 * c)
                .ok_or_else(|| pack_error("Truncated day calibration"))?;
            let (blocks, bias) = coeff.split_at(128 * c);
            return Self::new(gpu, blocks, bias, offline || spec.fp32).map(Some);
        }
        if offline {
            return Ok(None);
        }
        let mut identity = vec![0.; c * 128];
        for i in 0..c {
            identity[i * 128 + i % 128] = 1.;
        }
        Self::new(gpu, &identity, &vec![0.; c], spec.fp32).map(Some)
    }
}

pub(crate) fn validity(x: &[f32], n: u32, channels: u32, causal: bool) -> Result<Vec<u32>> {
    if n == 0 || x.len() != n as usize * channels as usize {
        return Err(invalid("Incorrect neural input length"));
    }
    let mut valid = vec![0; n as usize];
    for (j, &v) in x.iter().enumerate() {
        if !v.is_finite() || (causal && v.abs() >= 65520.) {
            return Err(invalid("Nonfinite spike or binary16 overflow"));
        }
        valid[j / channels as usize] |= u32::from(v != -100.);
    }
    Ok(valid)
}

pub(crate) fn group_norm(
    b: &mut Batch<'_>,
    scale_bias: &Buffer,
    x: &Buffer,
    y: &Buffer,
    width: u32,
    n: u32,
    eps: f32,
) -> Result<()> {
    // gcd(width, 8) groups, each reduced by one 128-invocation workgroup.
    let groups = 1u32 << width.trailing_zeros().min(3);
    b.dispatch(
        k("fettuccine_unet", 4),
        bind![x, scale_bias, None, y],
        &[width, n, groups, eps.to_bits(), 1],
        [groups, 1, 1],
    )
}

pub(crate) fn layer_norm(
    b: &mut Batch<'_>,
    t: &Tensor,
    x: &Buffer,
    y: &Buffer,
    n: u32,
    gelu: bool,
    first: u32,
) -> Result<()> {
    let c = t.spec.cols;
    if !t.spec.raw
        || t.spec.bits != 16
        || t.spec.rows != 2
        || u64::from(first + n) * u64::from(c) * 4 > x.size()
        || u64::from(n) * u64::from(c) * 4 > y.size()
    {
        return Err(invalid("Invalid LayerNorm extent"));
    }
    b.dispatch(
        k("sirloin_frontend", 3),
        bind![x, t.single(), None, y],
        &[c, u32::from(gelu), first * c],
        [n, 1, 1],
    )
}

pub(crate) struct History {
    pub samples: Buffer,
    pub halos: HashMap<String, Buffer>,
}
impl History {
    pub fn new(gpu: &Arc<Device>, c: u32) -> Result<Self> {
        Ok(Self {
            samples: gpu.floats(7 * c)?,
            halos: HashMap::new(),
        })
    }
    pub fn clear(&self, b: &mut Batch<'_>) -> Result<()> {
        b.zero(&self.samples)?;
        for v in self.halos.values() {
            b.zero(v)?;
        }
        Ok(())
    }
}
struct Signal {
    data: Buffer,
    n: u32,
    c: u32,
}
enum Stage<'a> {
    Down(u32),
    Mid,
    Refine(u32, &'a Signal),
}
pub(crate) struct Unet {
    depth: u32,
    offline: bool,
    stationary: bool,
    eps: f32,
    window: Option<Buffer>,
    conv: Option<Buffer>,
    temp: Option<Buffer>,
    up: Option<Buffer>,
    output: Option<Buffer>,
    skips: Vec<Option<Buffer>>,
}
fn scratch(gpu: &Arc<Device>, buf: &mut Option<Buffer>, words: u64) -> Result<Buffer> {
    if let Some(existing) = buf.as_ref().filter(|b| b.size() >= words * 4) {
        return Ok(existing.clone());
    }
    let new = gpu.floats(words)?;
    *buf = Some(new.clone());
    Ok(new)
}
impl Unet {
    pub fn new(
        ctx: &mut VkContext,
        w: &Weights,
        depth: usize,
        offline: bool,
        stationary: bool,
        eps: f32,
    ) -> Result<Self> {
        let tile = Linear {
            order: Projection::Tile,
            ..Default::default()
        };
        for i in 0..depth {
            tile.warm(ctx, &w[&format!("up.{i}")])?;
            for part in ["down", "refine"] {
                for l in 0..2 {
                    tile.warm(ctx, &w[&format!("{part}.{i}.{l}")])?;
                }
            }
        }
        tile.warm(ctx, &w["mid.0"])?;
        tile.warm(ctx, &w["mid.1"])?;
        Linear::default().warm(ctx, &w["project"])?;
        Ok(Self {
            depth: depth as u32,
            offline,
            stationary,
            eps,
            window: None,
            conv: None,
            temp: None,
            up: None,
            output: None,
            skips: vec![None; depth],
        })
    }
    fn pair(
        &mut self,
        b: &mut Batch<'_>,
        w: &Weights,
        mut x: Signal,
        mut history: Option<&mut History>,
        stage: Stage<'_>,
    ) -> Result<Signal> {
        let (name, level, skip) = match stage {
            Stage::Down(i) => (format!("down.{i}"), i, None),
            Stage::Mid => ("mid".to_string(), self.depth, None),
            Stage::Refine(i, skip) => (format!("refine.{i}"), self.depth - 1 - i, Some(skip)),
        };
        for layer in 0..2 {
            let key = format!("{name}.{layer}");
            let weight = &w[&key];
            let norm = &w[&format!("{key}.ln")];
            let c = weight.spec.cols / 3;
            let width = weight.spec.rows;
            let previous = skip.filter(|_| layer == 0);
            let decimate =
                !self.offline && !self.stationary && skip.is_none() && level > 0 && layer == 0;
            let n = previous.map_or(if decimate { x.n / 2 } else { x.n }, |s| s.n);
            if n == 0
                || c != if previous.is_some() { 2 * x.c } else { x.c }
                || previous.is_some_and(|v| v.c != x.c)
            {
                return Err(invalid("Invalid U-Net channels or rows"));
            }
            let windows = scratch(b.gpu(), &mut self.window, u64::from(n) * u64::from(c) * 3)?;
            let conv = scratch(b.gpu(), &mut self.conv, u64::from(n) * u64::from(width))?;
            let dst = if layer == 1 && matches!(stage, Stage::Down(_)) {
                &mut self.skips[level as usize]
            } else {
                &mut self.temp
            };
            let output = scratch(b.gpu(), dst, u64::from(n) * u64::from(width))?;
            let bypass = previous.map(|s| &s.data);
            if self.offline {
                // The transposed result can be one frame shorter than its
                // skip. Supply both lengths to the right-padding kernel.
                b.dispatch(
                    k("fettuccine_unet", 3),
                    bind![&x.data, None, bypass, &windows],
                    &[c, n, u32::from(previous.is_some()), x.n],
                    [c.div_ceil(32), n, 1],
                )?;
            } else {
                let dilation = if self.stationary { 1 << level } else { 1 };
                let mode = if previous.is_some() {
                    if self.stationary {
                        2
                    } else {
                        3
                    }
                } else {
                    u32::from(decimate)
                };
                let halo = if let Some(h) = history.as_deref_mut() {
                    if !h.halos.contains_key(&key) {
                        let new = b.gpu().floats(2 * dilation * c)?;
                        b.zero(&new)?;
                        h.halos.insert(key.clone(), new);
                    }
                    h.halos.get(&key)
                } else {
                    None
                };
                let (kernel, groups) = if halo.is_some() {
                    ("sirloin_frontend", 1)
                } else {
                    ("sirloin_revision", n)
                };
                b.dispatch(
                    k(kernel, 2),
                    bind![&x.data, None, bypass, &windows, halo],
                    &[c, n, dilation, mode],
                    [c.div_ceil(32), groups, 1],
                )?;
            }
            // The short live levels and long revisions use the same FMA order.
            Linear {
                order: if history.is_some() && !self.stationary && level > 0 {
                    Projection::PortableTile
                } else {
                    Projection::Tile
                },
                ..Default::default()
            }
            .run(b, weight, &windows, &conv, n)?;
            if self.offline {
                group_norm(b, norm.single(), &conv, &output, width, n, self.eps)?;
            } else {
                layer_norm(b, norm, &conv, &output, n, true, 0)?;
            }
            x = Signal {
                data: output,
                n,
                c: width,
            };
        }
        Ok(x)
    }
    pub fn run(
        &mut self,
        b: &mut Batch<'_>,
        w: &Weights,
        input: Buffer,
        n: u32,
        c: u32,
        mut live: Option<&mut History>,
    ) -> Result<Buffer> {
        if live.is_some() && (self.offline || n == 0 || n % 16 != 0) {
            return Err(invalid("Invalid live U-Net quantum"));
        }
        let mut x = Signal { data: input, n, c };
        let mut skips = Vec::with_capacity(self.depth as usize);
        for level in 0..self.depth {
            if live.is_none() && level != 0 {
                b.split()?;
            }
            x = self.pair(b, w, x, live.as_deref_mut(), Stage::Down(level))?;
            skips.push(Signal {
                data: x.data.clone(),
                n: x.n,
                c: x.c,
            });
            if self.offline {
                let dst = scratch(b.gpu(), &mut self.temp, u64::from(x.n / 2) * u64::from(x.c))?;
                b.dispatch(
                    k("fettuccine_unet", 5),
                    bind![&x.data, None, None, &dst],
                    &[x.c],
                    [x.c.div_ceil(32), x.n / 2, 1],
                )?;
                x = Signal {
                    data: dst,
                    n: x.n / 2,
                    c: x.c,
                };
            }
        }
        if live.is_none() {
            b.split()?;
        }
        x = self.pair(b, w, x, live.as_deref_mut(), Stage::Mid)?;
        for j in 0..self.depth {
            if live.is_none() {
                b.split()?;
            }
            let weight = &w[&format!("up.{j}")];
            let up = scratch(
                b.gpu(),
                &mut self.up,
                u64::from(x.n) * u64::from(weight.spec.rows),
            )?;
            Linear {
                order: if live.is_some() && !self.stationary {
                    Projection::PortableTile
                } else {
                    Projection::Tile
                },
                ..Default::default()
            }
            .run(b, weight, &x.data, &up, x.n)?;
            let phases = if self.offline { 2 } else { 1 };
            x = Signal {
                data: up,
                n: x.n * phases,
                c: weight.spec.rows / phases,
            };
            x = self.pair(
                b,
                w,
                x,
                live.as_deref_mut(),
                Stage::Refine(j, &skips[(self.depth - j - 1) as usize]),
            )?;
        }
        let t = &w["project"];
        let out = scratch(
            b.gpu(),
            &mut self.output,
            u64::from(x.n) * u64::from(t.spec.rows),
        )?;
        Linear::default().run(b, t, &x.data, &out, x.n)?;
        Ok(out)
    }
}
