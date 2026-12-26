//! Whole-utterance FETTUCCINE. The order of calibration, smoothing, resizing,
//! and group normalization is part of the trained model.
use crate::kernels::{
    apply_affine, axpy, concatenate, select_day, sum32, whisper_gelu, Tensor, Weights,
};
use crate::kv::{Cross, KvBank, Storage};
use crate::whisper::Whisper;
use crate::{
    invalid, pack, pool, probe_cpu_capabilities, BackendCapabilities, DecodeOutput,
    FettuccineBackend, FettuccineManifest, FettuccinePreAdapterKind as Kind, ForcedLogitsResult,
    PackSource, Result, RuntimeConfig,
};
use std::time::Instant;

fn group_stat(x: &Tensor, start: usize, width: usize, mean: Option<f32>) -> f32 {
    #[cfg(target_arch = "aarch64")]
    if width % 4 == 0 {
        return sum32(&crate::arm::group_lanes(x, start, width, mean));
    }
    let mut sums = [0.; 32];
    let mut lane = 0;
    for row in x.data.chunks_exact(x.cols) {
        for &v in &row[start..start + width] {
            sums[lane] += mean.map_or(v, |m| (v - m) * (v - m));
            lane = (lane + 1) & 31;
        }
    }
    sum32(&sums)
}

fn group_norm(x: &mut Tensor, affine: &[f32], eps: f32) {
    let groups = 1 << x.cols.trailing_zeros().min(3); // gcd(8, channels)
    let width = x.cols / groups;
    let count = (x.rows * width) as f32;
    let mut stats = [(0.0, 0.0); 8];
    let grain = if x.data.len() < 8192 { groups } else { 1 };
    pool::chunks(&mut stats[..groups], grain, |first, part| {
        for (g, (mean, scale)) in part.iter_mut().enumerate() {
            let start = (first + g) * width;
            // Include the entire padded tail. Use a second pass over centered
            // samples to avoid catastrophic cancellation at small variances.
            *mean = group_stat(x, start, width, None) / count;
            *scale = 1.0 / (group_stat(x, start, width, Some(*mean)) / count + eps).sqrt();
        }
    });
    let cols = x.cols;
    let (weight, bias) = affine.split_at(cols);
    pool::chunks(&mut x.data, 32 * cols, |_, part| {
        for row in part.chunks_exact_mut(cols) {
            for (g, group) in row.chunks_exact_mut(width).enumerate() {
                let (mean, scale) = stats[g];
                let start = g * width;
                crate::kernels::normalize(
                    None,
                    group,
                    &weight[start..start + width],
                    &bias[start..start + width],
                    mean,
                    scale,
                );
            }
        }
    });
}

fn resize_offline(mut x: Tensor, capacity: usize) -> Tensor {
    if x.rows <= capacity {
        x.resize(capacity, x.cols);
        return x;
    }
    // PyTorch adaptive_avg_pool1d windows can overlap. Keep integer bounds
    // even for long trials where f32 no longer represents every bin.
    let mut pooled = Tensor::new(capacity, x.cols);
    for i in 0..capacity {
        let first = i * x.rows / capacity;
        let end = ((i + 1) * x.rows).div_ceil(capacity);
        let dst = pooled.row_mut(i);
        for t in first..end {
            axpy(1.0, x.row(t), dst);
        }
        for v in dst {
            *v /= (end - first) as f32;
        }
    }
    pooled
}

fn smooth(x: &Tensor, taps: &[f32], valid: &[bool]) -> Tensor {
    let mut out = Tensor::new(x.rows, x.cols);
    pool::chunks(&mut out.data, 32 * x.cols, |first, part| {
        for (t, row) in part.chunks_exact_mut(x.cols).enumerate() {
            let i = first / x.cols + t;
            // Applying the mask only before convolution leaks six bins into
            // right padding. Bias can also revive missing frames before smoothing.
            if !valid[i] {
                continue;
            }
            if i >= 6 && i + 6 < x.rows && valid[i - 6..i + 7].iter().all(|&v| v) {
                crate::kernels::smooth_window(
                    taps,
                    &x.data[(i - 6) * x.cols..(i + 7) * x.cols],
                    row,
                );
                continue;
            }
            for (k, &tap) in taps.iter().enumerate() {
                if i + k >= 6 && i + k - 6 < x.rows && valid[i + k - 6] {
                    axpy(tap, x.row(i + k - 6), row);
                }
            }
        }
    });
    out
}

fn pool_pairs(skip: &Tensor) -> Tensor {
    let mut x = Tensor::new(skip.rows / 2, skip.cols);
    for (i, row) in x.data.chunks_exact_mut(x.cols).enumerate() {
        let (a, b) = (skip.row(2 * i), skip.row(2 * i + 1));
        for (j, v) in row.iter_mut().enumerate() {
            *v = a[j].max(b[j]);
        }
    }
    x
}

fn upsample(mut projected: Tensor, rows: usize) -> Tensor {
    debug_assert_eq!(rows / 2, projected.rows);
    debug_assert_eq!(projected.cols % 2, 0);
    // ConvTranspose1d stores both phases contiguously. The 93->187 and
    // 187->375 steps each require one additional all-zero frame.
    projected.resize(rows, projected.cols / 2);
    projected
}

struct Adapter {
    kind: Kind,
    weights: Vec<f32>,
    bias: Vec<f32>,
    gain: Vec<f32>,
}

impl Adapter {
    fn new(kind: Kind, channels: usize, w: &[f32], b: &[f32], g: &[f32]) -> Result<Option<Self>> {
        let width = match kind {
            Kind::None => return Ok(None),
            Kind::Dense => channels,
            Kind::BlockDiagonal128 => 128,
        };
        if w.len() != channels * width
            || (!b.is_empty() && b.len() != channels)
            || (!g.is_empty() && g.len() != channels)
            || !w.iter().chain(b).chain(g).all(|x| x.is_finite())
        {
            return Err(invalid("Invalid offline calibration shape or value"));
        }
        Ok(Some(Self {
            kind,
            weights: w.to_vec(),
            bias: b.to_vec(),
            gain: g.to_vec(),
        }))
    }

    fn load(w: &Weights, name: &str, channels: usize, kind: Kind) -> Result<Option<Self>> {
        let read = |suffix| w.optional(&format!("{name}.{suffix}"));
        Self::new(kind, channels, read("weight"), read("bias"), read("gain"))
    }

    fn apply(&self, x: &mut Tensor, order: &[u32]) {
        let permutation = if self.kind == Kind::Dense { &[] } else { order };
        apply_affine(x, &self.weights, &self.bias, &self.gain, permutation);
    }
}

/// Bidirectional whole-trial decoding with a replaceable input calibration.
pub struct CpuFettuccineBackend {
    m: FettuccineManifest,
    model: Whisper,
    pre: Option<Adapter>,
    latent: Option<Adapter>,
    positions: Vec<f32>,
    days: Vec<f32>,
}

impl CpuFettuccineBackend {
    /// Open an offline validation pack. See [crate::open_fettuccine] for the boxed API.
    pub fn new(source: &PackSource, config: &RuntimeConfig) -> Result<Self> {
        let pack = pack::fettuccine(source)?;
        let m = pack.manifest;
        let w = Weights::new(&m.tensors, pack.weights, false, config.fast_int8)?;
        let pre = Adapter::load(
            &w,
            "pre_adapter",
            m.in_channels as usize,
            m.pre_adapter_kind,
        )?;
        let latent = if m.has_latent_adapter {
            Adapter::load(&w, "latent_adapter", m.d_model as usize, Kind::Dense)?
        } else {
            None
        };
        let model = Whisper::new(
            w,
            pack.tables.tokens,
            pack.tables.dec_pos,
            m.n_heads,
            (m.n_enc_layers, m.n_dec_layers),
            m.max_target_positions,
            true,
        );
        Ok(Self {
            m,
            model,
            pre,
            latent,
            positions: pack.tables.enc_pos,
            days: pack.tables.days,
        })
    }

    fn pair(&self, key: &str, mut x: Tensor) -> Tensor {
        let w = &self.model.w;
        for layer in 0..2 {
            let name = format!("{key}.{layer}");
            let mut windows = Tensor::new(x.rows, x.cols * 3);
            for i in 0..x.rows {
                let first = i.saturating_sub(1) * x.cols;
                let end = (i + 2).min(x.rows) * x.cols;
                let pos = if i == 0 { x.cols } else { 0 };
                windows.row_mut(i)[pos..pos + end - first].copy_from_slice(&x.data[first..end]);
            }
            x = w.linear(&name, &windows);
            group_norm(&mut x, w.raw(&format!("{name}.ln")), self.m.group_norm_eps);
            pool::chunks(&mut x.data, 16384, |_, part| {
                for v in part {
                    *v = whisper_gelu(*v);
                }
            });
        }
        x
    }

    fn encode(&self, spikes: &[f32], bins: u32, day: i32) -> Result<Tensor> {
        let m = &self.m;
        if m.adapter_day.is_some_and(|bound| bound != day) {
            return Err(invalid(format!(
                "FETTUCCINE trial day {day} does not match adapter_day"
            )));
        }
        let (bins, channels) = (bins as usize, m.in_channels as usize);
        if bins == 0
            || bins.checked_mul(channels) != Some(spikes.len())
            || day < -1
            || bins.checked_mul(m.capacity_bins as usize).is_none()
            || !spikes.iter().all(|x| x.is_finite())
        {
            return Err(invalid("Invalid offline trial shape, day, or spikes"));
        }
        let valid: Vec<_> = spikes
            .chunks_exact(channels)
            .map(|row| row.iter().any(|&v| v != -100.0))
            .collect();
        let mut x = Tensor::from_vec(bins, channels, spikes.to_vec());
        if let Some(pre) = &self.pre {
            pre.apply(&mut x, &m.channel_order);
        }
        let (blocks, bias) = select_day(&m.day_affines, &self.days, day);
        apply_affine(&mut x, blocks, bias, &[], &m.channel_order);
        let w = &self.model.w;
        x = resize_offline(
            smooth(&x, w.raw("smooth"), &valid),
            m.capacity_bins as usize,
        );
        let mut skips = Vec::with_capacity(4);
        for i in 0..4 {
            let skip = self.pair(&format!("down.{i}"), x);
            x = pool_pairs(&skip);
            skips.push(skip);
        }
        x = self.pair("mid", x);
        for (i, skip) in skips.into_iter().rev().enumerate() {
            x = upsample(w.linear(&format!("up.{i}"), &x), skip.rows);
            x = self.pair(&format!("refine.{i}"), concatenate(&skip, &x));
        }
        x = w.linear("project", &x);
        if let Some(latent) = &self.latent {
            latent.apply(&mut x, &[]);
        }
        pool::chunks(&mut x.data, 16384, |first, part| {
            for (v, pos) in part.iter_mut().zip(&self.positions[first..]) {
                *v = whisper_gelu(whisper_gelu(*v)) + pos;
            }
        });
        self.model.encoder(x, None)
    }

    fn source(&self, hidden: &Tensor) -> Result<Cross> {
        let m = &self.model;
        let mut bank = KvBank::new(
            m.dec_layers,
            m.heads,
            m.d / m.heads,
            hidden.rows,
            0,
            Storage::Float,
        )?;
        m.project_cross(hidden, &mut bank, 0)?;
        Ok(Cross::from_bank(&bank))
    }
}

impl FettuccineBackend for CpuFettuccineBackend {
    fn capabilities(&self) -> BackendCapabilities {
        probe_cpu_capabilities()
    }
    fn manifest(&self) -> &FettuccineManifest {
        &self.m
    }

    fn set_pre_adapter(
        &mut self,
        kind: Kind,
        weights: &[f32],
        bias: &[f32],
        gain: &[f32],
    ) -> Result<()> {
        self.pre = Adapter::new(kind, self.m.in_channels as usize, weights, bias, gain)?;
        Ok(())
    }

    fn clear_pre_adapter(&mut self) -> Result<()> {
        self.pre = None;
        Ok(())
    }

    fn decode_trial(
        &mut self,
        spikes: &[f32],
        bins: u32,
        day: i32,
        max_tokens: u32,
        beam: u32,
    ) -> Result<DecodeOutput> {
        let start = Instant::now();
        let cross = self.source(&self.encode(spikes, bins, day)?)?;
        let encoded = Instant::now();
        let budget = if max_tokens == 0 { 96 } else { max_tokens };
        let mut out = self.model.decoder(&cross, Storage::Float, false).search(
            &self.model.tokens.prefix,
            beam,
            budget,
            true,
            &[],
            None,
        )?;
        out.encode_ms = encoded.duration_since(start).as_secs_f64() * 1000.0;
        out.decode_ms = encoded.elapsed().as_secs_f64() * 1000.0;
        Ok(out)
    }

    fn probe_trial(
        &mut self,
        spikes: &[f32],
        bins: u32,
        day: i32,
        ids: &[i32],
    ) -> Result<ForcedLogitsResult> {
        let hidden = self.encode(spikes, bins, day)?;
        let cross = self.source(&hidden)?;
        let logits = self
            .model
            .decoder(&cross, Storage::Float, false)
            .forced(ids)?;
        Ok(ForcedLogitsResult {
            logits,
            encoder_hidden: hidden.data,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_window_group_norm_uses_gcd_and_includes_zero_padding() {
        for (cols, groups) in [(7, 1), (10, 2), (12, 4), (24, 8)] {
            let w = cols / groups;
            let mut a = Tensor::new(25, cols);
            for (i, v) in a.data[..19 * cols].iter_mut().enumerate() {
                *v = (i % 41) as f32 * 0.5 - 7.0;
            }
            let affine: Vec<_> = (0..cols * 2).map(|j| j as f32 * 0.125 - 1.0).collect();
            let src = a.clone();
            group_norm(&mut a, &affine, 1e-5);
            for g in 0..groups {
                let values: Vec<_> = src
                    .data
                    .chunks(cols)
                    .flat_map(|row| &row[g * w..g * w + w])
                    .map(|&x| f64::from(x))
                    .collect();
                let mean = values.iter().sum::<f64>() / values.len() as f64;
                let var =
                    values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / values.len() as f64;
                for (i, v) in values.iter().enumerate() {
                    let j = g * w + i % w;
                    let expected = (v - mean) / (var + 1e-5).sqrt() * affine[j] as f64
                        + affine[cols + j] as f64;
                    assert!((a.row(i / w)[j] as f64 - expected).abs() < 3e-6);
                }
            }
        }
    }

    #[test]
    fn parallel_group_norm_preserves_flat_lane_order_at_unet_widths() {
        for cols in [96, 192, 384, 768] {
            let width = cols / 8;
            let mut x = Tensor::new(113, cols);
            for (i, v) in x.data[..109 * cols].iter_mut().enumerate() {
                *v = (i % 71) as f32 * 0.0023 - 0.057;
            }
            let affine: Vec<_> = (0..2 * cols)
                .map(|i| (i % 13) as f32 * 0.17 - 1.0)
                .collect();
            let mut expected = x.clone();
            for g in 0..8 {
                let mut values = Vec::new();
                for row in x.data.chunks_exact(cols) {
                    values.extend_from_slice(&row[g * width..(g + 1) * width]);
                }
                let mean = sum32(&values) / values.len() as f32;
                let squares: Vec<_> = values.iter().map(|v| (v - mean) * (v - mean)).collect();
                let inv = 1.0 / (sum32(&squares) / values.len() as f32 + 1e-5).sqrt();
                for row in expected.data.chunks_exact_mut(cols) {
                    for j in g * width..(g + 1) * width {
                        row[j] = (row[j] - mean) * inv * affine[j] + affine[cols + j];
                    }
                }
            }
            group_norm(&mut x, &affine, 1e-5);
            assert_eq!(x.data, expected.data, "group width {width}");
        }
    }

    #[test]
    fn integer_pooling_short_pad_and_odd_transpose_extents() {
        let ramp = |n| Tensor::from_vec(n, 1, (0..n).map(|i| i as f32).collect());
        let x = resize_offline(ramp(1723), 1500);
        for (i, &v) in x.data.iter().enumerate() {
            let first = (i as f64 * 1723.0 / 1500.0).floor();
            let last = ((i + 1) as f64 * 1723.0 / 1500.0).ceil() - 1.0;
            assert_eq!(v, ((first + last) / 2.0) as f32);
        }
        let mut skip = resize_offline(ramp(319), 1500);
        assert_eq!(&skip.data[318..321], &[318.0, 0.0, 0.0]);
        for rows in [750, 375, 187, 93] {
            skip = pool_pairs(&skip);
            assert_eq!(skip.rows, rows);
        }
        let mut n = 93;
        for rows in [187, 375, 750, 1500] {
            let x = upsample(Tensor::from_vec(n, 4, vec![1.0; n * 4]), rows);
            assert_eq!((x.rows, x.cols), (rows, 2));
            assert!(x.data[..4 * n].iter().all(|&x| x == 1.0));
            if rows % 2 == 1 {
                assert_eq!(x.row(rows - 1), &[0.0, 0.0]);
            }
            n = rows;
        }
    }

    #[test]
    fn acausal_smoothing_masks_before_and_after_convolution() {
        let mut x = Tensor::from_vec(15, 1, vec![99.0; 15]);
        let mut valid = [false; 15];
        for (i, v) in [(2, 2.0), (8, 1.0)] {
            valid[i] = true;
            x.data[i] = v;
        }
        let taps: Vec<_> = (1..=13).map(|v| v as f32).collect();
        let y = smooth(&x, &taps, &valid);
        assert_eq!(y.data[2], 27.0);
        assert_eq!(y.data[8], 9.0);
        assert_eq!(y.data.iter().filter(|&&v| v != 0.0).count(), 2);
        assert_eq!(&y.data[9..], &[0.0; 6]);
    }
}
