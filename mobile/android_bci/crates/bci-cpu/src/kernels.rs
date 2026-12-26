//! Arithmetic shared by the three models. The reduction tree is part of
//! the packed format: changing it can flip a subsequent binary16 rounding.
use crate::{npz, pack::WeightBytes, pool, DayAffinesSpec, Result, TensorEntry};
use half::f16;
use std::cell::RefCell;
use std::collections::HashMap;

#[inline]
pub(crate) fn half(x: f32) -> f32 {
    f16::from_f32(x).to_f32()
}

#[inline]
pub(crate) fn read_half(data: &[u8], at: usize) -> f32 {
    f16::from_le_bytes([data[at], data[at + 1]]).to_f32()
}

#[inline]
pub(crate) fn shader_exp(x: f32) -> f32 {
    f64::from(x * std::f32::consts::LOG2_E).exp2() as f32
}

#[inline]
pub(crate) fn gelu(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 with the coefficients rounded to FP32.
    let a = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * a);
    let poly = ((((1.061_405_4 * t - 1.453_152_1) * t + 1.421_413_8) * t - 0.284_496_72) * t
        + 0.254_829_6)
        * t;
    let e = poly * shader_exp(-a * a);
    x * if x < 0.0 { 0.5 * e } else { 1.0 - 0.5 * e }
}

// The speech reference uses libm's single-precision erf for offline Whisper.
#[link(name = "m")]
extern "C" {
    fn erff(x: f32) -> f32;
}

#[inline]
pub(crate) fn whisper_gelu(x: f32) -> f32 {
    // SAFETY: erff takes a scalar and has no pointer or state preconditions.
    0.5 * x * (1.0 + unsafe { erff(std::f32::consts::FRAC_1_SQRT_2 * x) })
}

#[derive(Clone, Default, Debug)]
pub(crate) struct Tensor {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}
impl Tensor {
    pub fn new(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        assert_eq!(rows * cols, data.len());
        Self { rows, cols, data }
    }
    pub fn resize(&mut self, rows: usize, cols: usize) {
        self.data.resize(rows * cols, 0.0);
        self.rows = rows;
        self.cols = cols;
    }
    #[inline]
    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }
    #[inline]
    pub fn row_mut(&mut self, i: usize) -> &mut [f32] {
        &mut self.data[i * self.cols..(i + 1) * self.cols]
    }
    pub fn slice(&self, start: usize, count: usize) -> Self {
        Self::from_vec(
            count,
            self.cols,
            self.data[start * self.cols..(start + count) * self.cols].to_vec(),
        )
    }
    pub fn add(&mut self, other: &Self) {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        axpy(1.0, &other.data, &mut self.data);
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) use crate::arm::{axpy, dot, normalize, smooth_window};

#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn normalize(
    src: Option<&[f32]>,
    out: &mut [f32],
    gain: &[f32],
    bias: &[f32],
    mean: f32,
    inv: f32,
) {
    for (i, v) in out.iter_mut().enumerate() {
        let x = src.map_or(*v, |s| s[i]);
        *v = (x - mean) * inv * gain[i] + bias[i];
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn smooth_window(taps: &[f32], input: &[f32], out: &mut [f32]) {
    for (&tap, row) in taps.iter().zip(input.chunks_exact(out.len())) {
        axpy(tap, row, out);
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0, |sum, (&a, &b)| sum + a * b)
}

#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn axpy(scale: f32, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), y.len());
    for (&a, b) in x.iter().zip(y) {
        *b += scale * a;
    }
}

pub(crate) fn sum32(values: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    let mut sums = crate::arm::sum_lanes(values);
    #[cfg(not(target_arch = "aarch64"))]
    let mut sums = [0.0; 32];
    #[cfg(not(target_arch = "aarch64"))]
    for (i, &v) in values.iter().enumerate() {
        sums[i % 32] += v;
    }
    for span in [16, 8, 4, 2, 1] {
        for i in 0..span {
            sums[i] += sums[i + span];
        }
    }
    sums[0]
}

fn lane_sum(mut sums: [f32; 32]) -> f32 {
    for step in [1, 2, 4, 8, 16] {
        for i in (0..32).step_by(2 * step) {
            sums[i] += sums[i + step];
        }
    }
    sums[0]
}

#[inline]
fn dot4(a: &[f32], b: &[f32]) -> f32 {
    (a[0] * b[0] + a[1] * b[1]) + (a[2] * b[2] + a[3] * b[3])
}

fn token_dot(x: &[f32], w: &[f32], bits: u32) -> f32 {
    let shift = if bits < 8 { 3 } else { 2 };
    let mut sums = [0.0; 32];
    #[cfg(target_arch = "aarch64")]
    let mut i = crate::arm::token_lanes(x, w, shift, &mut sums);
    #[cfg(not(target_arch = "aarch64"))]
    let mut i = 0;
    while i + 4 <= x.len() {
        sums[(i >> shift) & 31] += dot4(&x[i..], &w[i..]);
        i += 4;
    }
    for j in i..x.len() {
        sums[(j >> shift) & 31] += x[j] * w[j];
    }
    lane_sum(sums)
}

fn moments(x: &[f32]) -> (f32, f32) {
    #[cfg(target_arch = "aarch64")]
    if x.len() % 4 == 0 {
        let mean = lane_sum(crate::arm::norm_lanes(x, None)) / x.len() as f32;
        let variance = lane_sum(crate::arm::norm_lanes(x, Some(mean))) / x.len() as f32;
        return (mean, 1. / (variance + 1e-5).sqrt());
    }
    let mut sums = [0.0; 32];
    let aligned = x.len() % 4 == 0;
    if aligned {
        for i in (0..x.len().min(128)).step_by(4) {
            let mut v = [0.0; 4];
            for j in (i..x.len()).step_by(128) {
                for k in 0..4 {
                    v[k] += x[j + k];
                }
            }
            sums[i / 4] = (v[0] + v[1]) + (v[2] + v[3]);
        }
    } else {
        for (i, &v) in x.iter().enumerate() {
            sums[i % 32] += v;
        }
    }
    let mean = lane_sum(sums) / x.len() as f32;
    let mut squares = [0.0; 32];
    if aligned {
        for (i, v) in x.chunks(4).enumerate() {
            let z = [v[0] - mean, v[1] - mean, v[2] - mean, v[3] - mean];
            squares[i % 32] += dot4(&z, &z);
        }
    } else {
        for (i, &v) in x.iter().enumerate() {
            let z = v - mean;
            squares[i % 32] += z * z;
        }
    }
    (
        mean,
        1.0 / (lane_sum(squares) / x.len() as f32 + 1.0e-5).sqrt(),
    )
}

pub(crate) fn softmax(x: &mut [f32], offline: bool) {
    #[cfg(target_arch = "aarch64")]
    let high = crate::arm::peak(x);
    #[cfg(not(target_arch = "aarch64"))]
    let high = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for v in x.iter_mut() {
        *v = if offline {
            (*v - high).exp()
        } else {
            shader_exp(*v - high)
        };
    }
    let inv = 1.0 / sum32(x);
    for v in x {
        *v *= inv;
    }
}

pub(crate) struct Gemm<'a> {
    pub a: &'a [f32],
    pub lda: usize,
    pub b: &'a [f32],
    pub ldb: usize,
    pub k: usize,
    pub n: usize,
    pub scale: f32,
    pub accumulate: bool,
}
impl Gemm<'_> {
    fn run(&self, out: &mut [&mut [f32]], col: usize, _fixed16: bool) {
        #[cfg(target_vendor = "apple")]
        if self.k % 8 == 0 && self.n >= 16 {
            return crate::apple::product(self, out, col, true, _fixed16);
        }
        #[cfg(target_arch = "aarch64")]
        crate::arm::gemm(self, out, col);
        #[cfg(not(target_arch = "aarch64"))]
        self.scalar(out, col);
    }
    #[cfg(any(test, not(target_arch = "aarch64")))]
    fn scalar(&self, out: &mut [&mut [f32]], col: usize) {
        for (i, row) in out.iter_mut().enumerate() {
            for j in 0..self.n {
                let mut acc = 0.0;
                for k in 0..self.k {
                    acc = self.a[i * self.lda + k].mul_add(self.b[j * self.ldb + k], acc);
                }
                row[col + j] = acc * self.scale + if self.accumulate { row[col + j] } else { 0.0 };
            }
        }
    }
}

pub(crate) struct Weights {
    entries: HashMap<String, TensorEntry>,
    data: WeightBytes,
    raw: HashMap<String, Vec<f32>>,
    qwen: bool,
    fast_int8: bool,
}
impl Weights {
    pub(crate) fn set_fast_int8(&mut self, enabled: bool) {
        self.fast_int8 = enabled;
    }

    pub fn new(
        entries: &HashMap<String, TensorEntry>,
        data: WeightBytes,
        qwen: bool,
        fast_int8: bool,
    ) -> Result<Self> {
        let mut raw = HashMap::new();
        for (name, t) in entries.iter().filter(|(_, t)| t.raw) {
            let span = &data[t.offset as usize..(t.offset + t.bytes) as usize];
            raw.insert(name.clone(), npz::floats(span, t.bits != 16)?);
        }
        Ok(Self {
            entries: entries.clone(),
            data,
            raw,
            qwen,
            fast_int8,
        })
    }
    pub fn matrix(&self, name: &str) -> Matrix<'_> {
        let spec = &self.entries[name];
        Matrix {
            spec,
            data: &self.data[spec.offset as usize..(spec.offset + spec.bytes) as usize],
            qwen: self.qwen,
            classifier: false,
            reduction: Reduction::Auto,
            fast_int8: self.fast_int8 && (name == "vocab" || name.starts_with("dec.")),
        }
    }
    pub fn raw(&self, name: &str) -> &[f32] {
        &self.raw[name]
    }
    pub fn optional(&self, name: &str) -> &[f32] {
        self.raw.get(name).map_or(&[], Vec::as_slice)
    }
    pub fn linear(&self, name: &str, x: &Tensor) -> Tensor {
        self.matrix(name).apply(x)
    }
    pub fn unet(&self, name: &str, x: &Tensor, quantum_rows: usize) -> Tensor {
        let mut m = self.matrix(name);
        if quantum_rows < 8 {
            m.reduction = Reduction::SmallQuantum;
        }
        m.apply(x)
    }
    pub fn norm(&self, name: &str, x: &Tensor, activate: bool) -> Tensor {
        let (scale, bias) = self.raw(name).split_at(x.cols);
        let mut y = Tensor::new(x.rows, x.cols);
        pool::chunks(
            &mut y.data,
            (16384 / x.cols).max(1) * x.cols,
            |first, part| {
                for (a, b) in x.data[first..]
                    .chunks_exact(x.cols)
                    .zip(part.chunks_exact_mut(x.cols))
                {
                    let (mean, inv) = moments(a);
                    normalize(Some(a), b, scale, bias, mean, inv);
                    if activate {
                        for v in b {
                            *v = gelu(*v);
                        }
                    }
                }
            },
        );
        y
    }
}

// Preserve the ordinary arithmetic for both low-resolution U-Net quanta
// and speculative decoder tokens. Only the latter emulate individual GEMVs.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Reduction {
    Auto,
    SmallQuantum,
    SingleSteps,
}

#[derive(Clone, Copy)]
pub(crate) struct Matrix<'a> {
    pub spec: &'a TensorEntry,
    data: &'a [u8],
    qwen: bool,
    pub classifier: bool,
    pub fast_int8: bool,
    reduction: Reduction,
}

thread_local! {
    // Only a bounded panel, including for the 248k-row language model head.
    static PANEL: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

// Split each row into disjoint column ranges so workers can reuse packed
// weights across every query without synchronizing individual writes.
fn columns(out: &mut Tensor, grain: usize, f: impl Fn(usize, &mut [&mut [f32]]) + Sync) {
    let span = out.cols.div_ceil(grain).div_ceil(4) * grain;
    let mut strips: Vec<_> = (0..out.cols.div_ceil(span))
        .map(|_| Vec::with_capacity(out.rows))
        .collect();
    for row in out.data.chunks_exact_mut(out.cols) {
        for (strip, values) in strips.iter_mut().zip(row.chunks_mut(span)) {
            strip.push(values);
        }
    }
    pool::chunks(&mut strips, 1, |first, group| {
        for (i, strip) in group.iter_mut().enumerate() {
            f((first + i) * span, strip);
        }
    });
}

fn dequant(src: &[u8], dst: &mut [f32], bits: u32, scale: f32, lo: f32) {
    #[cfg(target_arch = "aarch64")]
    let prefix = crate::arm::unpack_prefix(src, dst, bits, scale, lo);
    #[cfg(not(target_arch = "aarch64"))]
    let prefix = 0;
    for (i, v) in dst.iter_mut().enumerate().skip(prefix) {
        *v = match bits {
            16 => read_half(src, 2 * i),
            8 => half((src[i] as i8 as f32).mul_add(scale, lo)),
            4 => half((((src[i / 2] >> (4 * (i % 2))) & 15) as f32).mul_add(scale, lo)),
            6 => {
                let (byte, shift) = (6 * i / 8, 6 * i % 8);
                let mut code = src[byte] >> shift;
                if shift + 6 > 8 {
                    code |= src[byte + 1] << (8 - shift);
                }
                half(((code & 63) as f32).mul_add(scale, lo))
            }
            _ => unreachable!("validated quantization mode"),
        }
    }
}

impl Matrix<'_> {
    /// A group of independently predicted tokens has to keep the same
    /// reduction tree as individual GEMVs, even across the GEMM threshold.
    pub fn for_steps(mut self, steps: bool) -> Self {
        if steps {
            self.reduction = Reduction::SingleSteps;
        }
        self
    }

    fn stride(self) -> usize {
        let cols = self.spec.cols as usize;
        if self.qwen || self.spec.raw {
            cols
        } else {
            cols.next_multiple_of(32)
        }
    }
    fn row_bytes(self) -> usize {
        self.stride()
            * if self.spec.bits == 0 {
                32
            } else {
                self.spec.bits as usize
            }
            / 8
    }
    pub fn codes(&self, row: usize) -> &[u8] {
        let bytes = self.row_bytes();
        &self.data[row * bytes..(row + 1) * bytes]
    }
    fn params(&self) -> &[u8] {
        &self.data[self.row_bytes() * self.spec.rows as usize..]
    }
    #[cfg(target_arch = "aarch64")]
    pub(crate) fn row_metadata(&self, row: usize) -> (&[u8], usize) {
        if self.spec.bits == 16 {
            return (&[], 0);
        }
        let (step, len) = match self.spec.bits {
            8 if !self.qwen => (0, 4),
            8 => (2, self.stride() / 16),
            _ => (4, self.stride() / 8),
        };
        (&self.params()[row * len..(row + 1) * len], step)
    }
    pub fn group(self, row: usize, group: usize) -> (f32, f32) {
        let meta = self.params();
        if self.spec.bits == 8 && !self.qwen {
            return (read_half(meta, row * 4), 0.0);
        }
        let index = row * (self.stride() / 32) + group;
        if self.spec.bits == 8 {
            (read_half(meta, 2 * index), 0.0)
        } else {
            (read_half(meta, 4 * index), read_half(meta, 4 * index + 2))
        }
    }
    pub fn bias(self, row: usize) -> f32 {
        if self.qwen || self.spec.raw {
            return 0.0;
        }
        let groups = self
            .stride()
            .checked_div(self.spec.group as usize)
            .unwrap_or(0);
        read_half(
            self.params(),
            self.spec.rows as usize * groups * 4 + 2 * row,
        )
    }
    pub fn unpack(self, row: usize, dst: &mut [f32]) {
        assert!(row < self.spec.rows as usize && dst.len() == self.spec.cols as usize);
        #[cfg(target_arch = "aarch64")]
        if crate::arm::projection::unpack_row(self, row, dst) {
            return;
        }
        let src = self.codes(row);
        let bits = self.spec.bits;
        match bits {
            0 | 32 => {
                for (v, b) in dst.iter_mut().zip(src.chunks(4)) {
                    *v = f32::from_le_bytes(b.try_into().unwrap());
                }
            }
            16 => dequant(src, dst, 16, 1.0, 0.0),
            8 if !self.qwen => dequant(src, dst, 8, self.group(row, 0).0, 0.0),
            _ => {
                for (i, part) in dst.chunks_mut(32).enumerate() {
                    let (scale, lo) = self.group(row, i);
                    dequant(&src[i * 4 * bits as usize..], part, bits, scale, lo);
                }
            }
        }
    }
    pub fn apply(self, x: &Tensor) -> Tensor {
        let mut out = Tensor::new(x.rows, self.spec.rows as usize);
        self.project(x, &mut out, 0, 1, false);
        out
    }

    pub fn project(
        self,
        x: &Tensor,
        out: &mut Tensor,
        first: usize,
        splits: usize,
        accumulate: bool,
    ) {
        assert!(
            x.cols == self.spec.cols as usize
                && first + out.cols <= self.spec.rows as usize
                && x.rows == out.rows
                && (splits == 1 || (splits == 8 && x.cols % 32 == 0))
        );
        if x.rows == 0 || out.cols == 0 {
            return;
        }
        if self.fast_int8
            && !self.qwen
            && !accumulate
            && (x.rows == 1 || self.reduction == Reduction::SingleSteps)
            && splits == 1
            && x.data
                .chunks_exact(x.cols)
                .zip(out.data.chunks_exact_mut(out.cols))
                .all(|(src, dst)| crate::arm::integer_gemv(self, src, dst, first))
        {
            return;
        }
        let gemm = splits == 1
            && if self.qwen {
                x.cols >= 512
            } else {
                x.rows >= 8 && !self.classifier && self.reduction == Reduction::Auto
            };
        #[cfg(target_arch = "aarch64")]
        {
            use crate::arm::projection::{self, Op};
            let direct = if gemm {
                x.rows == 1 || (!cfg!(target_vendor = "apple") && x.rows <= 16)
            } else {
                splits == 8 || x.rows <= 7 || self.reduction == Reduction::SingleSteps
            };
            if direct
                && out.cols % 4 == 0
                && x.cols % 32 == 0
                && matches!(self.spec.bits, 4 | 6 | 8 | 16)
                && projection::enabled()
            {
                let mode = if splits == 8 {
                    Op::SplitK
                } else if gemm {
                    Op::Gemm
                } else if self.classifier {
                    Op::Classifier
                } else {
                    Op::Dot
                };
                let grain = (32768 / x.cols).clamp(4, 128) / 4 * 4;
                columns(out, grain, |base, rows| {
                    projection::project(self, x, first + base, rows, mode, accumulate)
                });
                return;
            }
        }
        let limit = if out.cols >= 256 {
            (out.cols / 4).min(128)
        } else {
            128
        };
        let panel = (131072 / x.cols).clamp(8, limit) / 8 * 8;
        columns(out, panel, |base, rows| {
            PANEL.with_borrow_mut(|weights| {
                let width = rows[0].len();
                weights.resize(panel * x.cols, 0.0);
                for col in (0..width).step_by(panel) {
                    let n = (width - col).min(panel);
                    let start = first + base + col;
                    let weights = &mut weights[..n * x.cols];
                    for (i, w) in weights.chunks_exact_mut(x.cols).enumerate() {
                        self.unpack(start + i, w);
                    }
                    if gemm {
                        // The same K-ordered microkernel handles every batch
                        // size. Qwen always uses fixed 16-query slabs.
                        let slab = if self.qwen { 16 } else { x.rows };
                        for (tile, part) in rows.chunks_mut(slab).enumerate() {
                            Gemm {
                                a: &x.data[tile * slab * x.cols..],
                                lda: x.cols,
                                b: weights,
                                ldb: x.cols,
                                k: x.cols,
                                n,
                                scale: 1.0,
                                accumulate,
                            }
                            .run(part, col, self.qwen);
                        }
                        if !self.qwen {
                            for i in 0..n {
                                let bias = self.bias(start + i);
                                for row in rows.iter_mut() {
                                    row[col + i] += bias;
                                }
                            }
                        }
                        continue;
                    }
                    for (i, w) in weights.chunks_exact(x.cols).enumerate() {
                        let bias = self.bias(start + i);
                        for (a, dst) in x.data.chunks_exact(x.cols).zip(rows.iter_mut()) {
                            let value = &mut dst[col + i];
                            let initial = if accumulate { *value } else { 0.0 };
                            *value = if self.classifier {
                                token_dot(a, w, self.spec.bits) + bias
                            } else if splits == 1 {
                                initial + (dot(a, w) + bias)
                            } else {
                                let mut result = initial + bias;
                                for s in 0..splits {
                                    let mut subtotal = 0.0;
                                    for j in (s * 32..x.cols).step_by(32 * splits) {
                                        subtotal += dot(&a[j..j + 32], &w[j..j + 32]);
                                    }
                                    result += subtotal;
                                }
                                result
                            };
                        }
                    }
                }
            });
        });
    }
}

pub(crate) fn concatenate(skip: &Tensor, up: &Tensor) -> Tensor {
    assert_eq!(skip.rows, up.rows);
    let mut out = Tensor::new(skip.rows, skip.cols + up.cols);
    for i in 0..skip.rows {
        let (a, b) = out.row_mut(i).split_at_mut(skip.cols);
        a.copy_from_slice(skip.row(i));
        b.copy_from_slice(up.row(i));
    }
    out
}

pub(crate) type Day<'a> = (&'a [f32], &'a [f32]);

pub(crate) fn select_day<'a>(spec: &DayAffinesSpec, affines: &'a [f32], id: i32) -> Day<'a> {
    let Some(day) = spec.day_ids.iter().position(|&value| value == id) else {
        return (&[], &[]);
    };
    let c = spec.channel_order.len();
    affines[day * 129 * c..(day + 1) * 129 * c].split_at(128 * c)
}

pub(crate) fn apply_affine(
    x: &mut Tensor,
    weights: &[f32],
    bias: &[f32],
    gain: &[f32],
    order: &[u32],
) {
    if weights.is_empty() {
        return;
    }
    let c = x.cols;
    let width = if order.is_empty() { c } else { 128 };
    assert!(
        weights.len() == c * width
            && (order.is_empty() || (order.len() == c && c % 128 == 0))
            && (bias.is_empty() || bias.len() == c)
            && (gain.is_empty() || gain.len() == c)
    );
    let native = |j| {
        if order.is_empty() {
            j
        } else {
            order[j] as usize
        }
    };
    pool::chunks(&mut x.data, 32 * c, |_, rows| {
        let mut input = vec![0.0; c];
        for row in rows.chunks_exact_mut(c) {
            for (j, v) in input.iter_mut().enumerate() {
                let k = native(j);
                *v = if gain.is_empty() {
                    row[k]
                } else {
                    row[k] * gain[k] + bias.get(k).copied().unwrap_or(0.0)
                };
            }
            for (j, w) in weights.chunks_exact(width).enumerate() {
                let k = native(j);
                let start = j / width * width;
                row[k] = dot(&input[start..start + width], w)
                    + if gain.is_empty() && !bias.is_empty() {
                        bias[k]
                    } else {
                        0.0
                    };
            }
        }
    });
}

thread_local! { static SCORES: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) }; }

/// first_visible=0 selects bidirectional attention. Otherwise query i sees
/// exactly first_visible+i rows (including its own freshly quantized KV).
pub(crate) fn attention(
    q: &Tensor,
    kv: &Tensor,
    heads: usize,
    offline: bool,
    first_visible: usize,
) -> Tensor {
    attention_impl(q, kv, heads, offline, first_visible, false)
}

pub(crate) fn attention_impl(
    q: &Tensor,
    kv: &Tensor,
    heads: usize,
    offline: bool,
    first_visible: usize,
    single_steps: bool,
) -> Tensor {
    let d = q.cols;
    assert!(
        d.checked_rem(heads) == Some(0)
            && q.rows > 0
            && kv.rows > 0
            && kv.cols == d * 2
            && (first_visible == 0 || first_visible + q.rows - 1 <= kv.rows)
    );
    let width = d / heads;
    let scale = 1.0 / (width as f32).sqrt();
    let mut out = Tensor::new(q.rows, d);
    let grain = if q.data.len() * kv.rows < 16384 {
        d
    } else {
        width
    };
    columns(&mut out, grain, |base, rows| {
        SCORES.with_borrow_mut(|scores| {
            scores.resize(32.min(q.rows) * kv.rows, 0.0);
            for j in (0..rows[0].len()).step_by(width) {
                let h = base + j;
                for (block, tile) in rows.chunks_mut(32).enumerate() {
                    let start = block * 32;
                    let batched =
                        !single_steps && first_visible == 0 && tile.len() >= 8 && kv.rows >= 32;
                    if batched {
                        let mut iter = scores.chunks_exact_mut(kv.rows);
                        let mut score_rows: [&mut [f32]; 32] =
                            std::array::from_fn(|_| iter.next().unwrap_or_default());
                        Gemm {
                            a: &q.data[start * d + h..],
                            lda: d,
                            b: &kv.data[h..],
                            ldb: kv.cols,
                            k: width,
                            n: kv.rows,
                            scale,
                            accumulate: false,
                        }
                        .run(&mut score_rows[..tile.len()], 0, false);
                    }
                    #[cfg(target_vendor = "apple")]
                    if batched {
                        for row in scores.chunks_exact_mut(kv.rows).take(tile.len()) {
                            softmax(row, offline);
                        }
                        let product = Gemm {
                            a: scores,
                            lda: kv.rows,
                            b: &kv.data[d + h..],
                            ldb: kv.cols,
                            k: kv.rows,
                            n: width,
                            scale: 1.0,
                            accumulate: false,
                        };
                        crate::apple::product(&product, tile, j, false, false);
                        continue;
                    }
                    #[cfg(target_arch = "aarch64")]
                    let mut done = 0;
                    #[cfg(not(target_arch = "aarch64"))]
                    let done = 0;
                    #[cfg(target_arch = "aarch64")]
                    if width == 64 && crate::arm::attention::available() {
                        for group in tile.as_chunks_mut::<4>().0 {
                            let t = start + done;
                            crate::arm::attention::Tile {
                                q: &q.data[t * d + h..],
                                stride: d,
                                visible: if first_visible == 0 {
                                    kv.rows
                                } else {
                                    first_visible + t
                                },
                                causal: first_visible != 0,
                                offline,
                            }
                            .dense(
                                &kv.data,
                                h,
                                group,
                                j,
                                &mut scores[done * kv.rows..],
                                batched,
                            );
                            done += 4;
                        }
                    }
                    for (i, row) in tile.iter_mut().enumerate().skip(done) {
                        let visible = if first_visible == 0 {
                            kv.rows
                        } else {
                            first_visible + start + i
                        };
                        let s = &mut scores[i * kv.rows..i * kv.rows + visible];
                        if !batched {
                            let a = &q.row(start + i)[h..h + width];
                            for (k, score) in s.iter_mut().enumerate() {
                                *score = scale * dot(a, &kv.row(k)[h..h + width]);
                            }
                        }
                        softmax(s, offline);
                        let y = &mut row[j..j + width];
                        for (k, &score) in s.iter().enumerate() {
                            axpy(score, &kv.row(k)[d + h..d + h + width], y);
                        }
                    }
                }
            }
        });
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signal(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((113 * i + 7) % 256) as f32 / 97.0 - 1.25)
            .collect()
    }

    #[test]
    fn shader_exp_and_gelu_match_reference_bits() {
        // C++20 shader_exp / gelu with FP contraction off. Several samples
        // distinguish exp2(f64(x * log2e_f32)) from the ordinary expf path.
        for (x, exp, activation) in [
            (-14.75, 0x34d2e02f, 0x80000000),
            (-7.4, 0x3a203c7a, 0xab0ef37a),
            (-3.25, 0x3d1ed1b4, 0xbaf5d46f),
            (-2.31, 0x3dcb497d, 0xbcc5a35d),
            (-1.25, 0x3e92b0c2, 0xbe073b58),
            (-0.44, 0x3f24df92, 0xbe14abb0),
            (-1e-5, 0x3f7fff58, 0xb6a7c557),
            (0.0, 0x3f800000, 0x0),
            (0.21349, 0x3f9e767e, 0x3dff9251),
            (0.77, 0x400a399c, 0x3f19a020),
            (2.24, 0x41164b15, 0x400d8fbe),
            (5.4, 0x435d680a, 0x40accccc),
        ] {
            assert_eq!(shader_exp(x).to_bits(), exp, "exp({x})");
            assert_eq!(gelu(x).to_bits(), activation, "gelu({x})");
        }
    }

    fn matrix(rows: usize, cols: usize, bits: usize, qwen: bool) -> (TensorEntry, Vec<u8>, Tensor) {
        let stride = if qwen {
            cols
        } else {
            cols.next_multiple_of(32)
        };
        let groups = match bits {
            16 => 0,
            8 if !qwen => 1,
            _ => stride / 32,
        };
        let meta = if bits == 8 && qwen { 2 } else { 4 };
        let mut data = vec![0; rows * stride * bits / 8];
        let mut unpacked = Tensor::new(rows, cols);
        for row in 0..rows {
            for j in 0..cols {
                let i = row * stride + j;
                let g = if groups <= 1 { 0 } else { j / 32 };
                let scale = half(0.0029 * (1 + (g + row) % 5) as f32);
                let lo = if bits < 8 {
                    half(-0.032 * (g + 1) as f32)
                } else {
                    0.0
                };
                if bits == 16 {
                    let v = f16::from_f32(((i + 23) as f32).sin());
                    data[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
                    unpacked.row_mut(row)[j] = v.to_f32();
                } else {
                    if j == 0 || (j % 32 == 0 && groups > 1) {
                        data.extend_from_slice(&f16::from_f32(scale).to_le_bytes());
                        if meta == 4 {
                            data.extend_from_slice(&f16::from_f32(lo).to_le_bytes());
                        }
                    }
                    let code = (13 * i + 117) % (1 << bits);
                    for bit in 0..bits {
                        let start = bits * i + bit;
                        data[start / 8] |= (((code >> bit) & 1) << (start % 8)) as u8;
                    }
                    let signed = if bits == 8 {
                        code as i8 as f32
                    } else {
                        code as f32
                    };
                    unpacked.row_mut(row)[j] = half(signed.mul_add(scale, lo));
                }
            }
        }
        if !qwen {
            for i in 0..rows {
                data.extend_from_slice(&f16::from_f32(i as f32 / 64.0).to_le_bytes());
            }
        }
        let spec = TensorEntry {
            raw: false,
            rows: rows as u32,
            cols: cols as u32,
            offset: 0,
            bytes: data.len() as u64,
            bits: bits as u32,
            group: stride.checked_div(groups).unwrap_or(0) as u32,
        };
        (spec, data, unpacked)
    }

    #[test]
    fn fp16_w8_w6_w4_rows_and_gemv() {
        for bits in [4, 6, 8, 16] {
            for (qwen, cols) in [(false, 67), (true, 96), (false, 64)] {
                let (spec, data, ref_w) = matrix(263, cols, bits, qwen);
                let x = Tensor::from_vec(1, cols, signal(cols));
                let m = Matrix {
                    spec: &spec,
                    data: &data,
                    qwen,
                    fast_int8: false,
                    classifier: false,
                    reduction: Reduction::Auto,
                };
                let y = m.apply(&x);
                for (i, &output) in y.data.iter().enumerate() {
                    let mut row = vec![0.0; cols];
                    m.unpack(i, &mut row);
                    assert_eq!(row, ref_w.row(i));
                    let bias = if qwen { 0.0 } else { i as f32 / 64.0 };
                    assert_eq!(m.bias(i), bias);
                    let scalar = x.data.iter().zip(&row).fold(bias, |s, (&a, &b)| s + a * b);
                    assert!((output - scalar).abs() < 3e-5, "W{bits} row {i}");
                }
                if !qwen && cols == 64 && matches!(bits, 4 | 8) {
                    let fast = Matrix {
                        fast_int8: true,
                        ..m
                    }
                    .apply(&x);
                    for (a, b) in fast.data.iter().zip(y.data) {
                        assert!((a - b).abs() < 0.009, "W{bits}: {a} vs {b}");
                    }
                }
            }
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn packed_neon_tiles_keep_each_reduction_order_across_beam_and_prefill_widths() {
        use crate::arm::projection::{self, Op};
        if !projection::enabled() {
            return;
        }
        for bits in [4, 6, 8, 16] {
            for op in [Op::Dot, Op::Classifier, Op::Gemm, Op::SplitK] {
                let qwen = matches!(op, Op::Gemm | Op::SplitK);
                let d = if qwen { 1024 } else { 320 };
                // A nonzero row offset exercises per-channel metadata and
                // multiple cycles of the classifier's 32 logical lanes.
                let (spec, data, weights) = matrix(11, d, bits, qwen);
                let m = Matrix {
                    spec: &spec,
                    data: &data,
                    qwen,
                    fast_int8: false,
                    classifier: matches!(op, Op::Classifier),
                    reduction: Reduction::Auto,
                };
                for n in [1, 2, 3, 4, 7, 8, 11, 16, 17, 32] {
                    let input: Vec<_> = (0..n * d)
                        .map(|i| ((37 * i + 13 * (i / d)) % 311) as f32 / 110. - 1.5)
                        .collect();
                    let x = Tensor::from_vec(n, d, input);
                    let mut out = Tensor::from_vec(n, 8, signal(n * 8));
                    let initial = out.clone();
                    projection::project(
                        m,
                        &x,
                        2,
                        &mut out.data.chunks_mut(8).collect::<Vec<_>>(),
                        op,
                        true,
                    );
                    for i in 0..n {
                        let x = x.row(i);
                        for j in 0..8 {
                            let w = weights.row(j + 2);
                            let bias = m.bias(j + 2);
                            let residual = initial.row(i)[j];
                            let expected = match op {
                                Op::Dot => residual + (dot(x, w) + bias),
                                Op::Classifier => token_dot(x, w, spec.bits) + bias,
                                Op::Gemm => {
                                    x.iter().zip(w).fold(0f32, |s, (&a, &b)| a.mul_add(b, s))
                                        + residual
                                }
                                Op::SplitK => {
                                    let mut y = residual;
                                    for s in 0..8 {
                                        let mut part = 0.;
                                        for k in (32 * s..d).step_by(256) {
                                            part += dot(&x[k..k + 32], &w[k..k + 32]);
                                        }
                                        y += part;
                                    }
                                    y
                                }
                            };
                            assert_eq!(
                                out.row(i)[j],
                                expected,
                                "W{bits} {n} queries, row {i} column {j}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn separated_scale_and_offset_exponents_keep_both_rounds() {
        for bits in [4, 6] {
            let (spec, mut packed, _) = matrix(4, 32, bits, false);
            let meta = 4 * 4 * bits;
            let pairs = [
                (1.5e-5, -0.99),
                (1.999, -0.0001),
                (0.000019, 1.125),
                (1.25, -0.000016),
            ];
            for (i, (s, z)) in pairs.into_iter().enumerate() {
                let p = meta + 4 * i;
                packed[p..p + 2].copy_from_slice(&f16::from_f32(s).to_le_bytes());
                packed[p + 2..p + 4].copy_from_slice(&f16::from_f32(z).to_le_bytes());
            }
            let m = Matrix {
                spec: &spec,
                data: &packed,
                qwen: false,
                fast_int8: false,
                classifier: false,
                reduction: Reduction::Auto,
            };
            for (i, (s, z)) in pairs.into_iter().enumerate() {
                let mut row = [0.; 32];
                m.unpack(i, &mut row);
                for (j, &value) in row.iter().enumerate() {
                    let code = ((13 * (i * 32 + j) + 117) % (1 << bits)) as f32;
                    assert_eq!(value, half(code.mul_add(half(s), half(z))));
                }
            }
        }
    }

    #[test]
    fn gemm_ragged_tiles_match_ordered_fma() {
        for (m, n, k) in [
            (1, 9, 17),
            (11, 19, 33),
            (16, 16, 64),
            (7, 3, 8),
            (13, 129, 47),
        ] {
            let a = signal((k + 3) * m);
            let b = signal((k + 1) * n);
            let mut expected = signal(m * (n + 4));
            let mut actual = expected.clone();
            let op = Gemm {
                a: &a,
                lda: k + 3,
                b: &b,
                ldb: k + 1,
                k,
                n,
                scale: 0.125,
                accumulate: true,
            };
            op.scalar(&mut expected.chunks_exact_mut(n + 4).collect::<Vec<_>>(), 2);
            op.run(
                &mut actual.chunks_exact_mut(n + 4).collect::<Vec<_>>(),
                2,
                false,
            );
            assert_eq!(expected, actual);
            #[cfg(target_arch = "aarch64")]
            {
                let mut neon = signal(m * (n + 4));
                crate::arm::gemm(
                    &op,
                    &mut neon.chunks_exact_mut(n + 4).collect::<Vec<_>>(),
                    2,
                );
                assert_eq!(neon, expected);
            }
        }
    }

    #[test]
    fn classifier_four_channel_groups_and_ragged_ends() {
        for size in [1, 4, 17, 31, 32, 109, 511, 512, 768, 1057] {
            let x = signal(size);
            let w = signal(size).into_iter().rev().collect::<Vec<_>>();
            for bits in [16, 8, 6, 4] {
                let mut lanes = [0.0f32; 32];
                for i in (0..size).step_by(4) {
                    let lane = i / (if bits < 8 { 8 } else { 4 }) % 32;
                    if i + 4 <= size {
                        lanes[lane] += dot4(&x[i..], &w[i..]);
                    } else {
                        for j in i..size {
                            lanes[lane] += x[j] * w[j];
                        }
                    }
                }
                assert_eq!(token_dot(&x, &w, bits), lane_sum(lanes));
            }
        }
    }

    #[test]
    fn qwen_split_k_preserves_residual_order() {
        let (spec, data, w) = matrix(32, 1024, 4, true);
        let matrix = Matrix {
            spec: &spec,
            data: &data,
            qwen: true,
            fast_int8: false,
            classifier: false,
            reduction: Reduction::Auto,
        };
        let x = Tensor::from_vec(3, 1024, signal(3072));
        let mut y = Tensor::from_vec(3, 16, signal(48));
        let old = y.clone();
        matrix.project(&x, &mut y, 8, 8, true);
        for i in 0..3 {
            for j in 0..16 {
                let mut a = old.row(i)[j];
                for s in 0..8 {
                    let sub = (0..4)
                        .map(|g| {
                            let k = 32 * s + 256 * g;
                            dot(&x.row(i)[k..k + 32], &w.row(8 + j)[k..k + 32])
                        })
                        .sum::<f32>();
                    a += sub;
                }
                assert_eq!(a, y.row(i)[j]);
            }
        }
    }

    #[test]
    fn physical_blocks_and_native_bias_or_gain() {
        let order: Vec<_> = (0..256u32).rev().collect();
        let mut weights = vec![0.0; 256 * 128];
        for i in 0..256 {
            weights[128 * i + (i + 1) % 128] = 2.0;
        }
        let bias: Vec<_> = (0..256).map(|i| i as f32).collect();
        let mut x = Tensor::from_vec(1, 256, bias.clone());
        apply_affine(&mut x, &weights, &bias, &[], &order);
        assert_eq!(x.data[255], 2.0 * 254.0 + 255.0);
        assert_eq!(x.data[128], 2.0 * 255.0 + 128.0);
        let mut y = Tensor::from_vec(1, 256, bias.clone());
        apply_affine(&mut y, &weights, &bias, &[3.0; 256], &order);
        assert_eq!(y.data[128], 8.0 * 255.0);
    }
}
