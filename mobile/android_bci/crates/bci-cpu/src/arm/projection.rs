//! Four-output projections and packed weight readers for Armv8.2 FP16.
//! Activation and residual arithmetic always stays in FP32.
use super::features;
use crate::kernels::{Matrix, Tensor};
use core::arch::aarch64::*;
use std::cell::RefCell;

type F = float32x4_t;
type Group = [float16x8_t; 4];

struct Row<'a> {
    codes: &'a [u8],
    meta: &'a [u8],
    step: usize,
}

impl<'a> Row<'a> {
    fn new(w: &'a Matrix<'_>, row: usize) -> Self {
        let (meta, step) = w.row_metadata(row);
        Self {
            codes: w.codes(row),
            meta,
            step,
        }
    }

    #[inline]
    #[target_feature(enable = "fp16")]
    unsafe fn load<const B: usize>(&self, g: usize) -> Group {
        let p = self.codes[g * 4 * B..][..4 * B].as_ptr();
        // SAFETY: p spans exactly 32 coefficients. For W6 the overlapping
        // 16-byte loads end at byte 24. Every metadata pair is slice-checked.
        unsafe {
            if B == 16 {
                return std::array::from_fn(|i| vreinterpretq_f16_u8(vld1q_u8(p.add(16 * i))));
            }
            let (a, b) = if B == 8 {
                (vld1q_s8(p.cast()), vld1q_s8(p.add(16).cast()))
            } else if B == 4 {
                let codes = |v| {
                    let pair = vzip_u8(vand_u8(v, vdup_n_u8(15)), vshr_n_u8::<4>(v));
                    vreinterpretq_s8_u8(vcombine_u8(pair.0, pair.1))
                };
                (codes(vld1_u8(p)), codes(vld1_u8(p.add(8))))
            } else {
                let index = vld1q_u8([0, 0, 1, 2, 3, 3, 4, 5, 6, 6, 7, 8, 9, 9, 10, 11].as_ptr());
                let shift =
                    vld1q_s8([0, -6, -4, -2, 0, -6, -4, -2, 0, -6, -4, -2, 0, -6, -4, -2].as_ptr());
                let codes = |bytes, start| {
                    let ix = vaddq_u8(index, vdupq_n_u8(start));
                    let lo = vshlq_u8(vqtbl1q_u8(bytes, ix), shift);
                    let hi = vshlq_u8(
                        vqtbl1q_u8(bytes, vaddq_u8(ix, vdupq_n_u8(1))),
                        vaddq_s8(shift, vdupq_n_s8(8)),
                    );
                    vreinterpretq_s8_u8(vandq_u8(vorrq_u8(lo, hi), vdupq_n_u8(63)))
                };
                (codes(vld1q_u8(p), 0), codes(vld1q_u8(p.add(8)), 4))
            };
            let codes = [
                vget_low_s8(a),
                vget_high_s8(a),
                vget_low_s8(b),
                vget_high_s8(b),
            ];
            let m = &self.meta[g * self.step..];
            let s = u16::from_le_bytes([m[0], m[1]]);
            let z = if B == 8 {
                0
            } else {
                u16::from_le_bytes([m[2], m[3]])
            };
            let scale = vreinterpretq_f16_u16(vdupq_n_u16(s));
            let offset = vreinterpretq_f16_u16(vdupq_n_u16(z));
            // f32 represents the entire integer times half plus half when
            // the exponent gap is small. Preserve both rounds otherwise.
            let diff = i32::from((s >> 10) & 31) - i32::from((z >> 10) & 31);
            if B < 8 && !(-12..=12 - B as i32).contains(&diff) {
                let convert = |v| {
                    vcvt_f16_f32(vfmaq_f32(
                        vcvt_f32_f16(vget_low_f16(offset)),
                        vcvtq_f32_s32(vmovl_s16(v)),
                        vcvt_f32_f16(vget_low_f16(scale)),
                    ))
                };
                return codes.map(|v| {
                    let x = vmovl_s8(v);
                    vcombine_f16(convert(vget_low_s16(x)), convert(vget_high_s16(x)))
                });
            }
            codes.map(|v| vfmaq_f16(offset, vcvtq_f16_s16(vmovl_s8(v)), scale))
        }
    }
}

#[target_feature(enable = "fp16")]
unsafe fn unpack<const B: usize>(row: &Row<'_>, dst: &mut [f32]) {
    for (g, chunk) in dst.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        // SAFETY: A complete group and four full eight-float outputs.
        unsafe {
            let group = row.load::<B>(g);
            for (p, w) in chunk.as_chunks_mut::<8>().0.iter_mut().zip(group) {
                vst1q_f32(p.as_mut_ptr(), vcvt_f32_f16(vget_low_f16(w)));
                vst1q_f32(p.as_mut_ptr().add(4), vcvt_f32_f16(vget_high_f16(w)));
            }
        }
    }
}

pub(crate) fn unpack_row(w: Matrix<'_>, r: usize, dst: &mut [f32]) -> bool {
    if !features().caps.has_fp16 || dst.len() % 32 != 0 || !matches!(w.spec.bits, 4 | 6 | 8) {
        return false;
    }
    let row = Row::new(&w, r);
    // SAFETY: Runtime FP16 check above. The caller checked the complete row.
    unsafe {
        match w.spec.bits {
            4 => unpack::<4>(&row, dst),
            6 => unpack::<6>(&row, dst),
            _ => unpack::<8>(&row, dst),
        }
    }
    true
}

#[inline(always)]
unsafe fn widen(v: Group) -> [F; 8] {
    // SAFETY: Helpers are called only from FP16-enabled kernels.
    unsafe {
        std::array::from_fn(|i| {
            vcvt_f32_f16(if i & 1 == 0 {
                vget_low_f16(v[i / 2])
            } else {
                vget_high_f16(v[i / 2])
            })
        })
    }
}

#[inline(always)]
unsafe fn reduce4(a: F, b: F, c: F, d: F) -> F {
    // SAFETY: NEON is present on the Arm64 targets.
    unsafe { vpaddq_f32(vpaddq_f32(a, b), vpaddq_f32(c, d)) }
}

#[inline(always)]
unsafe fn activation(x: &[f32; 32]) -> [F; 8] {
    // SAFETY: Eight disjoint loads cover this complete activation group.
    unsafe { std::array::from_fn(|k| vld1q_f32(x.as_ptr().add(4 * k))) }
}

#[inline(always)]
unsafe fn dot32(acc: &mut [F; 4], x: &[F; 8], w: &[F; 8]) {
    // SAFETY: A complete activation block and eight vectors of coefficients.
    unsafe {
        for k in 0..8 {
            acc[k & 3] = vfmaq_f32(acc[k & 3], x[k], w[k]);
        }
    }
}

#[inline(always)]
unsafe fn reduce([a, b, c, d]: [F; 4]) -> F {
    // SAFETY: Register-only NEON, with the reduction order of arm::dot.
    unsafe { vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)) }
}

#[inline(always)]
unsafe fn classify<const B: usize>(lanes: &mut [F; 8], g: usize, x: &[F; 8], w: &[F; 8]) {
    // SAFETY: Two groups of 16 channels in one complete 32-channel block.
    unsafe {
        let at = |k: usize| vmulq_f32(x[k], w[k]);
        let a = reduce4(at(0), at(1), at(2), at(3));
        let b = reduce4(at(4), at(5), at(6), at(7));
        if B < 8 {
            let v = &mut lanes[g & 7];
            *v = vaddq_f32(vaddq_f32(*v, vuzp1q_f32(a, b)), vuzp2q_f32(a, b));
        } else {
            let i = (g & 3) * 2;
            lanes[i] = vaddq_f32(lanes[i], a);
            lanes[i + 1] = vaddq_f32(lanes[i + 1], b);
        }
    }
}

#[inline(always)]
unsafe fn vector_tile<const B: usize, const T: usize, const CLASS: bool>(
    rows: &[Row<'_>; 4],
    x: &Tensor,
    t: usize,
    dst: &mut [&mut [f32]],
    col: usize,
    bias: [f32; 4],
    accumulate: bool,
) {
    // SAFETY: Caller checked complete input groups, T live rows and four
    // output columns. The classifier and dot paths are specialized at compile time.
    unsafe {
        let zero = vdupq_n_f32(0.);
        let mut dots = [[[zero; 4]; 4]; T];
        let mut lanes = [[[zero; 8]; 4]; T];
        let inputs: [_; T] = std::array::from_fn(|j| x.row(t + j).as_chunks::<32>().0);
        for (g, _) in inputs[0].iter().enumerate() {
            // Each activation block feeds four output rows. Every weight
            // group feeds all T tokens before moving to the next group.
            let blocks = inputs.map(|row| activation(&row[g]));
            for (r, row) in rows.iter().enumerate() {
                let w = widen(row.load::<B>(g));
                for j in 0..T {
                    let a = &blocks[j];
                    if CLASS {
                        classify::<B>(&mut lanes[j][r], g, a, &w)
                    } else {
                        dot32(&mut dots[j][r], a, &w)
                    }
                }
            }
        }
        for j in 0..T {
            for r in 0..4 {
                let y = &mut dst[t + j][col + r];
                *y = if CLASS {
                    let z = lanes[j][r];
                    vaddvq_f32(reduce4(z[0], z[1], z[2], z[3]))
                        + vaddvq_f32(reduce4(z[4], z[5], z[6], z[7]))
                        + bias[r]
                } else {
                    (if accumulate { *y } else { 0. }) + (vaddvq_f32(reduce(dots[j][r])) + bias[r])
                };
            }
        }
    }
}

thread_local! { static SUMS:RefCell<Vec<f32>>=const { RefCell::new(Vec::new()) }; }

// Preserve dot32's four accumulators and the residual's interleaved split
// order. Reuse each activation across four output rows and each weight
// group across the entire trie.
#[target_feature(enable = "fp16")]
unsafe fn split_k<const B: usize>(
    rows: &[Row<'_>; 4],
    x: &Tensor,
    dst: &mut [&mut [f32]],
    col: usize,
    bias: [f32; 4],
    accumulate: bool,
) {
    SUMS.with_borrow_mut(|sums| {
        sums.resize(4 * x.rows, 0.);
        let sums = sums.as_chunks_mut::<4>().0;
        // SAFETY: Each output subslice, bias, and scratch row holds four
        // floats. g indexes complete 32-channel input and weight groups.
        unsafe {
            let b = vld1q_f32(bias.as_ptr());
            for row in dst.iter_mut() {
                let p = row[col..][..4].as_mut_ptr();
                let start = if accumulate {
                    vaddq_f32(vld1q_f32(p), b)
                } else {
                    b
                };
                vst1q_f32(p, start);
            }
            for s in 0..8 {
                sums.fill([0.; 4]);
                for g in (s..x.cols / 32).step_by(8) {
                    let w = rows.each_ref().map(|row| widen(row.load::<B>(g)));
                    for (t, part) in sums.iter_mut().enumerate() {
                        let a = activation(&x.row(t).as_chunks::<32>().0[g]);
                        let [p, q, r, s] = w.each_ref().map(|v| {
                            let mut acc = [vdupq_n_f32(0.); 4];
                            dot32(&mut acc, &a, v);
                            reduce(acc)
                        });
                        let subtotal = reduce4(p, q, r, s);
                        let ptr = part.as_mut_ptr();
                        vst1q_f32(ptr, vaddq_f32(vld1q_f32(ptr), subtotal));
                    }
                }
                for (part, row) in sums.iter().zip(dst.iter_mut()) {
                    let ptr = row[col..][..4].as_mut_ptr();
                    vst1q_f32(ptr, vaddq_f32(vld1q_f32(ptr), vld1q_f32(part.as_ptr())));
                }
            }
        }
    })
}

// Register transpose: lanes represent adjacent output rows. Each result
// follows the ordered K product used by both the small and large GEMMs.
#[inline(always)]
unsafe fn outer<const B: usize, const T: usize>(
    rows: &[Row<'_>; 4],
    x: &Tensor,
    t: usize,
    dst: &mut [&mut [f32]],
    col: usize,
    bias: [f32; 4],
    accumulate: bool,
) {
    // SAFETY: The input and output rows are slice-checked. Each activation
    // vector lies in a 32-element block, the stores span four columns.
    unsafe {
        let mut acc = [vdupq_n_f32(0.); T];
        let inputs: [_; T] = std::array::from_fn(|i| x.row(t + i).as_chunks::<32>().0);
        for (g, _) in inputs[0].iter().enumerate() {
            let w = rows.each_ref().map(|row| row.load::<B>(g));
            for k in 0..8 {
                let [a, b, c, d] = w.each_ref().map(|v| {
                    vcvt_f32_f16(if k & 1 == 0 {
                        vget_low_f16(v[k / 2])
                    } else {
                        vget_high_f16(v[k / 2])
                    })
                });
                let ac0 = vzip1q_f32(a, c);
                let ac1 = vzip2q_f32(a, c);
                let bd0 = vzip1q_f32(b, d);
                let bd1 = vzip2q_f32(b, d);
                for i in 0..T {
                    let u = vld1q_f32(inputs[i][g].as_ptr().add(4 * k));
                    acc[i] = vfmaq_laneq_f32::<0>(acc[i], vzip1q_f32(ac0, bd0), u);
                    acc[i] = vfmaq_laneq_f32::<1>(acc[i], vzip2q_f32(ac0, bd0), u);
                    acc[i] = vfmaq_laneq_f32::<2>(acc[i], vzip1q_f32(ac1, bd1), u);
                    acc[i] = vfmaq_laneq_f32::<3>(acc[i], vzip2q_f32(ac1, bd1), u);
                }
            }
        }
        let bias = vld1q_f32(bias.as_ptr());
        for (i, v) in acc.into_iter().enumerate() {
            let dest = &mut dst[t + i][col..col + 4];
            let sum = if accumulate {
                vaddq_f32(v, vld1q_f32(dest.as_ptr()))
            } else {
                v
            };
            vst1q_f32(dest.as_mut_ptr(), vaddq_f32(sum, bias));
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Op {
    Gemm,
    Dot,
    Classifier,
    SplitK,
}

pub(crate) fn enabled() -> bool {
    features().caps.has_fp16
}

#[target_feature(enable = "fp16")]
unsafe fn panel<const B: usize>(
    m: Matrix<'_>,
    x: &Tensor,
    first: usize,
    dst: &mut [&mut [f32]],
    op: Op,
    accumulate: bool,
) {
    for col in (0..dst[0].len()).step_by(4) {
        let rows = std::array::from_fn(|r| Row::new(&m, first + col + r));
        let bias = std::array::from_fn(|r| m.bias(first + col + r));
        // SAFETY: Dispatch verified row widths and FP16. The tiles consume
        // only the remaining full queries and never read a padded frame.
        unsafe {
            if matches!(op, Op::SplitK) {
                split_k::<B>(&rows, x, dst, col, bias, accumulate);
                continue;
            }
            let mut t = 0;
            if matches!(op, Op::Gemm) {
                while t + 16 <= x.rows {
                    outer::<B, 16>(&rows, x, t, dst, col, bias, accumulate);
                    t += 16;
                }
                while t + 8 <= x.rows {
                    outer::<B, 8>(&rows, x, t, dst, col, bias, accumulate);
                    t += 8;
                }
                if t + 4 <= x.rows {
                    outer::<B, 4>(&rows, x, t, dst, col, bias, accumulate);
                    t += 4;
                }
                match x.rows - t {
                    3 => outer::<B, 3>(&rows, x, t, dst, col, bias, accumulate),
                    2 => outer::<B, 2>(&rows, x, t, dst, col, bias, accumulate),
                    1 => outer::<B, 1>(&rows, x, t, dst, col, bias, accumulate),
                    _ => {}
                }
                continue;
            }
            macro_rules! tile {
                ($n:literal) => {
                    if matches!(op, Op::Classifier) {
                        vector_tile::<B, $n, true>(&rows, x, t, dst, col, bias, accumulate);
                    } else {
                        vector_tile::<B, $n, false>(&rows, x, t, dst, col, bias, accumulate);
                    }
                };
            }
            while t + 4 <= x.rows {
                tile!(4);
                t += 4;
            }
            match x.rows - t {
                3 => {
                    tile!(3);
                }
                2 => {
                    tile!(2);
                }
                1 => {
                    tile!(1);
                }
                _ => {}
            }
        }
    }
}
pub(crate) fn project(
    m: Matrix<'_>,
    x: &Tensor,
    first: usize,
    dst: &mut [&mut [f32]],
    op: Op,
    accumulate: bool,
) {
    assert!(enabled() && x.cols % 32 == 0 && x.rows == dst.len() && dst[0].len() % 4 == 0);
    // SAFETY: Above dispatch checks FP16 and complete groups of activation
    // and output channels. Row access and metadata use bounded slices.
    unsafe {
        match m.spec.bits {
            4 => panel::<4>(m, x, first, dst, op, accumulate),
            6 => panel::<6>(m, x, first, dst, op, accumulate),
            8 => panel::<8>(m, x, first, dst, op, accumulate),
            16 => panel::<16>(m, x, first, dst, op, accumulate),
            _ => unreachable!(),
        }
    }
}
