//! Width-64 attention with one K/V load per group of four queries. Decode
//! directly into registers. No expanded history or per-frame scratch.
use super::features;
use crate::kernels::softmax;
use crate::kv::Storage;
use core::arch::aarch64::*;
use std::cell::RefCell;

type Block = [float32x4_t; 4];

trait Head: Copy {
    // Requires FP16 and a 16-channel block at offset k within this head.
    unsafe fn load(self, k: usize) -> Block;
}

#[derive(Clone, Copy)]
struct Packed<'a, const BYTES: usize>(&'a [u8]);

impl<const BYTES: usize> Head for Packed<'_, BYTES> {
    #[inline]
    #[target_feature(enable = "fp16")]
    unsafe fn load(self, k: usize) -> Block {
        // SAFETY: The slices bound a complete 16-code block, including for
        // the final half or split-Q8 head. Scale loads have byte alignment.
        unsafe {
            let (lo, hi) = if BYTES == 128 {
                let p = self.0[2 * k..][..32].as_ptr();
                (
                    vreinterpretq_f16_u8(vld1q_u8(p)),
                    vreinterpretq_f16_u8(vld1q_u8(p.add(16))),
                )
            } else {
                let pos = if BYTES == 68 { 64 + 2 * (k / 32) } else { 64 };
                let bits = u16::from_le_bytes([self.0[pos], self.0[pos + 1]]);
                let scale = vreinterpretq_f16_u16(vdupq_n_u16(bits));
                let x = vreinterpretq_s8_u8(vld1q_u8(self.0[k..][..16].as_ptr()));
                let convert = |z| vmulq_f16(vcvtq_f16_s16(vmovl_s8(z)), scale);
                (convert(vget_low_s8(x)), convert(vget_high_s8(x)))
            };
            [
                vcvt_f32_f16(vget_low_f16(lo)),
                vcvt_f32_f16(vget_high_f16(lo)),
                vcvt_f32_f16(vget_low_f16(hi)),
                vcvt_f32_f16(vget_high_f16(hi)),
            ]
        }
    }
}

impl Head for &[f32] {
    #[inline]
    unsafe fn load(self, k: usize) -> Block {
        let p = self[k..][..16].as_ptr();
        // SAFETY: Each vector fits in the checked 16-channel block.
        unsafe { std::array::from_fn(|i| vld1q_f32(p.add(4 * i))) }
    }
}

pub(crate) struct Tile<'a> {
    pub q: &'a [f32],
    pub stride: usize,
    pub visible: usize,
    pub causal: bool,
    pub offline: bool,
}

impl Tile<'_> {
    /// When GEMM has already formed QK, retain its reduction and reuse only
    /// the weighted-V pass. Masked keys never enter the softmax or V sum.
    #[target_feature(enable = "fp16")]
    unsafe fn run<const N: usize, H: Head>(
        &self,
        source: impl Fn(usize, bool) -> H,
        out: &mut [&mut [f32]],
        offset: usize,
        scores: &mut [f32],
        batched: bool,
    ) {
        assert_eq!(out.len(), N);
        let length = self.visible + if self.causal { N - 1 } else { 0 };
        let scores = &mut scores[..length * N];
        // SAFETY: The caller checked FP16. Head loads validate their slice
        // bounds. Their offsets are 0,16,32,48. Each output row is disjoint.
        unsafe {
            if !batched {
                for i in 0..length {
                    let key = source(i, false);
                    let mut sums = [[vdupq_n_f32(0.0); 4]; N];
                    for k in (0..64).step_by(16) {
                        let values = key.load(k);
                        for (t, s) in sums.iter_mut().enumerate() {
                            let q = self.q[t * self.stride..].load(k);
                            for j in 0..4 {
                                s[j] = vfmaq_f32(s[j], q[j], values[j]);
                            }
                        }
                    }
                    for (t, [a, b, c, d]) in sums.into_iter().enumerate() {
                        scores[t * length + i] =
                            0.125 * vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)));
                    }
                }
            }
            for (t, row) in scores.chunks_exact_mut(length).enumerate() {
                let n = self.visible + if self.causal { t } else { 0 };
                softmax(&mut row[..n], self.offline);
            }
            // Keep the complete 4 x 16 output tile in registers, visiting
            // values in chronological order and storing each result once.
            for k in (0..64).step_by(16) {
                let mut sums = [[vdupq_n_f32(0.); 4]; N];
                for i in 0..length {
                    let value = source(i, true).load(k);
                    for (t, row) in sums.iter_mut().enumerate() {
                        if self.causal && i >= self.visible + t {
                            continue;
                        }
                        let alpha = scores[t * length + i];
                        for (y, v) in row.iter_mut().zip(value) {
                            *y = vfmaq_n_f32(*y, v, alpha);
                        }
                    }
                }
                for (dst, row) in out.iter_mut().zip(sums) {
                    let dest = dst[offset + k..][..16].as_mut_ptr();
                    for (j, v) in row.into_iter().enumerate() {
                        vst1q_f32(dest.add(j * 4), v);
                    }
                }
            }
        }
    }

    pub(crate) fn dense(
        &self,
        kv: &[f32],
        h: usize,
        out: &mut [&mut [f32]],
        offset: usize,
        scores: &mut [f32],
        batched: bool,
    ) {
        let at = |i: usize, value: bool| &kv[(2 * i + usize::from(value)) * self.stride + h..];
        // SAFETY: Only invoked after available(). All slices are checked in run.
        assert!(features().caps.has_fp16);
        unsafe {
            self.run::<4, _>(at, out, offset, scores, batched);
        }
    }

    pub(crate) fn packed<'a, const N: usize>(
        &self,
        mode: Storage,
        frame: impl Fn(usize) -> &'a [u8],
        out: &mut [&mut [f32]],
    ) {
        thread_local! { static SCORES: RefCell<Vec<f32>> = const {RefCell::new(Vec::new())}; }
        assert!(features().caps.has_fp16);
        let d = out[0].len();
        let heads = d / 64;
        SCORES.with_borrow_mut(|scores| {
            let needed = N * (self.visible + N - 1);
            if scores.len() < needed {
                scores.resize(needed, 0.);
            }
            for h in 0..heads {
                let tile = Tile {
                    q: &self.q[h * 64..],
                    ..*self
                };
                macro_rules! run {
                    ($bytes:expr) => {{
                        let at = |i: usize, v: bool| {
                            let start = (usize::from(v) * heads + h) * $bytes;
                            Packed::<$bytes>(&frame(i)[start..][..$bytes])
                        };
                        // SAFETY: Runtime feature check above. The closure only
                        // yields checked complete heads from this frame.
                        unsafe {
                            tile.run::<N, _>(at, out, 64 * h, scores, false);
                        }
                    }};
                }
                match mode {
                    Storage::Half => run!(128),
                    Storage::Q8 => run!(66),
                    Storage::Blocks => run!(68),
                    _ => unreachable!("unsupported direct KV storage"),
                }
            }
        });
    }
}

pub(crate) fn available() -> bool {
    features().caps.has_fp16
}

pub(crate) fn abs_peak(x: &[f32]) -> f32 {
    let (groups, rest) = x.as_chunks::<4>();
    // SAFETY: Each load covers exactly one four-element array.
    let peak = unsafe {
        let mut v = vdupq_n_f32(0.);
        for values in groups {
            v = vmaxq_f32(v, vabsq_f32(vld1q_f32(values.as_ptr())));
        }
        vmaxvq_f32(v)
    };
    if !peak.is_finite() {
        return peak;
    }
    rest.iter().fold(peak, |a, v| a.max(v.abs()))
}

/// The input peak must already have been checked for finiteness. Divide by
/// the rounded half scale to preserve codes exactly at half-integer ties.
pub(crate) fn store_q8(x: &[f32], dst: &mut [u8], scale: f32) -> usize {
    let groups = x.as_chunks::<8>().0;
    let bytes = dst.as_chunks_mut::<8>().0;
    let n = groups.len().min(bytes.len());
    if scale == 0. {
        bytes[..n].fill([0; 8]);
        return n * 8;
    }
    // SAFETY: Two 4-channel loads and one 8-byte store per paired chunk.
    unsafe {
        let quantize = |p| {
            let z = vdivq_f32(vld1q_f32(p), vdupq_n_f32(scale));
            vmovn_s32(vcvtnq_s32_f32(vmaxq_f32(
                vdupq_n_f32(-127.),
                vminq_f32(z, vdupq_n_f32(127.)),
            )))
        };
        for (values, out) in groups.iter().zip(bytes) {
            let p = values.as_ptr();
            let q = vcombine_s16(quantize(p), quantize(p.add(4)));
            vst1_u8(out.as_mut_ptr(), vreinterpret_u8_s8(vmovn_s16(q)));
        }
    }
    8 * n
}

pub(crate) fn store_half(x: &[f32], dst: &mut [u8]) -> usize {
    if !available() {
        return 0;
    }
    // SAFETY: Each complete group covers eight half codes and eight values.
    unsafe { store_half_blocks(x.as_chunks::<8>().0, dst.as_chunks_mut::<16>().0) }
}

#[target_feature(enable = "fp16")]
unsafe fn store_half_blocks(x: &[[f32; 8]], dst: &mut [[u8; 16]]) -> usize {
    for (values, bytes) in x.iter().zip(dst.iter_mut()) {
        // SAFETY: Two 4-lane loads, and a single 16-byte store per pair.
        unsafe {
            let a = vcvt_f16_f32(vld1q_f32(values.as_ptr()));
            let b = vcvt_f16_f32(vld1q_f32(values.as_ptr().add(4)));
            vst1q_u8(bytes.as_mut_ptr(), vreinterpretq_u8_f16(vcombine_f16(a, b)));
        }
    }
    x.len().min(dst.len()) * 8
}
