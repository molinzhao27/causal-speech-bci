//! Platform probing and the only architecture-specific arithmetic. SME2 is
//! reported to the application; no streaming-mode instructions are issued.
use crate::{BackendCapabilities, BackendKind};
use std::sync::OnceLock;

struct Features {
    caps: BackendCapabilities,
    #[cfg(target_arch = "aarch64")]
    dotprod: bool,
}

fn detect() -> Features {
    let caps = BackendCapabilities {
        kind: Some(BackendKind::Cpu),
        device_name: if cfg!(target_arch = "aarch64") {
            "AArch64 CPU"
        } else {
            "Portable CPU"
        }
        .into(),
        subgroup_size: 1,
        min_storage_offset_alignment: 1,
        max_storage_buffer_range: usize::MAX as u64,
        has_neon: cfg!(target_arch = "aarch64"),
        ..Default::default()
    };
    #[cfg(not(target_arch = "aarch64"))]
    let f = Features { caps };
    #[cfg(target_arch = "aarch64")]
    let mut f = Features {
        caps,
        dotprod: false,
    };
    #[cfg(all(
        target_arch = "aarch64",
        any(target_os = "android", target_os = "linux")
    ))]
    {
        // SAFETY: getauxval reads process auxiliary vector entries by tag.
        let (hw, hw2) = unsafe {
            (
                libc::getauxval(libc::AT_HWCAP),
                libc::getauxval(libc::AT_HWCAP2),
            )
        };
        f.caps.has_fp16 = hw & (1 << 10) != 0; // HWCAP_ASIMDHP
        f.dotprod = hw & (1 << 20) != 0; // HWCAP_ASIMDDP
        f.caps.has_i8mm = hw2 & (1 << 13) != 0;
        f.caps.has_sme2 = hw2 & (1 << 37) != 0;
    }
    #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
    {
        fn sysctl(name: &std::ffi::CStr, value: &mut [u8]) -> bool {
            let mut len = value.len();
            // SAFETY: name is NUL-terminated. This read uses the actual length
            // of the writable byte slice and supplies no new value.
            unsafe {
                libc::sysctlbyname(
                    name.as_ptr(),
                    value.as_mut_ptr().cast(),
                    &mut len,
                    std::ptr::null_mut(),
                    0,
                ) == 0
            }
        }
        let has = |name| {
            let mut value = [0; 4];
            sysctl(name, &mut value) && i32::from_ne_bytes(value) != 0
        };
        let mut name = [0; 256];
        if sysctl(c"machdep.cpu.brand_string", &mut name) {
            let len = name.iter().position(|&x| x == 0).unwrap_or(name.len());
            f.caps.device_name = String::from_utf8_lossy(&name[..len]).into_owned();
        }
        f.caps.has_fp16 = has(c"hw.optional.arm.FEAT_FP16");
        f.dotprod = has(c"hw.optional.arm.FEAT_DotProd");
        f.caps.has_i8mm = has(c"hw.optional.arm.FEAT_I8MM");
        f.caps.has_sme2 = has(c"hw.optional.arm.FEAT_SME2");
    }
    #[cfg(target_arch = "aarch64")]
    {
        f.caps.has_int8 = f.dotprod || f.caps.has_i8mm;
    }
    f
}

fn features() -> &'static Features {
    static FEATURES: OnceLock<Features> = OnceLock::new();
    FEATURES.get_or_init(detect)
}

/// Report CPU features without executing optional instructions. The SME2
/// flag is informational. No SME state is required by the inference kernels.
pub fn probe_cpu_capabilities() -> BackendCapabilities {
    features().caps.clone()
}

#[cfg(target_arch = "aarch64")]
pub(crate) use neon::*;
#[cfg(target_arch = "aarch64")]
pub(crate) mod attention;
#[cfg(target_arch = "aarch64")]
pub(crate) mod projection;

#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn integer_gemv(
    _: crate::kernels::Matrix<'_>,
    _: &[f32],
    _: &mut [f32],
    _: usize,
) -> bool {
    false
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::features;
    use crate::kernels::{Gemm, Matrix};
    use crate::pool;
    use core::arch::aarch64::*;
    use std::cell::RefCell;

    #[inline]
    pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let mut i = 0;
        // SAFETY: Advanced SIMD is baseline on our Arm64 targets. Every load
        // is in a complete 16-element block from equally long slices.
        let mut sum = unsafe {
            let mut v = [vdupq_n_f32(0.0); 4];
            while i + 16 <= a.len() {
                for (j, acc) in v.iter_mut().enumerate() {
                    let x = vld1q_f32(a.as_ptr().add(i + 4 * j));
                    let y = vld1q_f32(b.as_ptr().add(i + 4 * j));
                    *acc = vfmaq_f32(*acc, x, y);
                }
                i += 16;
            }
            vaddvq_f32(vaddq_f32(vaddq_f32(v[0], v[1]), vaddq_f32(v[2], v[3])))
        };
        for j in i..a.len() {
            sum += a[j] * b[j];
        }
        sum
    }

    // Four independent four-channel dot products. Two pairwise additions
    // preserve the classifier's exact reduction and avoid a horizontal sum
    // and scalar transfer after every sequence of four coefficients.
    #[inline]
    pub(crate) fn token_lanes(x: &[f32], w: &[f32], shift: usize, sums: &mut [f32; 32]) -> usize {
        assert!(x.len() == w.len() && matches!(shift, 2 | 3));
        let stride = 4 << shift;
        let mut i = 0;
        // SAFETY: A full step contains either 16 or 32 values in both
        // inputs. The destination is a four-lane group starting at 0..=28.
        unsafe {
            let groups = |at: usize| {
                let product = |offset| {
                    vmulq_f32(
                        vld1q_f32(x.as_ptr().add(at + offset)),
                        vld1q_f32(w.as_ptr().add(at + offset)),
                    )
                };
                vpaddq_f32(
                    vpaddq_f32(product(0), product(4)),
                    vpaddq_f32(product(8), product(12)),
                )
            };
            while i + stride <= x.len() {
                let dest = sums.as_mut_ptr().add((i >> shift) & 31);
                let old = vld1q_f32(dest);
                let a = groups(i);
                let next = if shift == 2 {
                    vaddq_f32(old, a)
                } else {
                    let b = groups(i + 16);
                    // Two consecutive groups per logical lane for W4/W6.
                    vaddq_f32(vaddq_f32(old, vuzp1q_f32(a, b)), vuzp2q_f32(a, b))
                };
                vst1q_f32(dest, next);
                i += stride;
            }
        }
        i
    }

    #[inline]
    pub(crate) fn axpy(scale: f32, x: &[f32], y: &mut [f32]) {
        assert_eq!(x.len(), y.len());
        let mut i = 0;
        // SAFETY: Each vector access lies in a complete chunk of both slices.
        unsafe {
            while i + 4 <= x.len() {
                let dst = y.as_mut_ptr().add(i);
                let v = vfmaq_n_f32(vld1q_f32(dst), vld1q_f32(x.as_ptr().add(i)), scale);
                vst1q_f32(dst, v);
                i += 4;
            }
        }
        for j in i..x.len() {
            y[j] += scale * x[j];
        }
    }

    pub(crate) fn sum_lanes(values: &[f32]) -> [f32; 32] {
        let mut y = [0.; 32];
        let (full, tail) = values.as_chunks::<32>();
        // SAFETY: Full 32-element input groups and exactly eight destinations.
        unsafe {
            let mut acc = [vdupq_n_f32(0.); 8];
            for chunk in full {
                for (a, x) in acc.iter_mut().zip(chunk.as_chunks::<4>().0) {
                    *a = vaddq_f32(*a, vld1q_f32(x.as_ptr()));
                }
            }
            for (dest, v) in y.as_chunks_mut::<4>().0.iter_mut().zip(acc) {
                vst1q_f32(dest.as_mut_ptr(), v);
            }
        }
        for (a, b) in y.iter_mut().zip(tail) {
            *a += b;
        }
        y
    }

    pub(crate) fn peak(x: &[f32]) -> f32 {
        let (blocks, tail) = x.as_chunks::<4>();
        // SAFETY: Each load reads one four-element array.
        let value = unsafe {
            let mut z = vdupq_n_f32(f32::NEG_INFINITY);
            for block in blocks {
                z = vmaxq_f32(z, vld1q_f32(block.as_ptr()));
            }
            vmaxvq_f32(z)
        };
        tail.iter().copied().fold(value, f32::max)
    }

    pub(crate) fn norm_lanes(x: &[f32], center: Option<f32>) -> [f32; 32] {
        let chunks = x.as_chunks::<4>().0;
        let mut lanes = [0.; 32];
        // SAFETY: Consecutive channels are four-element arrays. The mean
        // reduces channels after summing each stride, variance before it.
        unsafe {
            if let Some(mean) = center {
                let (full, tail) = chunks.as_chunks::<4>();
                let center = vdupq_n_f32(mean);
                for (i, part) in full.iter().enumerate() {
                    let [a, b, c, d] = part.each_ref().map(|p| {
                        let v = vsubq_f32(vld1q_f32(p.as_ptr()), center);
                        vmulq_f32(v, v)
                    });
                    let sum = vpaddq_f32(vpaddq_f32(a, b), vpaddq_f32(c, d));
                    let dest = lanes.as_mut_ptr().add((i & 7) * 4);
                    vst1q_f32(dest, vaddq_f32(vld1q_f32(dest), sum));
                }
                for (i, p) in tail.iter().enumerate() {
                    let v = vsubq_f32(vld1q_f32(p.as_ptr()), center);
                    lanes[(full.len() & 7) * 4 + i] += vaddvq_f32(vmulq_f32(v, v));
                }
            } else {
                for (i, v) in lanes.iter_mut().enumerate().take(chunks.len()) {
                    let mut sum = vdupq_n_f32(0.);
                    for p in chunks[i..].iter().step_by(32) {
                        sum = vaddq_f32(sum, vld1q_f32(p.as_ptr()));
                    }
                    *v = vaddvq_f32(sum);
                }
            }
        }
        lanes
    }

    pub(crate) fn group_lanes(
        x: &crate::kernels::Tensor,
        start: usize,
        width: usize,
        mean: Option<f32>,
    ) -> [f32; 32] {
        let mut lanes = [0.; 32];
        let mut at = 0;
        // SAFETY: Only full 4-channel group slices feed the vector loads.
        // A single rolling lane index crosses row boundaries, as in Metal.
        unsafe {
            let mut acc = [vdupq_n_f32(0.); 8];
            for row in x.data.chunks_exact(x.cols) {
                for p in row[start..start + width].as_chunks::<4>().0 {
                    let mut v = vld1q_f32(p.as_ptr());
                    if let Some(center) = mean {
                        let z = vsubq_f32(v, vdupq_n_f32(center));
                        v = vmulq_f32(z, z);
                    }
                    acc[at] = vaddq_f32(acc[at], v);
                    at = (at + 1) & 7;
                }
            }
            for (dest, v) in lanes.as_chunks_mut::<4>().0.iter_mut().zip(acc) {
                vst1q_f32(dest.as_mut_ptr(), v);
            }
        }
        lanes
    }

    // LayerNorm reads a separate row. GroupNorm updates its group in place.
    pub(crate) fn normalize(
        src: Option<&[f32]>,
        out: &mut [f32],
        gain: &[f32],
        bias: &[f32],
        mean: f32,
        inv: f32,
    ) {
        let n = out.len();
        assert!(src.is_none_or(|s| s.len() == n) && gain.len() == n && bias.len() == n);
        let dst = out.as_mut_ptr();
        let input = src.map_or(dst.cast_const(), <[f32]>::as_ptr);
        let mut j = 0;
        // SAFETY: All four slices span n values. Input either equals dst or
        // is disjoint from it. Read each complete block before its store.
        unsafe {
            let center = vdupq_n_f32(mean);
            while j + 4 <= n {
                let a = vsubq_f32(vld1q_f32(input.add(j)), center);
                let b = vmulq_f32(vmulq_n_f32(a, inv), vld1q_f32(gain.as_ptr().add(j)));
                // Bias addition is a separate round in the training graph.
                vst1q_f32(dst.add(j), vaddq_f32(b, vld1q_f32(bias.as_ptr().add(j))));
                j += 4;
            }
        }
        for i in j..n {
            let a = src.map_or(out[i], |s| s[i]);
            out[i] = (a - mean) * inv * gain[i] + bias[i];
        }
    }

    pub(crate) fn smooth_window(taps: &[f32], input: &[f32], out: &mut [f32]) {
        let width = out.len();
        assert_eq!(input.len(), taps.len() * width);
        let (blocks, tail) = out.as_chunks_mut::<16>();
        // SAFETY: Each block covers the same 16 contiguous channels at
        // every tap. The source has taps.len() complete rows.
        unsafe {
            for (j, dest) in blocks.iter_mut().enumerate() {
                let mut acc = [vdupq_n_f32(0.); 4];
                for (k, &tap) in taps.iter().enumerate() {
                    let p = input.as_ptr().add(k * width + 16 * j);
                    for (q, z) in acc.iter_mut().enumerate() {
                        *z = vfmaq_n_f32(*z, vld1q_f32(p.add(q * 4)), tap);
                    }
                }
                for (y, z) in dest.as_chunks_mut::<4>().0.iter_mut().zip(acc) {
                    vst1q_f32(y.as_mut_ptr(), z);
                }
            }
        }
        if !tail.is_empty() {
            for (k, &tap) in taps.iter().enumerate() {
                axpy(
                    tap,
                    &input[k * width + 16 * blocks.len()..(k + 1) * width],
                    tail,
                );
            }
        }
    }

    // Return the length of the vectorized prefix. Rust handles all tails,
    // including incomplete 32-column groups, without reading any padding.
    pub(crate) fn unpack_prefix(
        src: &[u8],
        dst: &mut [f32],
        bits: u32,
        scale: f32,
        lo: f32,
    ) -> usize {
        if !features().caps.has_fp16 || !matches!(bits, 4 | 6 | 8 | 16) {
            return 0;
        }
        assert!(dst.len() <= src.len() * 8 / bits as usize);
        // SAFETY: FP16 is present and the slice lengths cover every vector.
        unsafe { unpack_fp16(src, dst, bits, scale, lo) }
    }

    #[target_feature(enable = "fp16")]
    unsafe fn unpack_fp16(src: &[u8], dst: &mut [f32], bits: u32, scale: f32, lo: f32) -> usize {
        let mut i = 0;
        // SAFETY: The caller verified the two extents. Process W4/W6
        // sixteen codes per 8/12 bytes and W8/W16 eight codes per vector.
        unsafe {
            let scaled = |codes: int8x8_t, out: *mut f32| {
                let wide = vmovl_s8(codes);
                let convert = |x| {
                    let z = vfmaq_n_f32(vdupq_n_f32(lo), vcvtq_f32_s32(vmovl_s16(x)), scale);
                    vcvt_f32_f16(vcvt_f16_f32(z))
                };
                vst1q_f32(out, convert(vget_low_s16(wide)));
                vst1q_f32(out.add(4), convert(vget_high_s16(wide)));
            };
            while i + if bits < 8 { 16 } else { 8 } <= dst.len() {
                let ptr = src.as_ptr().add(i * bits as usize / 8);
                let out = dst.as_mut_ptr().add(i);
                if bits == 16 {
                    let x = vreinterpretq_f16_u8(vld1q_u8(ptr));
                    vst1q_f32(out, vcvt_f32_f16(vget_low_f16(x)));
                    vst1q_f32(out.add(4), vcvt_f32_f16(vget_high_f16(x)));
                } else if bits == 8 {
                    scaled(vreinterpret_s8_u8(vld1_u8(ptr)), out);
                } else if bits == 6 {
                    // Gather all sixteen six-bit windows from exactly 12
                    // bytes, including on the final group of the final row.
                    let hi = std::ptr::read_unaligned(ptr.add(8).cast::<u32>());
                    let bytes = vcombine_u8(vld1_u8(ptr), vreinterpret_u8_u32(vdup_n_u32(hi)));
                    let index =
                        vld1q_u8([0, 0, 1, 2, 3, 3, 4, 5, 6, 6, 7, 8, 9, 9, 10, 11].as_ptr());
                    let shift = vld1q_s8(
                        [0, -6, -4, -2, 0, -6, -4, -2, 0, -6, -4, -2, 0, -6, -4, -2].as_ptr(),
                    );
                    let low = vshlq_u8(vqtbl1q_u8(bytes, index), shift);
                    let high = vshlq_u8(
                        vqtbl1q_u8(bytes, vaddq_u8(index, vdupq_n_u8(1))),
                        vaddq_s8(shift, vdupq_n_s8(8)),
                    );
                    let codes = vreinterpretq_s8_u8(vandq_u8(vorrq_u8(low, high), vdupq_n_u8(63)));
                    scaled(vget_low_s8(codes), out);
                    scaled(vget_high_s8(codes), out.add(8));
                    i += 8;
                } else {
                    let v = vld1_u8(ptr);
                    let pair = vzip_u8(vand_u8(v, vdup_n_u8(15)), vshr_n_u8::<4>(v));
                    scaled(vreinterpret_s8_u8(pair.0), out);
                    scaled(vreinterpret_s8_u8(pair.1), out.add(8));
                    i += 8;
                }
                i += 8;
            }
        }
        i
    }

    thread_local! { static STRIP: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) }; }

    /// Bounded 8x8 outer products. Each result sees FMAs in increasing K
    /// order, independent of the number of queries or the final partial tile.
    pub(crate) fn gemm(g: &Gemm<'_>, out: &mut [&mut [f32]], col: usize) {
        let k = g.k;
        assert!(k != 0 && g.n != 0 && !out.is_empty());
        assert!((out.len() - 1) * g.lda + k <= g.a.len() && (g.n - 1) * g.ldb + k <= g.b.len());
        assert!(out.iter().all(|row| row.len() >= col + g.n));
        STRIP.with_borrow_mut(|strip| {
            strip.resize(8 * k, 0.0);
            for c in (0..g.n).step_by(8) {
                let cols = (g.n - c).min(8);
                // SAFETY: Right rows are clamped to the last real column.
                // Both transposed panels have exactly k vectors. Left input
                // strides and output columns are checked at function entry.
                unsafe {
                    for j in [0, 4] {
                        let p = strip.as_mut_ptr().add(j * k);
                        let src = |r: usize| g.b.as_ptr().add((c + (j + r).min(cols - 1)) * g.ldb);
                        let mut z = 0;
                        while z + 4 <= k {
                            let values = float32x4x4_t(
                                vld1q_f32(src(0).add(z)),
                                vld1q_f32(src(1).add(z)),
                                vld1q_f32(src(2).add(z)),
                                vld1q_f32(src(3).add(z)),
                            );
                            vst4q_f32(p.add(4 * z), values);
                            z += 4;
                        }
                        for t in z..k {
                            for r in 0..4 {
                                *p.add(4 * t + r) = *src(r).add(t);
                            }
                        }
                    }
                    for (block, rows) in out.chunks_mut(8).enumerate() {
                        let input: [*const f32; 8] = std::array::from_fn(|i| {
                            g.a.as_ptr()
                                .add((8 * block + i.min(rows.len() - 1)) * g.lda)
                        });
                        let mut lo = [vdupq_n_f32(0.0); 8];
                        let mut hi = lo;
                        let mut z = 0;
                        while z + 4 <= k {
                            let l = strip.as_ptr().add(4 * z);
                            let h = l.add(4 * k);
                            for i in 0..8 {
                                let a = vld1q_f32(input[i].add(z));
                                lo[i] = vfmaq_laneq_f32::<0>(lo[i], vld1q_f32(l), a);
                                hi[i] = vfmaq_laneq_f32::<0>(hi[i], vld1q_f32(h), a);
                                lo[i] = vfmaq_laneq_f32::<1>(lo[i], vld1q_f32(l.add(4)), a);
                                hi[i] = vfmaq_laneq_f32::<1>(hi[i], vld1q_f32(h.add(4)), a);
                                lo[i] = vfmaq_laneq_f32::<2>(lo[i], vld1q_f32(l.add(8)), a);
                                hi[i] = vfmaq_laneq_f32::<2>(hi[i], vld1q_f32(h.add(8)), a);
                                lo[i] = vfmaq_laneq_f32::<3>(lo[i], vld1q_f32(l.add(12)), a);
                                hi[i] = vfmaq_laneq_f32::<3>(hi[i], vld1q_f32(h.add(12)), a);
                            }
                            z += 4;
                        }
                        for z in z..k {
                            let l = vld1q_f32(strip.as_ptr().add(4 * z));
                            let h = vld1q_f32(strip.as_ptr().add(4 * (k + z)));
                            for i in 0..8 {
                                let a = *input[i].add(z);
                                lo[i] = vfmaq_n_f32(lo[i], l, a);
                                hi[i] = vfmaq_n_f32(hi[i], h, a);
                            }
                        }
                        for (i, row) in rows.iter_mut().enumerate() {
                            let dst = &mut row[col + c..col + c + cols];
                            let mut left = vmulq_n_f32(lo[i], g.scale);
                            let mut right = vmulq_n_f32(hi[i], g.scale);
                            if cols == 8 {
                                if g.accumulate {
                                    left = vaddq_f32(left, vld1q_f32(dst.as_ptr()));
                                    right = vaddq_f32(right, vld1q_f32(dst.as_ptr().add(4)));
                                }
                                vst1q_f32(dst.as_mut_ptr(), left);
                                vst1q_f32(dst.as_mut_ptr().add(4), right);
                            } else {
                                let mut tail = [0.0; 8];
                                vst1q_f32(tail.as_mut_ptr(), left);
                                vst1q_f32(tail.as_mut_ptr().add(4), right);
                                for (v, p) in dst.iter_mut().zip(tail) {
                                    *v = p + if g.accumulate { *v } else { 0.0 };
                                }
                            }
                        }
                    }
                }
            }
        });
    }

    struct Input {
        coarse: [i8; 32],
        fine: [i8; 32],
        scale: f32,
        total: f32,
    }

    fn quantize(src: &[f32]) -> Input {
        let peak = src.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let scale = peak / 127.0;
        let mut input = Input {
            coarse: [0; 32],
            fine: [0; 32],
            scale,
            total: 0.0,
        };
        for (j, &v) in src.iter().enumerate() {
            input.total += v;
            let z = if scale > 0.0 { v / scale } else { 0.0 };
            input.coarse[j] = z.round_ties_even() as i8;
            input.fine[j] = ((z - input.coarse[j] as f32) * 128.0).round_ties_even() as i8;
        }
        input
    }

    #[inline]
    unsafe fn codes16(ptr: *const u8, bits: usize) -> int8x16_t {
        // SAFETY: Caller passes 16 complete codes at the requested precision.
        unsafe {
            if bits == 8 {
                return vreinterpretq_s8_u8(vld1q_u8(ptr));
            }
            let b = vld1_u8(ptr);
            let pair = vzip_u8(vand_u8(b, vdup_n_u8(15)), vshr_n_u8::<4>(b));
            vreinterpretq_s8_u8(vcombine_u8(pair.0, pair.1))
        }
    }

    // Four output rows share both activation planes. SDOT accumulates
    // coarse/fine separately. SMMLA accumulates the same two planes as
    // columns of each two-row product. Both paths round only after reduction.
    #[inline]
    #[target_feature(enable = "dotprod")]
    unsafe fn dot4x32<const B: usize>(weights: [&[u8]; 4], x: &Input) -> float32x4_t {
        // SAFETY: Two exact 16-code loads per checked row, 32 signed
        // activations in each plane and runtime SDOT detection.
        unsafe {
            let mut hi = [vdupq_n_s32(0); 4];
            let mut lo = hi;
            for (i, row) in weights.into_iter().enumerate() {
                let w = row[..4 * B].as_ptr();
                let a = codes16(w, B);
                let b = codes16(w.add(2 * B), B);
                let dot = |p: &[i8; 32]| {
                    let s = vdotq_s32(vdupq_n_s32(0), a, vld1q_s8(p.as_ptr()));
                    vdotq_s32(s, b, vld1q_s8(p.as_ptr().add(16)))
                };
                hi[i] = dot(&x.coarse);
                lo[i] = dot(&x.fine);
            }
            let reduce = |v: [int32x4_t; 4]| {
                vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(v[0], v[1]), vpaddq_s32(v[2], v[3])))
            };
            vmulq_n_f32(
                vaddq_f32(reduce(hi), vmulq_n_f32(reduce(lo), 1. / 128.)),
                x.scale,
            )
        }
    }

    #[inline]
    #[target_feature(enable = "neon,i8mm")]
    unsafe fn mm4x32<const B: usize>(weights: [&[u8]; 4], x: &Input) -> float32x4_t {
        let rows = weights.map(|w| w[..4 * B].as_ptr());
        let mut sums = [vdupq_n_s32(0); 2];
        // SAFETY: Runtime I8MM check, exactly 32 codes per row. Stable
        // stdarch lacks vmmlaq_s32. SMMLA operates only on these registers.
        unsafe {
            for i in [0, 16] {
                let hi = vld1q_s8(x.coarse.as_ptr().add(i));
                let lo = vld1q_s8(x.fine.as_ptr().add(i));
                let rhs = [
                    vcombine_s8(vget_low_s8(hi), vget_low_s8(lo)),
                    vcombine_s8(vget_high_s8(hi), vget_high_s8(lo)),
                ];
                for (p, acc) in sums.iter_mut().enumerate() {
                    let a = codes16(rows[2 * p].add(i * B / 8), B);
                    let b = codes16(rows[2 * p + 1].add(i * B / 8), B);
                    let lhs = [
                        vcombine_s8(vget_low_s8(a), vget_low_s8(b)),
                        vcombine_s8(vget_high_s8(a), vget_high_s8(b)),
                    ];
                    for j in 0..2 {
                        core::arch::asm!("smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
                            acc = inout(vreg) *acc, a = in(vreg) lhs[j], b = in(vreg) rhs[j],
                            options(pure, nomem, nostack, preserves_flags));
                    }
                }
            }
            let hi = vcvtq_f32_s32(vuzp1q_s32(sums[0], sums[1]));
            let lo = vcvtq_f32_s32(vuzp2q_s32(sums[0], sums[1]));
            vmulq_n_f32(vaddq_f32(hi, vmulq_n_f32(lo, 1. / 128.)), x.scale)
        }
    }

    #[inline(always)]
    unsafe fn integer_panel<const B: usize, const MM: bool>(
        m: Matrix<'_>,
        inputs: &[Input],
        out: &mut [f32],
        first: usize,
    ) {
        for (i, values) in out.chunks_mut(4).enumerate() {
            let ids: [usize; 4] = std::array::from_fn(|j| first + 4 * i + j.min(values.len() - 1));
            let rows = ids.map(|r| m.codes(r));
            let meta = ids.map(|r| m.row_metadata(r).0);
            let bias = ids.map(|r| m.bias(r));
            // SAFETY: Both arrays have four lanes. We use checked row and
            // metadata slices, and a bounded copy on the ragged output.
            unsafe {
                let mut sums = vld1q_f32(bias.as_ptr());
                let scale = if B == 8 {
                    vld1q_f32(ids.map(|r| m.group(r, 0).0).as_ptr())
                } else {
                    vdupq_n_f32(0.)
                };
                for (g, x) in inputs.iter().enumerate() {
                    let w = rows.map(|row| &row[g * 4 * B..]);
                    let z = if MM {
                        mm4x32::<B>(w, x)
                    } else {
                        dot4x32::<B>(w, x)
                    };
                    let y = if B == 8 {
                        vmulq_f32(z, scale)
                    } else {
                        let pairs = meta
                            .map(|row| u32::from_le_bytes(row[4 * g..][..4].try_into().unwrap()));
                        let p = vld1q_u32(pairs.as_ptr());
                        let s = vcvt_f32_f16(vreinterpret_f16_u16(vmovn_u32(p)));
                        let b = vcvt_f32_f16(vreinterpret_f16_u16(vshrn_n_u32::<16>(p)));
                        vaddq_f32(vmulq_f32(z, s), vmulq_n_f32(b, x.total))
                    };
                    sums = vaddq_f32(sums, y);
                }
                let mut result = [0.; 4];
                vst1q_f32(result.as_mut_ptr(), sums);
                values.copy_from_slice(&result[..values.len()]);
            }
        }
    }

    #[target_feature(enable = "i8mm,fp16")]
    unsafe fn i8mm_panel(m: Matrix<'_>, inputs: &[Input], out: &mut [f32], first: usize) {
        // SAFETY: Invoked after checking the features above, for W4/W8 only.
        unsafe {
            match m.spec.bits {
                4 => integer_panel::<4, true>(m, inputs, out, first),
                _ => integer_panel::<8, true>(m, inputs, out, first),
            }
        }
    }

    #[target_feature(enable = "dotprod,fp16")]
    unsafe fn dot_panel(m: Matrix<'_>, inputs: &[Input], out: &mut [f32], first: usize) {
        // SAFETY: Invoked after checking the features above, for W4/W8 only.
        unsafe {
            match m.spec.bits {
                4 => integer_panel::<4, false>(m, inputs, out, first),
                _ => integer_panel::<8, false>(m, inputs, out, first),
            }
        }
    }

    pub(crate) fn integer_gemv(m: Matrix<'_>, x: &[f32], out: &mut [f32], first: usize) -> bool {
        let hw = features();
        if !hw.caps.has_int8
            || !hw.caps.has_fp16
            || !matches!(m.spec.bits, 4 | 8)
            || x.len() % 32 != 0
            || !x.iter().all(|v| v.is_finite())
        {
            return false;
        }
        let inputs: Vec<_> = x.chunks(32).map(quantize).collect();
        pool::chunks(out, 128, |start, dst| {
            // SAFETY: Both paths check FP16 and exactly one of SDOT / I8MM.
            unsafe {
                if hw.caps.has_i8mm {
                    i8mm_panel(m, &inputs, dst, first + start);
                } else {
                    dot_panel(m, &inputs, dst, first + start);
                }
            }
        });
        true
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn neon_integer_instructions_match_quantized_scalar() {
            let x = quantize(
                &(0..32)
                    .map(|i| (i as f32 * 1.919).sin() * 3.5)
                    .collect::<Vec<_>>(),
            );
            let a: [u8; 32] = std::array::from_fn(|i| (17 * i + 231) as u8);
            let b: [u8; 32] = std::array::from_fn(|i| (65 * i + 37) as u8);
            for bits in [4, 8] {
                let reference = |w: &[u8]| {
                    let mut sums = [0i32; 2];
                    for i in 0..32 {
                        let code = if bits == 8 {
                            w[i] as i8 as i32
                        } else {
                            ((w[i / 2] >> (i % 2 * 4)) & 15) as i32
                        };
                        sums[0] += code * x.coarse[i] as i32;
                        sums[1] += code * x.fine[i] as i32;
                    }
                    (sums[0] as f32 + sums[1] as f32 / 128.0) * x.scale
                };
                let expected = [reference(&a), reference(&b), reference(&b), reference(&a)];
                let rows: [&[u8]; 4] = [&a, &b, &b, &a];
                let mut actual = [0.; 4];
                // SAFETY: Feature-gated as in the production dispatcher.
                unsafe {
                    if features().dotprod {
                        let dots = if bits == 4 {
                            dot4x32::<4>(rows, &x)
                        } else {
                            dot4x32::<8>(rows, &x)
                        };
                        vst1q_f32(actual.as_mut_ptr(), dots);
                        assert_eq!(actual, expected);
                    }
                    if features().caps.has_i8mm {
                        let dots = if bits == 4 {
                            mm4x32::<4>(rows, &x)
                        } else {
                            mm4x32::<8>(rows, &x)
                        };
                        vst1q_f32(actual.as_mut_ptr(), dots);
                        assert_eq!(actual, expected);
                    }
                }
            }
        }
    }
}
