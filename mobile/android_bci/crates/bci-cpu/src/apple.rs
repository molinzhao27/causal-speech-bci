//! Match the host reference on Apple. Accelerate's aligned products and
//! attention value reductions can differ slightly from the Android kernel.
//! Keep all other products on the same deterministic fallback as Android.
use crate::kernels::Gemm;
use std::cell::RefCell;
use std::ffi::c_int;

const ROW_MAJOR: c_int = 101;
const NO_TRANS: c_int = 111;
const TRANS: c_int = 112;

#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(
        layout: c_int,
        trans_a: c_int,
        trans_b: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: f32,
        a: *const f32,
        lda: c_int,
        b: *const f32,
        ldb: c_int,
        beta: f32,
        c: *mut f32,
        ldc: c_int,
    );
}

thread_local! {
    static WORK: RefCell<(Vec<f32>,Vec<f32>)> = const { RefCell::new((Vec::new(),Vec::new())) };
}

/// The result may span separately borrowed row slices. Stage it in one
/// contiguous worker-local buffer, then scatter into the caller's slices.
pub(crate) fn product(
    g: &Gemm<'_>,
    rows: &mut [&mut [f32]],
    col: usize,
    transpose: bool,
    fixed16: bool,
) {
    let actual = rows.len();
    let m = if fixed16 { 16 } else { actual };
    let (n, k) = (g.n, g.k);
    let (b_rows, b_cols) = if transpose { (n, k) } else { (k, n) };
    assert!([m, n, k, g.lda, g.ldb]
        .iter()
        .all(|&v| (1..=c_int::MAX as usize).contains(&v)));
    assert!((1..=m).contains(&actual) && g.lda >= k && g.ldb >= b_cols);
    assert!((actual - 1) * g.lda + k <= g.a.len() && (b_rows - 1) * g.ldb + b_cols <= g.b.len());
    assert!(rows.iter().all(|v| col <= v.len() && n <= v.len() - col));
    WORK.with_borrow_mut(|(pad, output)| {
        let a = if actual < m {
            // A short final Qwen slab must select the very same BLAS shape
            // whether identical trie edges are shared or evaluated separately.
            pad.resize(m * g.lda, 0.0);
            let used = (actual - 1) * g.lda + k;
            pad[..used].copy_from_slice(&g.a[..used]);
            pad[used..].fill(0.0);
            pad.as_slice()
        } else {
            g.a
        };
        output.resize(m * n, 0.0);
        // SAFETY: Leading dimensions, conversions and all strided extents
        // were checked above. The destination is disjoint from both inputs
        // and allocated for the entire product, including padded rows.
        unsafe {
            cblas_sgemm(
                ROW_MAJOR,
                NO_TRANS,
                if transpose { TRANS } else { NO_TRANS },
                m as c_int,
                n as c_int,
                k as c_int,
                g.scale,
                a.as_ptr(),
                g.lda as c_int,
                g.b.as_ptr(),
                g.ldb as c_int,
                0.0,
                output.as_mut_ptr(),
                n as c_int,
            );
        }
        for (row, src) in rows.iter_mut().zip(output.chunks_exact(n)) {
            let dst = &mut row[col..col + n];
            if g.accumulate {
                crate::kernels::axpy(1.0, src, dst);
            } else {
                dst.copy_from_slice(src);
            }
        }
    });
}
