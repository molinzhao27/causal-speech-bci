//! OLMo-2 uses FP32 residuals and KV. Round only projection inputs to half.
use super::*;

const D: usize = 2048;
const H: usize = 128;

fn rotary(row: &mut [f32], gain: &[f32], depth: usize) {
    let angles: [(f32, f32); 64] = std::array::from_fn(|j| {
        let angle = depth as f64 * 500000_f64.powf(-(j as f64) / 64.);
        (angle.sin() as f32, angle.cos() as f32)
    });
    for (projection, scale) in row[..2 * D]
        .as_chunks_mut::<D>()
        .0
        .iter_mut()
        .zip(gain.as_chunks::<D>().0)
    {
        let inv = inv_rms(projection);
        for (v, &s) in projection.iter_mut().zip(scale) {
            *v = *v * inv * s;
        }
        for head in projection.as_chunks_mut::<H>().0 {
            for (j, &(sin, cos)) in angles.iter().enumerate() {
                let (lo, hi) = (head[j], head[j + 64]);
                head[j] = lo * cos - hi * sin;
                head[j + 64] = hi * cos + lo * sin;
            }
        }
    }
}

fn attention(trie: &Trie, mixed: &Tensor, cache: Option<&mut LayerCache>) -> Tensor {
    let mut result = Tensor::new(mixed.rows, D);
    let prior = cache
        .as_ref()
        .map_or(&[][..], |c| &c.kv[..trie.prefix * 2 * D]);
    pool::chunks(&mut result.data, D, |first, part| {
        for (j, y) in part.as_chunks_mut::<H>().0.iter_mut().enumerate() {
            let i = (first + j * H) / D;
            let h = j * H % D;
            let q = &mixed.row(i)[h..h + H];
            let mut peak = f32::NEG_INFINITY;
            let mut total = 0.;
            // Preserve the same reverse-time order across the cache seam.
            for kv in trie
                .ancestors(i)
                .map(|p| &mixed.row(p)[D..])
                .chain(prior.rchunks_exact(2 * D))
            {
                let score = dot(q, &kv[h..h + H]) * QUERY_SCALE;
                let high = peak.max(score);
                let (a, b) = ((peak - high).exp(), (score - high).exp());
                for k in 0..H {
                    y[k] = y[k] * a + kv[D + h + k] * b;
                }
                total = total * a + b;
                peak = high;
            }
            for v in y {
                *v = half(*v / total);
            }
        }
    });
    if trie.advance != 0 {
        let kv = &mut cache.unwrap().kv;
        let size = (trie.prefix + trie.advance).next_multiple_of(64) * 2 * D;
        if size > kv.len() {
            kv.reserve_exact(size - kv.len());
            kv.resize(size, 0.);
        }
        for i in 0..trie.advance {
            let start = (trie.prefix + i) * 2 * D;
            kv[start..start + 2 * D].copy_from_slice(&mixed.row(i)[D..]);
        }
    }
    result
}

fn residual(x: &mut Tensor, branch: &Tensor, gain: &[f32]) {
    for (dst, src) in x
        .data
        .as_chunks_mut::<D>()
        .0
        .iter_mut()
        .zip(branch.data.as_chunks::<D>().0)
    {
        let inv = inv_rms(src);
        for j in 0..D {
            dst[j] += src[j] * inv * gain[j];
        }
    }
}

fn packed(x: &Tensor) -> Tensor {
    Tensor::from_vec(x.rows, D, x.data.iter().copied().map(half).collect())
}

pub(super) fn block(
    trie: &Trie,
    w: &Weights,
    key: &str,
    x: &mut Tensor,
    cache: Option<&mut LayerCache>,
) {
    let mut mixed = w.linear(&format!("{key}in"), &packed(x));
    let gain = w.raw(&format!("{key}qk"));
    for (i, row) in mixed
        .data
        .as_chunks_mut::<{ 3 * D }>()
        .0
        .iter_mut()
        .enumerate()
    {
        rotary(row, gain, trie.nodes[i].depth);
    }
    let attn = attention(trie, &mixed, cache);
    residual(
        x,
        &w.linear(&format!("{key}out"), &attn),
        w.raw(&format!("{key}post_attention")),
    );
    let mut ff = w.linear(&format!("{key}ff"), &packed(x));
    for j in 0..ff.data.len() / 2 {
        ff.data[j] = half(silu(ff.data[2 * j]) * ff.data[2 * j + 1]);
    }
    ff.resize(ff.rows, ff.cols / 2);
    residual(
        x,
        &w.linear(&format!("{key}down"), &ff),
        w.raw(&format!("{key}post_feedforward")),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_projection_gains_precede_half_split_rotation() {
        let mut row = vec![0.; 3 * D];
        row[0] = 2.;
        row[D + H] = 4.;
        row[2 * D] = 7.;
        let mut gain = vec![1.; 2 * D];
        gain[0] = 0.5;
        gain[D + H] = 2.;
        rotary(&mut row, &gain, 1);
        for (at, norm) in [
            (0, 1. / (4. / D as f32 + 1e-6).sqrt()),
            (D + H, 8. / (16. / D as f32 + 1e-6).sqrt()),
        ] {
            assert!((row[at] - norm * 1f32.cos()).abs() < 1e-5);
            assert!((row[at + 64] - norm * 1f32.sin()).abs() < 1e-5);
        }
        assert_eq!(row[2 * D], 7.);
    }

    #[test]
    fn residual_normalizes_only_the_projected_branch() {
        let mut x = Tensor::from_vec(1, D, vec![3.; D]);
        let y = Tensor::from_vec(1, D, vec![2.; D]);
        residual(&mut x, &y, &vec![0.5; D]);
        assert!(x.data.iter().all(|v| (*v - 3.5).abs() < 1e-6));
    }

    #[test]
    fn cached_attention_matches_forked_paths_across_capacity_growth() {
        let mut cache = LayerCache::default();
        let paths = vec![
            ((0..68).collect(), 1),
            ((0..65).chain([120, 121, 122]).collect(), 1),
        ];
        let mixed = |t: &Trie| {
            Tensor::from_vec(
                t.nodes.len(),
                3 * D,
                t.nodes
                    .iter()
                    .flat_map(|n| (0..3 * D).map(move |j| ((n.token + j * 17) % 37) as f32 / 37.))
                    .collect(),
            )
        };
        let all = Trie::new(&paths, true, 0, 0, false).unwrap();
        let expected = attention(&all, &mixed(&all), None);
        for (prefix, advance) in [(0, 64), (64, 1)] {
            let prefill = Trie::new(
                &[((0..(prefix + advance) as i32).collect(), 1)],
                true,
                prefix,
                advance,
                true,
            )
            .unwrap();
            attention(&prefill, &mixed(&prefill), Some(&mut cache));
        }
        assert_eq!(cache.kv.len(), 128 * 2 * D);
        assert_eq!((cache.conv.capacity(), cache.factors.capacity()), (0, 0));
        let tail = Trie::new(&paths, true, 65, 0, false).unwrap();
        let actual = attention(&tail, &mixed(&tail), Some(&mut cache));
        assert_eq!(actual.data, expected.data[65 * D..]);
    }
}
