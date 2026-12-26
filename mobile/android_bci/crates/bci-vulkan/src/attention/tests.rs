use super::*;
use half::f16;

#[path = "../../tests/kernels/attention.rs"]
mod kernels;

fn half(x: f32) -> f32 {
    f16::from_f32(x).to_f32()
}
fn quantize(mut data: Vec<f32>, width: usize, bits: u32) -> Vec<f32> {
    if bits == 32 {
        return data;
    }
    if bits == 16 {
        return data.into_iter().map(half).collect();
    }
    let block = if bits == 9 { 32 } else { width };
    let bound = if bits == 11 { 1023. } else { 127. };
    for values in data.chunks_mut(block) {
        let scale = half(values.iter().map(|v| v.abs()).fold(0., f32::max) / bound);
        for v in values {
            *v = if scale == 0. {
                0.
            } else {
                half((*v / scale).round_ties_even().clamp(-bound, bound) * scale)
            };
        }
    }
    data
}

#[test]
fn kv_policies_and_exact_packing() -> Result<()> {
    use KvCacheMode::*;
    for (mode, bits) in [
        (Fp16, [16, 16, 16]),
        (Q8_0, [8, 8, 8]),
        (Q8Decoder, [16, 8, 8]),
        (Q8Source, [8, 8, 16]),
        (Q8Cross, [16, 8, 16]),
        (Q8CrossBlocks, [16, 9, 16]),
        (Q11_0, [11, 11, 11]),
    ] {
        assert_eq!(
            [Kind::Encoder, Kind::Cross, Kind::Step].map(|k| kv_bits(mode, k)),
            bits
        );
        assert_eq!(kv_bits(mode, Kind::Prompt), bits[2]);
    }
    for cfg in test_modes() {
        let mut ctx = VkContext::new(&cfg, "sirloin")?;
        for bits in [8, 9, 11, 16, 32] {
            for width in [13, 64, 128] {
                let d = width * 2;
                let shape = Shape {
                    d,
                    heads: 2,
                    layers: 2,
                    capacity: 32,
                    slots: 1,
                    sink: 1,
                    bits,
                };
                let cache = KvCache::new(&ctx.gpu, shape);
                if matches!(bits, 9 | 11) && width != 64 {
                    assert!(cache.is_err());
                    continue;
                }
                let cache = cache?;
                let n = 5;
                let mut input = (0..2 * d * n)
                    .map(|i| (i as f32 * 0.113).sin() * if i % 64 >= 32 { 21. } else { 3.5 })
                    .collect::<Vec<_>>();
                input[..width as usize].fill(0.);
                let src = ctx.gpu.upload(&input)?;
                let dst = ctx.gpu.host(2 * d * n)?;
                let mut b = ctx.record()?;
                cache.append(
                    &mut b,
                    1,
                    &src,
                    n,
                    View::stream(Kind::Cross, 0, n),
                    [0, 2 * d],
                )?;
                let (buf, base) = &cache.layers[1];
                b.dispatch(
                    k("sirloin_attention", 2).bits(bits),
                    bind![None, buf, None, &dst],
                    &[d, 2, 32, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, *base],
                    [4, n, 1],
                )?;
                b.submit()?;
                let actual = dst.read::<f32>(input.len(), 0)?;
                let expected = quantize(input, width as usize, bits);
                for (i, (&a, &e)) in actual.iter().zip(&expected).enumerate() {
                    assert_eq!(a, e, "{bits}-bit head {width}, value {i}");
                }
            }
        }
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn partial_quantum_reserves_sixteen_without_exposing_future_keys() -> Result<()> {
    const D: usize = 64;
    const START: usize = 18;
    const N: usize = 3;
    let shape = Shape {
        d: 64,
        heads: 1,
        layers: 1,
        capacity: 22,
        slots: 1,
        sink: 2,
        bits: 16,
    };
    for cfg in test_modes() {
        let mut ctx = VkContext::new(&cfg, "sirloin")?;
        let cache = KvCache::new(&ctx.gpu, shape)?;
        let mut src = (0..(START + N) * 2 * D)
            .map(|i| ((i * 131 % 251) as f32 - 125.) / 100.)
            .collect::<Vec<_>>();
        let query = (0..N * 3 * D)
            .map(|i| ((i * 61 % 223) as f32 - 111.) / 130.)
            .collect::<Vec<_>>();
        let q = ctx.gpu.upload(&query)?;
        let out = ctx.gpu.host((N * D) as u32)?;
        let mut run = |src: &[f32]| -> Result<Vec<f32>> {
            let values = ctx.gpu.upload(src)?;
            let mut b = ctx.record()?;
            let view = View {
                reserved: 34,
                ..View::stream(Kind::Encoder, 18, 3)
            };
            cache.append(
                &mut b,
                0,
                &values,
                18,
                View::stream(Kind::Cross, 0, 18),
                [0, 128],
            )?;
            cache.append(&mut b, 0, &values, 3, view, [18 * 128, 128])?;
            cache.attend(&mut b, 0, &q, &out, 3, view)?;
            b.submit()?;
            out.read(N * D, 0)
        };
        let result = run(&src)?;
        let packed = quantize(src.clone(), D, 16);
        // Ring capacity 22, two pinned rows, and reservation [18,34)
        // evict [2,14) even though just three new rows have arrived.
        for t in 0..N {
            let mut sums = [0.; D];
            let mut total = 0.;
            for j in (0..2).chain(14..=START + t) {
                let dot = (0..D)
                    .map(|k| f64::from(packed[2 * j * D + k]) * f64::from(query[3 * t * D + k]))
                    .sum::<f64>();
                let p = (dot / 8.).exp();
                total += p;
                for k in 0..D {
                    sums[k] += p * f64::from(packed[(2 * j + 1) * D + k]);
                }
            }
            for k in 0..D {
                assert!((f64::from(result[t * D + k]) - sums[k] / total).abs() < 1e-6);
            }
        }
        for v in &mut src[(START + 1) * 2 * D..] {
            *v += 10.;
        }
        let changed = run(&src)?;
        assert_eq!(result[..D], changed[..D]);
        assert_ne!(result[D..], changed[D..]);
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}
