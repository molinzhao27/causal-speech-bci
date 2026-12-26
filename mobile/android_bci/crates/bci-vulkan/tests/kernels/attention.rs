use super::*;

// Independent double-precision softmax over the visible KV rows.
fn reference(
    query: &[f32],
    keys: impl Iterator<Item = usize>,
    kv: &[f32],
    d: usize,
    head: usize,
) -> Vec<f64> {
    let width = query.len();
    let mut output = vec![0.; width];
    let mut total = 0.;
    for row in keys {
        let first = row * 2 * d + head * width;
        let dot = query
            .iter()
            .zip(&kv[first..first + width])
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum::<f64>();
        let p = (dot / (width as f64).sqrt()).exp();
        total += p;
        for (value, &v) in output.iter_mut().zip(&kv[first + d..]) {
            *value += p * f64::from(v);
        }
    }
    for value in &mut output {
        *value /= total;
    }
    output
}

fn signal(len: usize, stride: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * stride + i / 47 * 23) % 251) as f32 - 125.) / 128.)
        .collect()
}

#[test]
fn revision_tiles_and_generic_head_width_match_bidirectional_softmax() -> Result<()> {
    let mut ctx = VkContext::new(&RuntimeConfig::default(), "sirloin")?;
    for (width, n) in [(64, 1), (64, 16), (64, 17), (64, 71), (37, 31), (128, 19)] {
        let d = 2 * width;
        let values = signal(3 * n * d, 177);
        let kv = values
            .chunks_exact(3 * d)
            .flat_map(|row| row[d..].iter().copied())
            .collect::<Vec<_>>();
        let qkv = ctx.gpu.upload(&values)?;
        let out = ctx.gpu.host((n * d) as u32)?;
        let mut batch = ctx.record()?;
        revision_attention(&mut batch, &qkv, &out, d as u32, 2, n as u32)?;
        batch.submit()?;
        let result = out.read::<f32>(n * d, 0)?;
        for t in 0..n {
            for h in 0..2 {
                let at = 3 * t * d + h * width;
                let expected = reference(&values[at..at + width], 0..n, &kv, d, h);
                for (i, &want) in expected.iter().enumerate() {
                    let got = result[t * d + h * width + i];
                    assert!(
                        (f64::from(got) - want).abs() < 2e-6,
                        "width {width} t {t} h {h} i {i}: {got} vs {want}"
                    );
                }
            }
        }
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn shared_kv_attention_partitions_wrapped_ring_and_masks_future_keys() -> Result<()> {
    const D: usize = 128;
    const N: usize = 23;
    const CAPACITY: usize = 269;
    const SINK: usize = 4;
    const VISIBLE: usize = 271;
    const RESERVED: usize = 277;
    let mut ctx = VkContext::new(&RuntimeConfig::default(), "sirloin")?;
    let raw = signal(2 * D * VISIBLE, 93);
    let values = ctx.gpu.upload(&raw)?;
    let query = signal(3 * N * D, 83);
    let q = ctx.gpu.upload(&query)?;
    let output = ctx.gpu.host((N * D) as u32)?;
    for bits in [8, 9, 11, 16, 32] {
        let packed = quantize(raw.clone(), 64, bits);
        let cache = KvCache::new(
            &ctx.gpu,
            Shape {
                d: D as u32,
                heads: 2,
                layers: 2,
                capacity: CAPACITY as u32,
                slots: 1,
                sink: SINK as u32,
                bits,
            },
        )?;
        assert_eq!(cache.partials.as_ref().unwrap().size(), 3 * 2 * 16 * 68 * 4);
        let mut batch = ctx.record()?;
        for (first, end) in [(0, CAPACITY), (CAPACITY, VISIBLE)] {
            let view = View::stream(Kind::Cross, first as u32, (end - first) as u32);
            cache.append(
                &mut batch,
                1,
                &values,
                (end - first) as u32,
                view,
                [(first * 2 * D) as u32, (2 * D) as u32],
            )?;
        }
        batch.submit()?;
        for kind in [Kind::Cross, Kind::Encoder] {
            // The first causal queries must ignore a completely masked third
            // partition. The last queries need it, including the partial tile.
            let view = View {
                kind,
                start: (VISIBLE - N) as u32,
                visible: VISIBLE as u32,
                reserved: RESERVED as u32,
                step: None,
            };
            let mut batch = ctx.record()?;
            cache.attend(&mut batch, 1, &q, &output, N as u32, view)?;
            batch.submit()?;
            let actual = output.read::<f32>(N * D, 0)?;
            let pitch = if kind == Kind::Cross { D } else { 3 * D };
            for t in 0..N {
                let end = if kind == Kind::Cross {
                    VISIBLE
                } else {
                    VISIBLE - N + t + 1
                };
                for h in 0..2 {
                    let at = t * pitch + h * 64;
                    let keys = (0..SINK).chain(SINK + RESERVED - CAPACITY..end);
                    let expected = reference(&query[at..at + 64], keys, &packed, D, h);
                    for (i, &want) in expected.iter().enumerate() {
                        let got = actual[t * D + h * 64 + i];
                        assert!(
                            (f64::from(got) - want).abs() < 2e-6,
                            "{kind:?} KV{bits} t {t} h {h} i {i}: {got} vs {want}"
                        );
                    }
                }
            }
        }
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}
