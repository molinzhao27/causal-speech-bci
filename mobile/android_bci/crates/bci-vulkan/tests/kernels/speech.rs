use super::*;
use crate::unet::group_norm;

#[test]
fn offline_group_norm_vector_and_scalar_channels_with_gelu() -> Result<()> {
    let mut ctx = VkContext::new(&RuntimeConfig::default(), "fettuccine")?;
    let epsilon = 1e-5f32;
    for (width, frames, groups) in [(7, 3, 1), (12, 17, 4), (96, 137, 8), (768, 1500, 8)] {
        let data = (0..width * frames)
            .map(|i| ((i * 37 % 503) as f32 - 246.) / 128.)
            .collect::<Vec<_>>();
        let weights = (0..2 * width)
            .map(|i| {
                half(if i < width {
                    0.5 + (i % 9) as f32 / 16.
                } else {
                    ((i % 11) as f32 - 4.) / 32.
                })
            })
            .collect::<Vec<_>>();
        let x = ctx.gpu.upload(&data)?;
        let y = ctx.gpu.host(data.len() as u64)?;
        let params = ctx.gpu.upload(&weights)?;
        let mut batch = ctx.record()?;
        group_norm(
            &mut batch,
            &params,
            &x,
            &y,
            width as u32,
            frames as u32,
            epsilon,
        )?;
        batch.submit()?;
        let output = y.read::<f32>(data.len(), 0)?;
        let lanes = width / groups;
        for g in 0..groups {
            let channels = g * lanes..(g + 1) * lanes;
            let values = data
                .chunks_exact(width)
                .flat_map(|row| row[channels.clone()].iter().copied().map(f64::from));
            let n = (frames * lanes) as f64;
            let mean = values.clone().sum::<f64>() / n;
            let variance = values.map(|v| (v - mean).powi(2)).sum::<f64>() / n;
            let inv = (variance + f64::from(epsilon)).sqrt().recip();
            for t in 0..frames {
                for c in channels.clone() {
                    let i = t * width + c;
                    let z = (f64::from(data[i]) - mean) * inv * f16::from_bits(weights[c]).to_f64()
                        + f16::from_bits(weights[width + c]).to_f64();
                    let expected = gelu(z as f32);
                    assert!(
                        (output[i] - expected).abs() < 4e-6,
                        "GroupNorm C={width} t={t} c={c}: {} vs {expected}",
                        output[i]
                    );
                }
            }
        }
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn vectorized_w8_gemv_and_both_gemm_tiles_preserve_row_and_output_offsets() -> Result<()> {
    const K: usize = 256;
    const M: usize = 73;
    const ROWS: usize = 67;
    const FIRST: usize = 3;
    const OFFSET: usize = 11;
    let mut ctx = VkContext::new(&RuntimeConfig::default(), "sirloin")?;
    let code = |i: usize, j: usize| ((i * 73 + j * 17) % 253) as i32 - 126;
    let mut bytes = (0..M * K)
        .map(|i| code(i / K, i % K) as u8)
        .collect::<Vec<_>>();
    for _ in 0..M {
        bytes.extend(half(1. / 256.).to_le_bytes());
        bytes.extend([0, 0]);
    }
    for i in 0..M {
        bytes.extend(half(i as f32 / 128.).to_le_bytes());
    }
    let matrix = Tensor {
        spec: TensorEntry {
            offset: 0,
            rows: M as u32,
            cols: K as u32,
            group: K as u32,
            bytes: bytes.len() as u64,
            bits: 8,
            raw: false,
        },
        shards: vec![Shard {
            first: 0,
            rows: M as u32,
            buf: ctx.gpu.upload(&bytes)?,
        }],
    };
    let x = (0..66 * K)
        .map(|i| ((i * 19 % 31) as f32 - 15.) / 16.)
        .collect::<Vec<_>>();
    let input = ctx.gpu.upload(&x)?;
    for (order, n) in [
        (Projection::Warp, 3),
        (Projection::Warp, 13),
        (Projection::Tile, 1),
        (Projection::Tile, 16),
        (Projection::Tile, 65),
    ] {
        let sentinel = vec![123.5f32; OFFSET + ROWS * n + 1];
        let y = ctx.gpu.upload(&sentinel)?;
        let mut b = ctx.record()?;
        Linear {
            order,
            x_offset: K as u32,
            y_offset: OFFSET as u32,
            first: FIRST as u32,
            rows: ROWS as u32,
            ..Default::default()
        }
        .run(&mut b, &matrix, &input, &y, n as u32)?;
        b.submit()?;
        let values = y.read::<f32>(sentinel.len(), 0)?;
        assert_eq!(&values[..OFFSET], &sentinel[..OFFSET]);
        assert_eq!(values.last(), sentinel.last());
        for t in 0..n {
            for i in 0..ROWS {
                let r = i + FIRST;
                let dot = (0..K)
                    .map(|j| code(r, j) as f32 * x[(t + 1) * K + j] / 256.)
                    .sum::<f32>();
                assert_eq!(
                    values[OFFSET + t * ROWS + i],
                    dot + r as f32 / 128.,
                    "n={n}, t={t}, r={r}"
                );
            }
        }
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn residual_add_layer_norm_preserves_quartet_order_and_output_slice() -> Result<()> {
    let mut ctx = VkContext::new(&RuntimeConfig::default(), "sirloin")?;
    const N: usize = 7;
    const FIRST: usize = 2;
    for width in [4usize, 64, 128, 132, 384, 768, 1024, 1280, 2048] {
        let len = N * width;
        let kept = (N - FIRST) * width;
        let input = (0..len)
            .map(|i| ((i * 337 % 733) as f32 - 369.) / 73.)
            .collect::<Vec<_>>();
        let delta = (0..len)
            .map(|i| ((i * 157 % 271) as f32 - 105.) / 199.)
            .collect::<Vec<_>>();
        let mut sum = input.clone();
        for i in FIRST * width..len {
            sum[i] += delta[i];
        }
        let ln = (0..2 * width)
            .map(|i| half(((i * 23 % 71) as f32 - 19.) / 23.))
            .collect::<Vec<_>>();
        let params = ctx.gpu.upload(&ln)?;
        let residual = ctx.gpu.upload(&input)?;
        let update = ctx.gpu.upload(&delta)?;
        let expected = ctx.gpu.upload(&sum)?;
        let original = ctx.gpu.host(kept as u64)?;
        let fused = ctx.gpu.host(kept as u64)?;
        let mut b = ctx.record()?;
        b.dispatch(
            k("sirloin_frontend", 3),
            bind![&expected, &params, None, &original],
            &[width as u32, 0, (FIRST * width) as u32],
            [(N - FIRST) as u32, 1, 1],
        )?;
        b.dispatch(
            k("sirloin_frontend", 6),
            bind![&update, &params, None, &fused, &residual],
            &[width as u32, 0, (FIRST * width) as u32],
            [(N - FIRST) as u32, 1, 1],
        )?;
        b.submit()?;
        assert_eq!(
            expected.read::<u32>(len, 0)?,
            residual.read::<u32>(len, 0)?,
            "FP32 residual, D={width}"
        );
        for (i, (a, b)) in original
            .read::<u32>(kept, 0)?
            .iter()
            .zip(fused.read::<u32>(kept, 0)?)
            .enumerate()
        {
            assert_eq!(*a, b, "norm D={width}, element {i}");
        }
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}
