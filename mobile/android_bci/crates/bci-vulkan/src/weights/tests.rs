use super::*;
use half::f16;

#[path = "../../tests/kernels/speech.rs"]
mod kernels;

const ROWS: usize = 35;
const D: usize = 137;
fn half(v: f32) -> u16 {
    f16::from_f32(v).to_bits()
}

// Odd dimensions force partial tiles, tail lanes, and split W6 codes.
// Dyadic values keep dot products exact for every reduction order.
fn matrix(ctx: &VkContext, bits: usize) -> Result<(Tensor, Vec<Vec<f32>>, Vec<f32>)> {
    let stride = D.next_multiple_of(32);
    let group = match bits {
        16 => 0,
        8 => stride,
        _ => 32,
    };
    let mut words = vec![0u32; ROWS * stride * bits / 32];
    let mut scales = Vec::new();
    let mut rows = vec![vec![0.; D]; ROWS];
    let mut bias = Vec::new();
    for (i, row) in rows.iter_mut().enumerate() {
        bias.push(((i * 11 % 15) as f32 - 7.) / 32.);
        for (j, v) in row.iter_mut().enumerate() {
            let g = j.checked_div(group).unwrap_or(0);
            let scale = if (i + g) % 2 == 0 {
                1. / 256.
            } else {
                1. / 512.
            };
            let shift = if bits == 8 {
                0.
            } else {
                -scale * (1 << (bits - 1)) as f32
            };
            if group != 0 && j % group == 0 {
                scales.push(u32::from(half(scale)) | (u32::from(half(shift)) << 16));
            }
            let val = i * 17 + j * 113;
            let code = if bits == 16 {
                *v = ((val % 23) as f32 - 11.) / 128.;
                u32::from(half(*v))
            } else {
                let code = (val % (1 << bits)) as u32;
                let signed = if bits == 8 {
                    f32::from(code as i8)
                } else {
                    code as f32
                };
                *v = signed * scale + shift;
                code
            };
            let k = (i * stride + j) * bits;
            words[k / 32] |= code << (k % 32);
            if k % 32 + bits > 32 {
                words[k / 32 + 1] |= code >> (32 - k % 32);
            }
        }
    }
    words.extend(scales);
    let mut bytes = words
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    bytes.extend(bias.iter().flat_map(|&v| half(v).to_le_bytes()));
    let spec = TensorEntry {
        offset: 0,
        bytes: bytes.len() as u64,
        rows: ROWS as u32,
        cols: D as u32,
        bits: bits as u32,
        group: group as u32,
        raw: false,
    };
    let buf = ctx.gpu.upload(&bytes)?;
    Ok((
        Tensor {
            spec,
            shards: vec![Shard {
                buf,
                first: 0,
                rows: ROWS as u32,
            }],
        },
        rows,
        bias,
    ))
}
fn gelu(z: f32) -> f32 {
    let x = f64::from(z);
    let a = x.abs() * std::f64::consts::FRAC_1_SQRT_2;
    let t = 1. / (1. + 0.3275911 * a);
    let p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    let erf = 1. - p * (-a * a).exp();
    (x * 0.5 * (1. + erf.copysign(x))) as f32
}
#[test]
fn gemv_tiled_gemm_all_fusions_and_embeddings() -> Result<()> {
    for cfg in test_modes() {
        let mut ctx = VkContext::new(&cfg, "sirloin")?;
        let x = (0..66 * D)
            .map(|i| ((i * 23 % 31) as f32 - 15.) / 32.)
            .collect::<Vec<_>>();
        let src = ctx.gpu.upload(&x)?;
        for bits in [4, 6, 8, 16] {
            let (tensor, rows, bias) = matrix(&ctx, bits)?;
            for n in [1, 3, 4, 5, 9, 16, 17, 64, 65] {
                for fusion in [
                    Fusion::None,
                    Fusion::Residual,
                    Fusion::Gelu,
                    Fusion::RoundLogits,
                ] {
                    let output = ctx.gpu.upload(&x[..n * ROWS])?;
                    let mut b = ctx.record()?;
                    Linear {
                        fusion,
                        x_offset: D as u32,
                        ..Default::default()
                    }
                    .run(&mut b, &tensor, &src, &output, n as u32)?;
                    b.submit()?;
                    let values = output.read::<f32>(n * ROWS, 0)?;
                    for (index, &actual) in values.iter().enumerate() {
                        let (t, r) = (index / ROWS, index % ROWS);
                        let dot = rows[r]
                            .iter()
                            .zip(&x[(t + 1) * D..])
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            + bias[r];
                        let expected = match fusion {
                            Fusion::None => dot,
                            Fusion::Residual => dot + x[index],
                            Fusion::Gelu => gelu(dot),
                            Fusion::RoundLogits => f16::from_f32(dot).to_f32(),
                        };
                        assert!(
                            (actual - expected).abs() <= 1e-6,
                            "W{bits} x {n} at {index}, got {actual}, expected {expected}"
                        );
                    }
                }
            }
            let inputs = ctx.gpu.upload(&[29u32, 4])?;
            let dst = ctx.gpu.host(2 * D as u64)?;
            let mut b = ctx.record()?;
            embedding(&mut b, &tensor, &inputs, &src, &dst, 2, None)?;
            b.submit()?;
            for (j, value) in dst.read::<f32>(2 * D, 0)?.into_iter().enumerate() {
                assert_eq!(value, rows[if j < D { 29 } else { 4 }][j % D] + x[j]);
            }
            for fusion in [Fusion::None, Fusion::RoundLogits] {
                let linear = Linear {
                    order: Projection::Vocabulary,
                    fusion,
                    x_offset: D as u32,
                    ..Default::default()
                };
                let all = ctx.gpu.host(16 * ROWS as u64)?;
                let one = ctx.gpu.host(ROWS as u64)?;
                let mut b = ctx.record()?;
                linear.run(&mut b, &tensor, &src, &all, 16)?;
                b.submit()?;
                let joined = all.read::<f32>(16 * ROWS, 0)?;
                for (t, row) in joined.chunks(ROWS).enumerate() {
                    let mut b = ctx.record()?;
                    Linear {
                        x_offset: ((t + 1) * D) as u32,
                        ..linear
                    }
                    .run(&mut b, &tensor, &src, &one, 1)?;
                    b.submit()?;
                    assert_eq!(row, one.read::<f32>(ROWS, 0)?);
                }
            }
        }
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn staged_speech_planes_and_cross_shard_row_slices() -> Result<()> {
    use std::{fs, io::Write, sync::Arc};
    const TABLE: usize = 1221;
    const COLS: usize = 64;
    const ROW_BYTES: usize = COLS + 4 + 2;
    let code = |i: usize, j: usize| ((i * 43 + j * 13) % 251) as i32 - 125;
    let scale = |i: usize| if i % 2 == 0 { 1. / 256. } else { 1. / 512. };
    let bias = |i: usize| ((i * 11 % 31) as f32 - 15.) / 32.;
    let mut bytes = Vec::new();
    for i in 0..TABLE {
        bytes.extend((0..COLS).map(|j| code(i, j) as u8));
    }
    for i in 0..TABLE {
        bytes.extend_from_slice(&half(scale(i)).to_le_bytes());
        bytes.extend_from_slice(&[0, 0]);
    }
    for i in 0..TABLE {
        bytes.extend_from_slice(&half(bias(i)).to_le_bytes());
    }
    assert_eq!(bytes.len(), TABLE * ROW_BYTES);
    let directory = HashMap::from([(
        "cross_kv".to_string(),
        TensorEntry {
            rows: TABLE as u32,
            cols: COLS as u32,
            group: COLS as u32,
            offset: 0,
            bytes: bytes.len() as u64,
            bits: 8,
            raw: false,
        },
    )]);
    bytes.resize(bytes.len().next_multiple_of(16384), 0x78);
    let digest = format!("{:x}", Sha256::digest(&bytes));
    let path = std::env::temp_dir().join(format!("bci-speech-shard-{}", std::process::id()));
    let mut file = fs::OpenOptions::new()
        .create_new(true)
        .read(true)
        .write(true)
        .open(&path)?;
    fs::remove_file(path)?;
    file.write_all(&bytes)?;
    let x = (0..7 * COLS)
        .map(|i| ((i * 37 % 53) as f32 - 26.) / 32.)
        .collect::<Vec<_>>();
    for cfg in test_modes() {
        let mut gpu = Device::create(&cfg)?;
        // Simulate a much smaller descriptor range and force staging without
        // changing any features or requirements of the real compute device.
        let d = Arc::get_mut(&mut gpu).unwrap();
        d.caps.max_storage_buffer_range = 64 * 1024;
        d.props.device_type = ash::vk::PhysicalDeviceType::DISCRETE_GPU;
        let mut ctx = VkContext::with_device(gpu, &cfg, "sirloin")?;
        let w = Weights::load(
            &mut ctx,
            file.try_clone()?,
            &directory,
            bytes.len() as u64,
            &digest,
            Layout::Speech,
        )?;
        let t = &w["cross_kv"];
        assert_eq!(
            t.shards.iter().map(|s| s.rows).collect::<Vec<_>>(),
            [512, 512, 197]
        );
        assert!(t
            .shards
            .iter()
            .all(|s| !s.buf.mapped() && s.buf.size() <= 64 * 1024));
        let src = ctx.gpu.upload(&x)?;
        for (first, n, count) in [(0, TABLE, 1), (509, 533, 7), (1023, 198, 3)] {
            let dst = ctx.gpu.host((n * count) as u64)?;
            let mut b = ctx.record()?;
            Linear {
                first: first as u32,
                rows: n as u32,
                ..Default::default()
            }
            .run(&mut b, t, &src, &dst, count as u32)?;
            b.submit()?;
            let actual = dst.read::<f32>(count * n, 0)?;
            for (k, v) in actual.into_iter().enumerate() {
                let i = first + k % n;
                let row = k / n;
                let y = bias(i)
                    + (0..COLS)
                        .map(|j| code(i, j) as f32 * scale(i) * x[row * COLS + j])
                        .sum::<f32>();
                assert_eq!(v, y, "input {row}, output feature {i}");
            }
        }
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}
