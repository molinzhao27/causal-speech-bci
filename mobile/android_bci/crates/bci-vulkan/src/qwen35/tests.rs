use super::*;
use crate::support;
use crate::weights::Layout;
#[path = "../../tests/kernels/qwen.rs"]
mod kernels;
#[path = "../../tests/support/qwen.rs"]
mod qwen;
mod wide;
use half::f16;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, OpenOptions},
    io::Write,
    os::unix::fs::FileExt,
};

#[test]
fn full_vocabulary_active_pages_and_global_normalization() -> Result<()> {
    const V: usize = 248_320;
    const D: usize = 32;
    let code = |r: usize, j: usize| ((r * 31 + j * 7 + r / 512) % 127) as i8 - 63;
    let scale = |r: usize| if r % 3 == 0 { 1. / 128. } else { 1. / 256. };
    let mut weights = vec![0u8; V * (D + 2)];
    for r in 0..V {
        for j in 0..D {
            weights[r * D + j] = code(r, j) as u8;
        }
        let at = V * D + 2 * r;
        weights[at..at + 2].copy_from_slice(&f16::from_f32(scale(r)).to_le_bytes());
    }
    let t = TensorEntry {
        offset: 0,
        rows: V as u32,
        cols: D as u32,
        bytes: weights.len() as u64,
        bits: 8,
        group: 32,
        raw: false,
    };
    let entries = HashMap::from([("vocab".to_string(), t)]);
    weights.resize(weights.len().next_multiple_of(16384), 0x5a);
    let sha = format!("{:x}", Sha256::digest(&weights));
    let path = std::env::temp_dir().join(format!("vulkan-tied-{}", std::process::id()));
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(&path)?;
    fs::remove_file(path)?;
    file.write_all(&weights)?;
    let nodes = [0, 511, 512, V - 513, V - 1].map(|id| [id as u32, 0, 0, 0]);
    let n = nodes.len();
    let mut edges = Vec::new();
    let mut starts = vec![0u32];
    let mut expected = Vec::new();
    let input = (0..n * D)
        .map(|i| ((i * 23 % 19) as f32 - 9.) / 32.)
        .collect::<Vec<_>>();
    let mut logits = vec![0f64; V];
    for (i, node) in nodes.iter().enumerate() {
        for (r, value) in logits.iter_mut().enumerate() {
            *value = (0..D)
                .map(|j| f64::from(input[i * D + j] * code(r, j) as f32 * scale(r)))
                .sum();
        }
        let norm = logits.iter().map(|v| v.exp()).sum::<f64>().ln();
        let first = edges.len();
        for p in (i..V / 512).step_by(n) {
            edges.push((p * 512 + (p * 31 + i) % 512) as u32);
        }
        edges.push(node[0]);
        expected.extend(edges[first..].iter().map(|&id| logits[id as usize] - norm));
        starts.push(edges.len() as u32);
    }
    let size = weights.len() as u64;
    for cfg in test_modes() {
        let mut ctx = VkContext::new(&cfg, "qwen35")?;
        let loaded = Weights::load(
            &mut ctx,
            file.try_clone()?,
            &entries,
            size,
            &sha,
            Layout::Linear,
        )?;
        let table = &loaded["vocab"];
        assert_eq!(table.shards.len(), 485);
        for (page, s) in table.shards.iter().enumerate() {
            assert_eq!(s.first as usize, page * 512);
            assert_eq!(s.rows, 512);
            assert_eq!(s.buf.size() % 16384, 0);
        }
        let gpu = &ctx.gpu;
        let ids = gpu.upload(nodes.as_flattened())?;
        let output = gpu.host((n * D) as u64)?;
        let x = gpu.upload(
            &input
                .iter()
                .map(|&a| f16::from_f32(a).to_bits())
                .collect::<Vec<_>>(),
        )?;
        let head = Head {
            rows: n as u32,
            gather: ids.clone(),
            starts: gpu.upload(&starts)?,
            tokens: gpu.upload(&edges)?,
            targets: gpu.host(edges.len() as u64)?,
        };
        let tiles = V as u32 / 16;
        let work = gpu.floats(2 * 3 * tiles)?;
        let mut b = ctx.record()?;
        // Four distinct pages for five embeddings. The normalizer still
        // has to account for every token, including unreferenced pages.
        assert_eq!(embed(&mut b, table, &ids, &output, &nodes)?, 4);
        for (first, rows) in [(0, 3), (3, 2)] {
            let before = b.barriers;
            Product::Vocabulary(&head, first).run(&mut b, table, &x, &work, rows)?;
            // All 485 shards share a single dependency on the inputs.
            assert_eq!(b.barriers - before, 1);
            b.dispatch(
                k("qwen35_projection", 4),
                bind![None, &work, None, &head.starts, None, &head.targets],
                &[tiles, first],
                [rows, 1, 1],
            )?;
            // The normalizer reads every shard's output.
            assert_eq!(b.barriers - before, 2);
        }
        b.submit()?;
        let actual = output.read::<f32>(n * D, 0)?;
        for (i, node) in nodes.iter().enumerate() {
            let r = node[0] as usize;
            for j in 0..D {
                assert_eq!(actual[i * D + j], code(r, j) as f32 * scale(r));
            }
        }
        let scores = head.targets.read::<f32>(edges.len(), 0)?;
        for (j, (&got, &want)) in scores.iter().zip(&expected).enumerate() {
            assert!(
                (f64::from(got) - want).abs() < 4e-6,
                "edge {j} got {got}, expected {want}"
            );
        }
    }
    let mut ctx = VkContext::new(&RuntimeConfig::default(), "qwen35")?;
    assert_eq!(weights.last(), Some(&0x5a));
    file.write_all_at(&[0], size - 1)?;
    assert!(matches!(
        Weights::load(
            &mut ctx,
            file.try_clone()?,
            &entries,
            size,
            &sha,
            Layout::Linear
        ),
        Err(BciError::PackValidation(_))
    ));
    file.set_len(size - 16384)?;
    assert!(Weights::load(&mut ctx, file, &entries, size, &sha, Layout::Linear).is_err());
    drop(ctx);
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn fixed_split_k_residual_and_gathered_rms_at_all_model_widths() -> Result<()> {
    const N: usize = 131; // second dispatch and a partial group of four
    const K: usize = 256;
    let selected = [130u32, 0, 128, 29, 127];
    let input = (0..N * K)
        .map(|i| f16::from_f32(((i * 73 % 167) as f32 - 83.) / 91.))
        .collect::<Vec<_>>();
    let contexts = test_modes()
        .into_iter()
        .map(|cfg| VkContext::new(&cfg, "qwen35"));
    // Also drive the production tile routing across the 128-row split on
    // hosts where the hardware KHR instruction is unavailable.
    #[cfg(not(target_os = "android"))]
    let contexts = contexts.chain(VkContext::with_scalar_matrix_reference()?.map(Ok));
    for ctx in contexts {
        let mut ctx = ctx?;
        for (width, splits) in [(1024usize, 8usize), (2048, 1), (2560, 1), (4096, 1)] {
            let weight = (0..width * K)
                .map(|i| f16::from_f32(((i * 137 % 227) as f32 - 113.) / 6550.))
                .collect::<Vec<_>>();
            let initial = (0..N * width)
                .map(|i| ((i * 47 % 193) as f32 - 96.) / 73.)
                .collect::<Vec<_>>();
            let scale = (0..width)
                .map(|i| ((i * 11 % 29) as f32 + 16.) / 32.)
                .collect::<Vec<_>>();
            let as_bits = |x: &[f16]| x.iter().map(|a| a.to_bits()).collect::<Vec<_>>();
            let gpu = &ctx.gpu;
            let wbuf = gpu.upload(&as_bits(&weight))?;
            let t = Tensor {
                spec: TensorEntry {
                    offset: 0,
                    rows: width as u32,
                    cols: K as u32,
                    bytes: wbuf.size(),
                    bits: 16,
                    group: 32,
                    raw: false,
                },
                shards: vec![crate::weights::Shard {
                    buf: wbuf,
                    first: 0,
                    rows: width as u32,
                }],
            };
            let a = Activations {
                count: N as u32,
                hidden: width as u32,
                x: gpu.upload(&initial)?,
                norm: gpu.host((width * selected.len() / 2) as u64)?,
            };
            let factors = gpu.floats((N * width * splits) as u32)?;
            let x = gpu.upload(&as_bits(&input))?;
            let scales = gpu.upload(&scale)?;
            let gather = gpu.upload(&selected)?;
            let head = Head {
                rows: selected.len() as u32,
                gather: gather.clone(),
                starts: gather.clone(),
                tokens: gather.clone(),
                targets: gather,
            };
            let mut batch = ctx.record()?;
            Product::Linear(splits as u32).run(&mut batch, &t, &x, &factors, N as u32)?;
            a.normalize(
                &mut batch,
                &scales,
                Some(&factors),
                splits as u32,
                Some(&head),
            )?;
            batch.submit()?;
            #[cfg(not(target_os = "android"))]
            if ctx.features().coopmat_enabled {
                ctx.assert_cooperative_product_used();
            }
            let out = a.x.read::<f32>(N * width, 0)?;
            let packed = a.norm.read::<u16>(width * selected.len(), 0)?;
            // No write at a row the gather didn't request.
            assert_eq!(out[width..2 * width], initial[width..2 * width]);
            for (g, &row) in selected.iter().enumerate() {
                let row = row as usize;
                let mut sum = 0.;
                for j in 0..width {
                    let mut ref_y = initial[row * width + j];
                    for z in 0..splits {
                        let mut dot = 0.;
                        for start in (32 * z..K).step_by(splits * 32) {
                            for p in start..start + 32 {
                                dot = input[row * K + p]
                                    .to_f32()
                                    .mul_add(weight[j * K + p].to_f32(), dot);
                            }
                        }
                        ref_y += dot;
                    }
                    let residual = out[row * width + j];
                    assert!(
                        (residual - ref_y).abs() < 2e-7,
                        "K split {splits}, row {row}, col {j}: {residual} versus {ref_y}"
                    );
                    sum += f64::from(ref_y).powi(2);
                }
                let inv = 1. / (sum / width as f64 + 1e-6).sqrt();
                for j in 0..width {
                    let ref_y = f64::from(out[row * width + j]) * inv * f64::from(scale[j]);
                    let got = f16::from_bits(packed[g * width + j]).to_f64();
                    assert!(
                        (ref_y - got).abs() < 0.0011,
                        "gather {g}, col {j}: {got} versus {ref_y}"
                    );
                }
            }
        }
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[path = "../../tests/support/fixtures.rs"]
mod exported;

#[test]
fn exported_tokenization_and_individual_edge_scores() -> Result<()> {
    let cases = exported::fixtures("qwen35");
    let mut max_error = 0f64;
    let mut total = 0;
    for cfg in test_modes() {
        for (pack, corpus, golden, _) in &cases {
            let engine = VulkanQwen35Backend::open(&PackSource::from_dir(pack), &cfg)?;
            let format = match corpus["format"].as_str().unwrap() {
                "rawLower" => Qwen35Format::RawLower,
                "sentPeriod" => Qwen35Format::SentPeriod,
                "spokenPrompt" => Qwen35Format::SpokenPrompt,
                _ => unreachable!(),
            };
            let candidates = corpus["candidates"].as_array().unwrap();
            let build = |share| {
                let inputs = candidates.iter().enumerate().map(|(i, v)| {
                    let seq = engine
                        .model
                        .tokenizer
                        .sequence(v.as_str().unwrap(), format, true);
                    assert_eq!(
                        seq.ids,
                        serde_json::from_value::<Vec<u32>>(golden["ids"][i].clone()).unwrap()
                    );
                    assert_eq!(seq.start, golden["starts"][i].as_u64().unwrap() as usize);
                    seq
                });
                Trie::build(
                    &inputs.collect::<Vec<_>>(),
                    engine.manifest().vocabulary,
                    share,
                    0,
                    false,
                )
            };
            let trie = build(true)?;
            let flat = build(false)?;
            let shared = engine.execute(&trie)?;
            let control = engine.execute(&flat)?;
            assert!(trie.nodes.len() < flat.nodes.len());
            assert_eq!(trie.paths.len(), candidates.len());
            for (i, (path, other)) in trie.paths.iter().zip(&flat.paths).enumerate() {
                let expected = golden["token_scores"][i].as_array().unwrap();
                assert_eq!(path.len(), expected.len());
                assert_eq!(path.len(), other.len());
                for ((&a, &b), value) in path.iter().zip(other).zip(expected) {
                    let score = f64::from(shared[a]);
                    assert!((score - f64::from(control[b])).abs() <= 1e-5);
                    max_error = max_error.max((score - value.as_f64().unwrap()).abs());
                    total += 1;
                }
            }
        }
    }
    eprintln!("Qwen {total} individual edge comparisons, max absolute error {max_error}");
    assert!(max_error < 0.001);
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn olmo2_mha_commits_only_the_chain_and_skips_siblings() -> Result<()> {
    // Identical zero queries imply an arithmetic mean per head. A sibling
    // has a large value to make any accidental cross-branch read obvious.
    const D: usize = 2048;
    let mut qkv = vec![0f32; 4 * 3 * D];
    for (row, value) in [1., 3., 99., 5.].into_iter().enumerate() {
        for j in 0..D {
            qkv[row * 3 * D + 2 * D + j] = value + (j / 128) as f32;
        }
    }
    for cfg in test_modes() {
        let mut ctx = VkContext::new(&cfg, "olmo2")?;
        let gpu = &ctx.gpu;
        let full = gpu.upload(&qkv)?;
        let tail = gpu.upload(&qkv[6 * D..])?;
        let nodes = gpu.upload(&[0, NONE, 0, 0, 0, 0, 1, 0, 0, 1, 2, 0, 0, 1, 2, 0])?;
        let forks = gpu.upload(&[0, NONE, 2, 0, 0, NONE, 2, 0])?;
        let cache = gpu.floats((2 * 16 * 2 * D) as u64)?;
        let first = gpu.host((4 * D / 2) as u64)?;
        let second = gpu.host(D as u64)?;
        let mut b = ctx.record()?;
        b.dispatch(
            k("olmo2", 3),
            bind![&full, None, None, &first, &nodes],
            &[15, 0],
            [16, 4, 1],
        )?;
        b.dispatch(
            k("olmo2", 4),
            bind![&full, None, None, None, None, None, &cache],
            &[15, 0],
            [32, 2, 1],
        )?;
        b.dispatch(
            k("olmo2", 3),
            bind![&tail, None, None, &second, &forks, None, &cache],
            &[15, 2],
            [16, 2, 1],
        )?;
        b.submit()?;
        let rows = first.read::<u16>(4 * D, 0)?;
        assert_eq!(&rows[2 * D..], second.read::<u16>(2 * D, 0)?);
        for j in 0..D {
            assert_eq!(
                f16::from_bits(rows[3 * D + j]).to_f32(),
                3. + (j / 128) as f32
            );
        }
    }
    Ok(())
}
