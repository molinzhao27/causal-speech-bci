//! Two-layer controls use the complete projection widths and nonuniform
//! coefficients. The optional 32-layer export stubs check pack ingestion
//! and memory limits independently of the numerical controls here.
use super::*;

#[test]
fn wide_queries_repeat_adjacent_keys_and_select_all_four_gqa_value_heads() -> Result<()> {
    enable_validation();
    let mut ctx = VkContext::new(&RuntimeConfig::default(), "qwen35")?;
    let gpu = &ctx.gpu;
    let nodes = gpu.upload(&[0u32, NONE, 0, 0])?;
    let mut input = vec![0f32; 12288];
    for h in 0..16 {
        input[h * 128 + h] = 1.;
        input[2048 + h * 128 + 127 - h] = 1.;
    }
    for h in 0..32 {
        input[4096 + h * 128 + 2 * h] = 1.;
    }
    let mixed = gpu.upload(&input)?;
    let conv = gpu.upload(&vec![1f32; 4 * 8192])?;
    let activation = gpu.upload(&[0u32; 2048])?;
    let ab = gpu.upload(&vec![0f32; 64 * 4096])?;
    let gates = gpu.upload(&[0f32; 192])?;
    let factors = gpu.host(12288u32)?;
    let params = gpu.host(64u32)?;
    let mut gqa = vec![0f32; 10240];
    for i in 0..1024 {
        gqa[9216 + i] = (i + 1) as f32 / 1024.;
    }
    let queries = gpu.upload(&gqa)?;
    let output = gpu.host(2048u32)?;
    let mut b = ctx.record()?;
    b.dispatch(
        k("qwen35_attention", 0).fusion(1),
        bind![
            &mixed,
            &nodes,
            &conv,
            &activation,
            &ab,
            &gates,
            &factors,
            &params
        ],
        &[4096, 0, 0, 0, 32, 16, 2048, 3072, 1024, 4096 * 32],
        [32, 1, 1],
    )?;
    b.dispatch(
        k("qwen35_attention", 3).fusion(1),
        bind![&queries, &nodes, None, &output],
        &[0, 0, 0, 16, 4, 64, 2560, 1024],
        [16, 1, 1],
    )?;
    b.submit()?;
    let qkv = factors.read::<f32>(12288, 0)?;
    let values = output.read::<u16>(4096, 0)?;
    for h in 0..32 {
        for (part, (col, magnitude)) in [(h / 2, 0.08838835), (127 - h / 2, 1.), (2 * h, 0.7310586)]
            .into_iter()
            .enumerate()
        {
            for i in 0..128 {
                let x = qkv[(3 * h + part) * 128 + i];
                let expected = if i == col { magnitude } else { 0. };
                assert!(
                    (x - expected).abs() < 2e-6,
                    "head {h} part {part} at {i}: {x}"
                );
            }
        }
    }
    for (i, &v) in values.iter().enumerate() {
        let source = (i / 256 / 4) * 256 + i % 256;
        assert_eq!(f16::from_bits(v).to_f32(), 0.5 * gqa[9216 + source]);
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

fn wide_model(hidden: u32, intermediate: u32) -> Result<VulkanQwen35Backend> {
    let tiny = qwen::build(2);
    let mut ctx = VkContext::new(&RuntimeConfig::default(), "qwen35")?;
    let (mut m, tokenizer, _) = pack::qwen(&mut ctx, &Files(&tiny.source()))?;
    m.hidden = hidden;
    m.intermediate = intermediate;
    m.tensors.clear();
    let path = tiny.0.join("wide.bin");
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(path)?;
    let mut sha = Sha256::new();
    let mut end = 0u64;
    let mut seed = 42u32;
    let mut add = |name: &str, rows: u32, cols: u32, bits: u32| -> Result<()> {
        let offset = end.next_multiple_of(256);
        let pad = &([0; 256])[..(offset - end) as usize];
        sha.update(pad);
        file.write_all(pad)?;
        let count = (rows * cols) as usize;
        let mut bytes = Vec::new();
        if bits == 0 {
            for i in 0..count {
                let x = if name.ends_with(".ab")
                    || name.ends_with(".conv")
                    || (name.ends_with(".gate") && i < 64)
                {
                    ((i * 31 % 53) as f32 - 26.) / 128.
                } else {
                    1.
                };
                bytes.extend_from_slice(&x.to_le_bytes());
            }
        } else {
            let codes = count * bits as usize / 8;
            bytes.resize(codes, 0);
            for word in bytes.as_chunks_mut::<4>().0 {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                word.copy_from_slice(&seed.to_le_bytes());
            }
            // 'a' and 'b' have equal output rows only on the untied model.
            if name == "lm_head" {
                let pitch = codes / rows as usize;
                bytes.copy_within(97 * pitch..98 * pitch, 98 * pitch);
            }
            let scale = if bits == 8 { 1. / 1024. } else { 1. / 512. };
            for _ in 0..count / 32 {
                bytes.extend_from_slice(&f16::from_f32(scale).to_le_bytes());
                if bits == 4 {
                    bytes.extend_from_slice(&f16::from_f32(-7.5 * scale).to_le_bytes());
                }
            }
        }
        sha.update(&bytes);
        file.write_all(&bytes)?;
        end = offset + bytes.len() as u64;
        m.tensors.insert(
            name.into(),
            TensorEntry {
                offset,
                bytes: bytes.len() as u64,
                rows,
                cols,
                bits,
                group: if bits == 0 { 0 } else { 32 },
                raw: bits == 0,
            },
        );
        Ok(())
    };
    add("vocab", 320, hidden, 8)?;
    if hidden == 4096 {
        add("lm_head", 320, hidden, 4)?;
    }
    add("norm", 1, hidden, 0)?;
    for (i, input) in [12288, 10240].into_iter().enumerate() {
        for (key, r, c, bits) in [
            ("pre", 1, hidden, 0),
            ("post", 1, hidden, 0),
            ("in", input, hidden, 4),
            ("out", hidden, 4096, 4),
            ("ff", 2 * intermediate, hidden, 4),
            ("down", hidden, intermediate, 4),
        ] {
            add(&format!("{i}.{key}"), r, c, bits)?;
        }
    }
    add("0.ab", 64, hidden, 0)?;
    add("0.conv", 4, 8192, 0)?;
    add("0.gate", 1, 192, 0)?;
    add("1.qk", 1, 512, 0)?;
    m.weight_bytes = end.next_multiple_of(16384);
    file.set_len(m.weight_bytes)?;
    sha.update(&[0; 16384][..(m.weight_bytes - end) as usize]);
    m.weight_sha256 = format!("{:x}", sha.finalize());
    let weights = Weights::load(
        &mut ctx,
        file,
        &m.tensors,
        m.weight_bytes,
        &m.weight_sha256,
        Layout::Linear,
    )?;
    VulkanQwen35Backend::from_parts(ctx, m, tokenizer, weights)
}

fn check_descriptor_splits(model: &VulkanQwen35Backend) -> Result<()> {
    // Force several splits on a short trie. Pairs of final tokens share
    // one predicting row. The boundary prediction lives in the last row.
    let mut paths = Vec::new();
    for branch in 1..=8 {
        for &stop in b".?" {
            let mut ids = vec![0, 1, 2, 3, 4];
            ids.extend([branch; 7]);
            ids.push(u32::from(stop));
            paths.push(Sequence { ids, start: 1 });
        }
    }
    let m = model.manifest();
    let mut engine = model.model.lock()?;
    let limit = 16 * 4 * u64::from(m.linear_in_dim());
    for shared in [false, true] {
        let trie = Trie::build(&paths, m.vocabulary, shared, 0, false)?;
        assert!(trie.nodes.len() > 32);
        let (whole, _) = engine.execute(m, &trie, None, 0, 0)?;
        let (split, _) = engine.execute_limited(m, &trie, None, 0, 0, limit)?;
        assert_eq!(whole, split);
    }
    let mut run = |range| -> Result<_> {
        let mut cache = PrefixCache::new(&engine.ctx.gpu, m, CacheLayout::Compact)?;
        let mut scores = Vec::new();
        for (prefix, advance) in [(0, 2), (2, 3), (5, 0)] {
            let trie = Trie::build(&paths, m.vocabulary, true, prefix, false)?;
            let (lp, _) = engine.execute_limited(
                m,
                &trie,
                Some(&mut cache),
                prefix as u32,
                advance,
                range,
            )?;
            scores.push(lp);
        }
        Ok(scores)
    };
    assert_eq!(run(limit)?, run(128 << 20)?);
    Ok(())
}

#[test]
fn nonuniform_4b_and_9b_widths_cover_cache_layouts_and_untied_output() -> Result<()> {
    enable_validation();
    let raw = Qwen35Format::RawLower;
    for (d, ff) in [(2560, 9216), (4096, 12288)] {
        let mut model = wide_model(d, ff)?;
        check_descriptor_splits(&model)?;
        let inputs = ["abcde", "abcdx", "abcde", "bcd"].map(String::from);
        let shared = model.score_candidates(&inputs, raw, false)?;
        let terms = model.token_scores().to_vec();
        assert_eq!(terms[0], terms[2]);
        assert!((shared[0] - shared[1]).abs() > 1e-3);
        assert_eq!(terms[0][0] == terms[3][0], d == 4096);
        let flat = model.score_candidates(&inputs, raw, true)?;
        let mut error = 0f64;
        for (i, (&sum, path)) in flat.iter().zip(model.token_scores()).enumerate() {
            error = error.max((sum - shared[i]).abs());
            assert_eq!(path.len(), terms[i].len());
            for (&x, &y) in path.iter().zip(&terms[i]) {
                error = error.max((x - y).abs());
            }
        }
        let before = "c".repeat(61);
        let conversation = [format!("{before}\nabc")];
        model.score_candidates(&conversation, raw, false)?;
        let reference = model.token_scores()[0][62..]
            .iter()
            .map(|&x| x as f32)
            .collect::<Vec<_>>();
        for layout in [
            CacheLayout::Factors,
            CacheLayout::Compact,
            CacheLayout::Dense,
        ] {
            let mut s = incremental::Session::with_layout(Arc::clone(&model.model), layout)?;
            s.prefill_prefix(&["a".into(), "next".into()], raw)?;
            let advancing = s.score_incremental(
                &inputs[..3],
                raw,
                true,
                Some(&["abc".into(), "next".into()]),
            )?;
            assert_eq!(
                (advancing.cache_hit_tokens, advancing.advanced_tokens),
                (2, 2)
            );
            let tail = s.score_incremental(&inputs[..2], raw, true, None)?;
            assert_eq!(tail.cache_hit_tokens, 4);
            for run in [advancing, tail] {
                for (i, path) in run.tokens.iter().enumerate() {
                    assert_eq!(path.len(), terms[i].len());
                    error = error.max((run.scores[i] - shared[i]).abs());
                    for (&x, &y) in path.iter().zip(&terms[i]) {
                        error = error.max((f64::from(x) - y).abs());
                    }
                }
            }

            // Growing from 63 to 65 crosses both the dense promotion
            // threshold and the first GQA slab. A fresh, one-shot prefill
            // must produce the same suffix in that layout.
            s.set_conversation_context(std::slice::from_ref(&before), raw)?;
            assert_eq!(s.cached_token_count(), 63);
            s.prefill_prefix(&["ab".into(), "next".into()], raw)?;
            let grown = s.score_incremental(&["abc".into()], raw, false, None)?;
            assert_eq!(grown.cache_hit_tokens, 65);
            s.reset_turn();
            s.prefill_prefix(&[format!("{before}\nab"), "next".into()], raw)?;
            let fresh = s.score_incremental(&conversation, raw, false, None)?;
            assert_eq!(fresh.cache_hit_tokens, 65);
            assert_eq!(grown.tokens[0], fresh.tokens[0][62..]);
            if layout != CacheLayout::Dense {
                assert_eq!(grown.tokens[0], reference);
            }
        }
        eprintln!("D={d} FF={ff} shared, flat, exact and compact token/path error {error}, scores {shared:?}");
        assert!(error <= 1e-4);
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}
