//! Unit tests with access to the engine's private queue and buffer layout.
use super::*;
use ash::vk;

#[test]
fn failed_advance_invalidates_state_and_memo_but_a_read_failure_does_not() -> Result<()> {
    let pack = qwen::build(2);
    let mut model = VulkanQwen35Backend::open(&pack.source(), &RuntimeConfig::default())?;
    let warm = model.model.lock()?.ctx.resource_counts().0;
    let raw = Qwen35Format::RawLower;
    let long = "a".repeat(64);
    let prefix = [long.clone(), "next".into()];
    let texts = [format!("{long}x!"), format!("{long}y")];
    let reference = model.score_candidates(&texts, raw, false)?;
    for layout in [
        CacheLayout::Factors,
        CacheLayout::Compact,
        CacheLayout::Dense,
    ] {
        let mut session = incremental::Session::with_layout(Arc::clone(&model.model), layout)?;
        session.prefill_prefix(&["a".repeat(62), "next".into()], raw)?;
        assert_eq!(session.cached_token_count(), 63);
        let first = session.score_incremental(&texts, raw, true, None)?;
        assert_eq!(first.scores, reference);
        let before = model.model.lock()?.ctx.submissions;
        let memo = session.score_incremental(&texts, raw, true, None)?;
        assert!(memo.memo_hit && memo.gpu_ms == 0.);
        assert_eq!(model.model.lock()?.ctx.submissions, before);

        // The first layer has already written new state and copied the old
        // KV slab by the time the injected wait error reaches the host.
        model.model.lock()?.ctx.fault = Some((true, vk::Result::ERROR_OUT_OF_HOST_MEMORY));
        assert!(matches!(
            session.prefill_prefix(&prefix, raw),
            Err(BciError::Backend(_))
        ));
        assert_eq!(session.cached_token_count(), 0);
        let rebuilt = session.score_incremental(&texts, raw, true, Some(&prefix))?;
        assert!(rebuilt.rolled_back && !rebuilt.memo_hit);
        assert_eq!((rebuilt.cache_hit_tokens, rebuilt.advanced_tokens), (0, 65));
        assert_eq!(rebuilt.scores, reference);
        let fresh = [format!("{long}fresh")];
        model.model.lock()?.ctx.fault = Some((true, vk::Result::ERROR_OUT_OF_HOST_MEMORY));
        assert!(matches!(
            session.score_incremental(&fresh, raw, true, None),
            Err(BciError::Backend(_))
        ));
        assert_eq!(session.cached_token_count(), 65);
        let retry = session.score_incremental(&fresh, raw, true, None)?;
        assert!(!retry.rolled_back && !retry.memo_hit);
        assert_eq!(retry.cache_hit_tokens, 65);
        let expected = model.score_candidates(&fresh, raw, false)?;
        if layout == CacheLayout::Dense {
            assert!((retry.scores[0] - expected[0]).abs() < 0.01);
        } else {
            assert_eq!(retry.scores, expected);
        }

        // Exercise successful growth through the dense promotion point too.
        session.reset_turn();
        session.prefill_prefix(&["a".repeat(62), "next".into()], raw)?;
        session.prefill_prefix(&prefix, raw)?;
        let grown = session.score_incremental(&fresh, raw, true, None)?;
        assert_eq!(grown.cache_hit_tokens, 65);
        assert_eq!(grown.scores, retry.scores);
    }
    assert_eq!(model.model.lock()?.ctx.resource_counts().0, warm);
    let mut session = model.create_incremental_session()?.unwrap();
    session.score_incremental(&texts, raw, true, None)?;
    model.model.lock()?.ctx.fault = Some((false, vk::Result::ERROR_DEVICE_LOST));
    assert!(matches!(
        model.score_candidates(&texts, raw, false),
        Err(BciError::DeviceLost(_))
    ));
    assert!(matches!(
        session.score_incremental(&texts, raw, true, None),
        Err(BciError::DeviceLost(_))
    ));
    assert!(matches!(
        session.prefill_prefix(&prefix, raw),
        Err(BciError::DeviceLost(_))
    ));
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn wide_vocabulary_matches_four_row_head_including_two_billion_parameter_slices() -> Result<()> {
    const N: u32 = 67;
    let mut ctx = VkContext::new(&RuntimeConfig::default(), "qwen35")?;
    for (bits, cols, rows) in [
        (4, 96, 352),
        (6, 96, 352),
        (8, 96, 352),
        (16, 96, 352),
        (8, 2048, 16384 + 512),
    ] {
        let mut bytes = qwen::quantized(rows as usize, cols as usize, bits, false);
        let t = TensorEntry {
            offset: 0,
            rows,
            cols,
            bytes: bytes.len() as u64,
            bits: bits as u32,
            group: if bits == 16 { 0 } else { 32 },
            raw: false,
        };
        bytes.resize(bytes.len().next_multiple_of(16384), 0);
        let pack = support::Pack::new();
        let digest = pack.write("tied.bin", &bytes);
        let weights = Weights::load(
            &mut ctx,
            fs::File::open(pack.0.join("tied.bin"))?,
            &HashMap::from([("vocab".into(), t)]),
            bytes.len() as u64,
            &digest,
            Layout::Linear,
        )?;
        let table = &weights["vocab"];
        if cols == 2048 {
            assert_eq!(
                table.shards.iter().map(|s| s.rows).collect::<Vec<_>>(),
                [16384, 512]
            );
        }
        let gpu = &ctx.gpu;
        let input = (0..N * cols)
            .map(|i| f16::from_f32(((i * 43 % 257) as f32 - 128.) / 512.).to_bits())
            .collect::<Vec<_>>();
        let x = gpu.upload(&input)?;
        let nodes = [0, rows - 1, rows.saturating_sub(512)].map(|id| [id, NONE, 0, 0]);
        let ids = gpu.upload(nodes.as_flattened())?;
        let embedded = gpu.host(3 * cols)?;
        let targets = (0..N)
            .flat_map(|i| [i * 23 % rows, if i % 2 == 0 { 0 } else { rows - 1 }])
            .collect::<Vec<_>>();
        let head = Head {
            rows: N,
            gather: ids.clone(),
            starts: gpu.upload(&(0..=N).map(|i| i * 2).collect::<Vec<_>>())?,
            tokens: gpu.upload(&targets)?,
            targets: gpu.host(2 * N)?,
        };
        let work = gpu.floats(64 * rows / 8)?;
        let mut b = ctx.record()?;
        assert_eq!(
            embed(&mut b, table, &ids, &embedded, &nodes)?,
            table.shards.len()
        );
        b.submit()?;
        if cols == 2048 {
            let output = embedded.read::<f32>((3 * cols) as usize, 0)?;
            for (i, node) in nodes.iter().enumerate() {
                let offset = (node[0] * cols) as usize;
                for j in 0..cols as usize {
                    let scale_at = (rows * cols) as usize + 2 * ((offset + j) / 32);
                    let scale =
                        f16::from_le_bytes(bytes[scale_at..scale_at + 2].try_into().unwrap())
                            .to_f32();
                    assert_eq!(
                        output[i * cols as usize + j],
                        scale * f32::from(bytes[offset + j] as i8)
                    );
                }
            }
        }
        let mut run = |step: u32| -> Result<Vec<f32>> {
            head.targets.write(&vec![f32::NAN; targets.len()], 0)?;
            for base in (0..N).step_by(step as usize) {
                let n = step.min(N - base);
                let before = ctx.submissions;
                let mut b = ctx.record()?;
                Product::Vocabulary(&head, base).run(&mut b, table, &x, &work, n)?;
                b.dispatch(
                    k("qwen35_projection", 4),
                    bind![None, &work, None, &head.starts, None, &head.targets],
                    &[rows / 16, base],
                    [n, 1, 1],
                )?;
                b.submit()?;
                // A 16384 x 2048 page needs both 32-row slices, then the
                // last page gets a third submission under the 2^30 budget.
                assert_eq!(
                    ctx.submissions - before,
                    if cols == 2048 && n == 64 { 3 } else { 1 }
                );
            }
            let scores = head.targets.read::<f32>(targets.len(), 0)?;
            assert!(scores.iter().all(|v| v.is_finite() && *v <= 0.));
            Ok(scores)
        };
        assert_eq!(run(64)?, run(4)?, "W{bits}, {cols} channels");
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}
