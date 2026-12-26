use super::*;
use half::f16;

#[test]
fn warp_round_and_cache() -> Result<()> {
    let base = std::env::temp_dir().join(format!("bci-vk-cache-{}", std::process::id()));
    let path = base.with_extension("sirloin");
    let mut cfg = RuntimeConfig {
        pipeline_cache_path: Some(base),
        ..Default::default()
    };
    for mode in 0..3 {
        cfg.force_virtual_subgroup16 = mode == 1;
        cfg.force_split_lane = mode == 2;
        let mut ctx = VkContext::new(&cfg, "sirloin")?;
        eprintln!(
            "GPU {:?}, mode {mode}, local {}, timestamp bits {}, software FP16 {}",
            ctx.caps(),
            ctx.gpu.local_size,
            ctx.gpu.timestamp_bits,
            ctx.software_half
        );
        let split = cfg.force_split_lane
            || std::env::var_os("BCI_VULKAN_FORCE_SPLIT_LANE").is_some_and(|v| v == "1");
        let forced = split
            || cfg.force_virtual_subgroup16
            || std::env::var_os("BCI_VULKAN_FORCE_VIRTUAL_SUBGROUP_16").is_some_and(|v| v == "1");
        assert_eq!(ctx.gpu.force16, forced);
        if mode > 0 {
            assert!(ctx.cache.loaded);
        }
        let values = (0..64)
            .map(|i| match i % 5 {
                0 => 10000.0,
                1 => -10000.0,
                _ => (i as f32).sin() * 0.01,
            })
            .collect::<Vec<_>>();
        let src = ctx.gpu.allocate(256, Memory::Device)?;
        ctx.fill(&src, 0, buffer::bytes(&values))?;
        let dst = ctx.gpu.host(64u32 * 9)?;
        let mut b = ctx.record()?;
        b.dispatch(k("warp_test", 0), bind![&src, &dst], &[], [2, 1, 1])?;
        let ms = b.submit()?;
        assert!(ms.is_finite() && ms >= 0.);
        let out = dst.read::<f32>(64 * 9, 0)?;
        for j in 0..64 {
            let base = j & !31;
            let mut a = values[base..base + 32].to_vec();
            let lo = a.iter().copied().reduce(f32::min).unwrap();
            let hi = a.iter().copied().reduce(f32::max).unwrap();
            for d in [1, 2, 4, 8, 16] {
                for i in (0..32).step_by(2 * d) {
                    a[i] += a[i + d];
                }
            }
            assert_eq!(
                out[j * 9..j * 9 + 8],
                [
                    a[0],
                    lo,
                    hi,
                    values[j ^ 16],
                    values[base + 19],
                    17.,
                    1.,
                    f32::from(forced)
                ]
            );
            if split {
                assert_ne!(out[j * 9 + 8], out[(j ^ 16) * 9 + 8]);
            }
        }
        let mut boundaries = Vec::new();
        for h in 0..0x7c00 {
            let a = f16::from_bits(h).to_f32();
            let b = if h == 0x7bff {
                65536.
            } else {
                f16::from_bits(h + 1).to_f32()
            };
            let tie = (a + b) * 0.5;
            boundaries.extend([
                tie,
                -tie,
                f32::from_bits(tie.to_bits() - 1),
                f32::from_bits(tie.to_bits() + 1),
            ]);
        }
        assert!(ctx.round_matches(&boundaries)?);
        // Cover the integer fallback even on devices with native RTE.
        ctx.software_half = true;
        assert!(ctx.round_matches(&boundaries)?);
        assert!(ctx.cache.save()?);
    }
    let mut damaged = std::fs::read(&path)?;
    *damaged.last_mut().unwrap() ^= 1;
    std::fs::write(&path, &damaged)?;
    {
        let mut ctx = VkContext::new(&cfg, "sirloin")?;
        assert!(!ctx.cache.loaded);
        let dst = ctx.gpu.host(1u32)?;
        ctx.fault = Some((true, vk::Result::ERROR_OUT_OF_HOST_MEMORY));
        let mut b = ctx.record()?;
        b.copy(&b.gpu().upload(&[0x12345678u32])?, &dst, 4, 0, 0)?;
        assert!(matches!(b.submit(), Err(BciError::Backend(_))));
        assert_eq!(dst.read::<u32>(1, 0)?, [0x12345678]);
        ctx.fault = Some((false, vk::Result::ERROR_DEVICE_LOST));
        assert!(matches!(
            ctx.record()?.submit(),
            Err(BciError::DeviceLost(_))
        ));
        assert!(!ctx.cache.save()?);
        assert!(matches!(ctx.record(), Err(BciError::DeviceLost(_))));
    }
    assert_eq!(std::fs::read(&path)?, damaged);
    std::fs::remove_file(path)?;
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn timestamp_mask_and_wide_grid() {
    assert_eq!(timestamp_delta(0xfffe, 1, 16), 3);
    assert_eq!(timestamp_delta(u64::MAX, 1, 64), 2);
    assert_eq!(timestamp_delta(1, 2, 0), 0);
    let [x, y, z] = elements(2556 * 1280);
    assert!(x <= 65535 && y > 1 && x * y * z * 32 >= 2556 * 1280);
}

#[test]
fn wide_revision_saved_entry_covers_second_grid_row() -> Result<()> {
    const D: usize = 1280;
    const SINK: usize = 4 * D;
    const USED: usize = 2556 * D;
    const N: usize = 2560 * D;
    const OFFSET: usize = 17;
    let source = (0..OFFSET + USED - SINK)
        .map(|i| (i % 113) as f32 / 128.)
        .collect::<Vec<_>>();
    let pos = (0..USED)
        .map(|i| (i % 107) as f32 / 64.)
        .collect::<Vec<_>>();
    for cfg in crate::test_modes() {
        let mut ctx = VkContext::new(&cfg, "sirloin")?;
        let saved = ctx.gpu.upload(&source)?;
        let positions = ctx.gpu.upload(&pos)?;
        let out = ctx.gpu.host(N as u64)?;
        out.write(&vec![f32::NAN; N], 0)?;
        let mut b = ctx.record()?;
        b.dispatch(
            k("sirloin_revision", 4),
            bind![&saved, None, &positions, &out],
            &[USED as u32, SINK as u32, 0, N as u32, OFFSET as u32],
            elements(N as u32),
        )?;
        b.submit()?;
        let actual = out.read::<f32>(N, 0)?;
        for (i, &value) in actual.iter().enumerate() {
            let expected = match i {
                0..SINK => pos[i],
                SINK..USED => pos[i] + source[OFFSET + i - SINK],
                _ => 0.,
            };
            assert_eq!(value, expected, "wide entry element {i}");
        }
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn shared_memory_warps_legacy_barriers_and_staging() -> Result<()> {
    for mode in [false, true] {
        let cfg = RuntimeConfig {
            force_virtual_subgroup16: mode,
            ..Default::default()
        };
        let mut gpu = Device::create(&cfg)?;
        // Deliberately disable optional paths on this test device. Each
        // shader still executes on the live queue under validation.
        let g = Arc::get_mut(&mut gpu).unwrap();
        g.full = false;
        g.shuffle = false;
        g.sync2 = false;
        g.caps.has_rounding_rte = false;
        g.local_size = 64;
        let mut ctx = VkContext::with_device(gpu, &cfg, "probe")?;
        assert!(ctx.software_half);
        let src = ctx.gpu.floats(32u32)?;
        let dst = ctx.gpu.host(32u32 * 9)?;
        let values = (0..32).map(|i| i as f32).collect::<Vec<_>>();
        ctx.fill(&src, 0, buffer::bytes(&values))?;
        let staging = ctx.staging.as_ref().unwrap().0.serial;
        let mut b = ctx.record()?;
        b.dispatch(k("warp_test", 0), bind![&src, &dst], &[], [1; 3])?;
        b.submit()?;
        for (lane, row) in dst.read::<f32>(32 * 9, 0)?.chunks(9).enumerate() {
            assert_eq!(
                row,
                [
                    496.,
                    0.,
                    31.,
                    (lane ^ 16) as f32,
                    19.,
                    17.,
                    1.,
                    f32::from(ctx.gpu.force16),
                    -1.
                ]
            );
        }
        let n = (8 << 20) + 12;
        let data = (0..n).map(|i| (i * 19 + 43) as u8).collect::<Vec<_>>();
        let dest = ctx.gpu.allocate(n as u64 + 4, Memory::Device)?;
        ctx.fill(&dest, 4, &data)?;
        assert_eq!(ctx.staging.as_ref().unwrap().0.serial, staging);
        let readback = ctx.gpu.host((n / 4) as u64)?;
        let mut b = ctx.record()?;
        b.copy(&dest, &readback, n as u64, 4, 0)?;
        b.submit()?;
        assert_eq!(readback.read::<u8>(n, 0)?, data);
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn optional_cooperative_matrix_requires_probe_and_native_lanes() -> Result<()> {
    for mut cfg in crate::test_modes() {
        cfg.enable_coopmat = true;
        let ctx = VkContext::new(&cfg, "probe")?;
        if !ctx.gpu.coop_probe
            || ctx.software_half
            || cfg.force_virtual_subgroup16
            || cfg.force_split_lane
        {
            assert!(!ctx.caps().has_coopmat);
        }
        if ctx.caps().has_coopmat {
            for bits in [4, 8, 16] {
                assert!(ctx
                    .pipelines
                    .keys()
                    .any(|key| key.kernel == k("coopmat", 0).bits(bits)));
            }
        }
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn embedded_shader_variants_and_fixed_workgroup_sizes_match_the_abi() -> Result<()> {
    let coop = usize::from(SHADERS.iter().any(|s| s.0 == "coopmat"));
    assert_eq!(SHADERS.len(), 11 + coop);
    for (name, variants) in SHADERS {
        for (index, bytes) in variants.iter().enumerate() {
            let words = ash::util::read_spv(&mut Cursor::new(bytes))?;
            assert_eq!(words[1], 0x0001_0500); // SPIR-V 1.5
            let mut ids = 0;
            let mut rte = false;
            let mut ops = &words[5..];
            while !ops.is_empty() {
                let count = (ops[0] >> 16) as usize;
                assert!(count > 0 && count <= ops.len());
                match (ops[0] & 0xffff, &ops[1..count]) {
                    // OpExecutionMode %main RoundingModeRTE 16
                    (16, [_, 4462, 16]) => rte = true,
                    // OpDecorate %constant SpecId id
                    (71, [_, 1, id]) => ids |= 1 << id,
                    _ => {}
                }
                ops = &ops[count..];
            }
            assert_eq!(rte, index >= 4, "{name} variant {index}");
            assert_eq!(
                ids,
                if *name == "warp_test" { 15 } else { 31 },
                "{name} variant {index}"
            );
        }
    }
    for warp in [32, 64] {
        for kernel in [
            k("gemv_gemm", 1).fusion(2),
            k("gemv_gemm", 4).fusion(3),
            k("sirloin_revision", 5),
            k("sirloin_attention", 3),
            k("fettuccine_unet", 4),
            k("qwen35_attention", 6),
        ] {
            assert_eq!(kernel.local_size(warp), 128);
        }
        for op in 1..=3 {
            assert_eq!(k("qwen35_projection", op).local_size(warp), 128);
            assert_eq!(k("qwen35_projection", op).fusion(1).local_size(warp), warp);
        }
        for kernel in [
            k("gemv_gemm", 0),
            k("sirloin_revision", 6),
            k("sirloin_attention", 4),
            k("qwen35_attention", 5),
            k("qwen35_projection", 6),
        ] {
            assert_eq!(kernel.local_size(warp), warp);
        }
    }
    Ok(())
}
