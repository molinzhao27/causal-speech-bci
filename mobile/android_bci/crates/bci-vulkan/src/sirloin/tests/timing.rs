//! Paired, alternating A/B replays. Assert results and submission counts,
//! never a timing threshold on a shared machine. Run with --nocapture and
//! --test-threads=1 for device measurements.
use super::*;

fn observe(a: &[f32], b: &[f32], label: &str) {
    assert_eq!(a.len(), b.len());
    let mut max = 0f64;
    let mut sq = 0.;
    let mut dot = 0.;
    let mut aa = 0.;
    let mut bb = 0.;
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (f64::from(x), f64::from(y));
        assert!(x.is_finite() && y.is_finite());
        max = max.max((x - y).abs());
        sq += (x - y).powi(2);
        dot += x * y;
        aa += x * x;
        bb += y * y;
    }
    let rmse = (sq / a.len() as f64).sqrt();
    let cosine = if max == 0. {
        1.
    } else {
        dot / (aa * bb).sqrt()
    };
    eprintln!("{label} max={max:.8} rmse={rmse:.8} cosine={cosine:.9}");
    assert!(max <= 0.05 && rmse <= 0.005 && cosine >= 0.99999);
}

#[derive(Default)]
struct Timing {
    ms: Vec<f64>,
    gpu: Vec<f64>,
}
fn median(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}
fn pair<T>(
    label: &str,
    samples: usize,
    mut run: impl FnMut(bool) -> Result<(T, f64, f64)>,
    check: impl Fn(&T, &T),
) -> Result<()> {
    let mut timing = [Timing::default(), Timing::default()];
    let mut diffs = Vec::with_capacity(samples);
    for i in 0..samples + 2 {
        let swap = i % 2 == 1;
        let a = run(swap)?;
        let b = run(!swap)?;
        let (before, after) = if swap { (b, a) } else { (a, b) };
        check(&before.0, &after.0);
        if i >= 2 {
            diffs.push(before.1 - after.1);
            for (t, (_, wall, gpu)) in timing.iter_mut().zip([before, after]) {
                t.ms.push(wall);
                t.gpu.push(gpu);
            }
        }
    }
    let [mut a, mut b] = timing;
    let (old, new) = (median(&mut a.ms), median(&mut b.ms));
    eprintln!("{label} n={samples} wall p50 {old:.3} -> {new:.3} ms ({:.3}x), median paired saving {:.3} ms, GPU p50 {:.3} -> {:.3} ms",
        old / new, median(&mut diffs), median(&mut a.gpu), median(&mut b.gpu));
    Ok(())
}

type Arrival = (EncoderChunkResult, DecodeOutput, Vec<u8>);
fn arrival(
    e: &mut VulkanSirloinBackend,
    x: &[f32],
    prefix: &[i32],
    draft: &[i32],
    chained: bool,
) -> Result<(Arrival, f64, f64)> {
    e.reset(8)?;
    let (first, second) = x.split_at(x.len() / 2);
    e.encode_chunk(first, 16, false)?;
    let prior = e.ctx.submissions;
    let start = Instant::now();
    let (enc, dec) = if chained {
        e.encode_and_decode_live(second, 16, false, prefix, 1, BUDGET, true, draft)?
    } else {
        let enc = e.encode_chunk(second, 16, false)?;
        let dec = e.decode_live_with_draft(prefix, 1, BUDGET, true, draft)?;
        (enc, dec)
    };
    let wall = start.elapsed().as_secs_f64() * 1000.;
    let gpu = enc.gpu_ms + dec.gpu_ms;
    assert_eq!(e.ctx.submissions - prior, if chained { 1 } else { 2 });
    Ok(((enc, dec, e.ctc_blank_winners().to_vec()), wall, gpu))
}
fn exact(a: &Arrival, b: &Arrival) {
    same_floats(&a.0.ctc_nonblank_prob_fp32, &b.0.ctc_nonblank_prob_fp32);
    same_floats(&a.0.ctc_blank_prob_fp16, &b.0.ctc_blank_prob_fp16);
    same_decode(&a.1, &b.1);
    assert_eq!(a.2, b.2);
}

const BUDGET: u32 = 12;

/// Optional colon-separated validation fixture directories, each containing
/// pack/ and fp16/trial_0.f32. Time idle packets separately from wake-up.
#[test]
fn paired_gate_idle_and_batched_wake() -> Result<()> {
    type GateSnapshot = (Vec<f32>, ForcedLogitsResult, DecodeOutput, [Vec<u32>; 2]);
    let paths = std::env::var_os("BCI_VULKAN_GATE_BENCH_PACKS");
    let local = paths.is_none().then(|| support::speech(2));
    let cases = match paths {
        Some(paths) => std::env::split_paths(&paths)
            .map(|p| (PackSource::from_dir(p.join("pack")), Some(p)))
            .collect::<Vec<_>>(),
        None => vec![(local.as_ref().unwrap().source(), None)],
    };
    for (source, dir) in cases {
        let mut e = VulkanSirloinBackend::open(&source, &RuntimeConfig::default())?;
        let m = e.manifest();
        assert!(m.is_architecture_stub && m.split == "val");
        let (d, tap, c) = (m.d_model, m.ctc_tap, m.in_channels as usize);
        let samples = if let Some(p) = &dir {
            assert_eq!((d, m.n_enc_layers, m.n_dec_layers), (768, 12, 12));
            std::fs::read(p.join("fp16/trial_0.f32"))?
                .as_chunks::<4>()
                .0
                .iter()
                .take(PREROLL as usize * c)
                .map(|x| f32::from_le_bytes(*x))
                .collect::<Vec<_>>()
        } else {
            support::spikes(PREROLL as usize)
        };
        assert_eq!(samples.len(), PREROLL as usize * c);
        let prefix = e.whisper.prefix().to_vec();
        let mut full = vec![];
        let mut idle = vec![];
        let mut preroll = vec![];
        let mut wake = vec![];
        let rounds = if dir.is_some() { 13 } else { 3 };
        for i in 0..rounds {
            let mut reference: Option<GateSnapshot> = None;
            for (gate, batch) in [(i % 2 != 0, false), (i % 2 == 0, false), (true, true)] {
                e.reset(8)?;
                let mut ctc = Vec::new();
                let step = if batch { PREROLL } else { QUANTUM };
                let start = e.ctx.submissions;
                for x in samples.chunks_exact(step as usize * c) {
                    let result = if gate {
                        e.encode_chunk_gate_only(x, step, false)?
                    } else {
                        e.encode_chunk(x, step, false)?
                    };
                    if i > 1 {
                        if batch {
                            &mut preroll
                        } else if gate {
                            &mut idle
                        } else {
                            &mut full
                        }
                        .push(result.gpu_ms);
                    }
                    for (blank, nonblank) in result
                        .ctc_blank_prob_fp16
                        .into_iter()
                        .zip(result.ctc_nonblank_prob_fp32)
                    {
                        ctc.extend([blank, nonblank]);
                    }
                }
                let before = e.ctx.submissions;
                assert_eq!(before - start, u64::from(PREROLL / step));
                let gpu = e.finish_gate_encode()?;
                assert_eq!(e.ctx.submissions - before, u64::from(gate));
                if gate && !batch && i > 1 {
                    wake.push(gpu);
                }
                let probe = e.probe_forced(&prefix, false)?;
                let out = e.decode_live(&prefix, 3, 4, false)?;
                let kv = packed(&mut e)?;
                if let Some((prob, prior, dec, rings)) = &reference {
                    same_floats(&ctc, prob);
                    same_floats(&probe.encoder_hidden, &prior.encoder_hidden);
                    same_floats(&probe.logits, &prior.logits);
                    same_decode(&out, dec);
                    assert!(kv == *rings, "deferred KV mismatch, D={d}, {tap:?}");
                }
                reference = Some((ctc, probe, out, kv));
            }
        }
        let mut paired = full
            .iter()
            .zip(&idle)
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>();
        let mut nine = idle
            .as_chunks::<9>()
            .0
            .iter()
            .map(|x| x.iter().sum())
            .collect::<Vec<_>>();
        let (normal, gate) = (median(&mut full), median(&mut idle));
        eprintln!(
            "Gate D={d} {tap:?} n={} GPU p50 {normal:.4} -> {gate:.4} ms per 16 bins, saving {:.4} ms ({:.3}x), paired median {:.4} ms, 144-bin wake p50 {:.4} ms, 144-bin preroll (9 calls vs 1) {:.4} -> {:.4} ms",
            full.len(), normal - gate, normal / gate, median(&mut paired), median(&mut wake), median(&mut nine), median(&mut preroll)
        );
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn paired_live_replay_and_compact_activation_parity() -> Result<()> {
    let path = std::env::var_os("BCI_VULKAN_BENCH_PACK").map(std::path::PathBuf::from);
    let local = path.is_none().then(|| support::speech(2));
    let source = match &path {
        Some(p) => PackSource::from_dir(p.join("pack")),
        None => local.as_ref().unwrap().source(),
    };
    let mut e = VulkanSirloinBackend::open(&source, &RuntimeConfig::default())?;
    assert!(e.manifest.is_architecture_stub && e.manifest.split == "val");
    e.whisper.force_fp32_scratch();
    let x = match &path {
        Some(p) => {
            let bytes = std::fs::read(p.join("trial_0.f32"))?;
            bytes[..32 * 4 * e.manifest.in_channels as usize]
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect()
        }
        None => support::spikes(32),
    };
    let benchmark = path.is_some() || std::env::var_os("BCI_VULKAN_BENCH").is_some();
    let n = if benchmark { 51 } else { 3 };
    let prefix = e.whisper.prefix().to_vec();
    e.reset(8)?;
    for chunk in x.chunks_exact(x.len() / 2) {
        e.encode_chunk(chunk, 16, false)?;
    }
    let greedy = e.decode_live(&prefix, 1, BUDGET, true)?;
    eprintln!(
        "D={} FF={} enc={} dec={} prefill={} emitted={} stop={:?}",
        e.manifest.d_model,
        e.manifest.enc_ffn_dim,
        e.manifest.n_enc_layers,
        e.manifest.n_dec_layers,
        prefix.len(),
        greedy.token_ids.len(),
        greedy.stop
    );
    assert!(greedy.token_ids.len() >= 2);
    let draft = &greedy.token_ids[..greedy.token_ids.len().min(BUDGET as usize - 1)];
    let slices = (draft.len() as u64 + 1).div_ceil(4);
    let reference = e.probe_forced(&prefix, false)?;
    pair(
        "greedy vs verified draft",
        n,
        |drafted| {
            let before = e.ctx.submissions;
            let start = Instant::now();
            let dec = e.decode_live_with_draft(
                &prefix,
                1,
                BUDGET,
                true,
                if drafted { draft } else { &[] },
            )?;
            let ms = start.elapsed().as_secs_f64() * 1000.;
            assert_eq!(e.ctx.submissions - before, if drafted { 1 } else { slices });
            let gpu = dec.gpu_ms;
            Ok((dec, ms, gpu))
        },
        same_decode,
    )?;
    pair(
        "separate vs chained",
        n,
        |on| arrival(&mut e, &x, &prefix, draft, on),
        exact,
    )?;
    pair(
        "unfused vs fused including final row compaction",
        n,
        |on| {
            e.whisper.set_fused_norm(on);
            arrival(&mut e, &x, &prefix, draft, true)
        },
        exact,
    )?;
    // Isolate residual normalization from decoder row compaction.
    if benchmark {
        pair(
            "unfused vs fused encoder",
            n,
            |on| {
                e.reset(8)?;
                e.whisper.set_fused_norm(on);
                let (first, second) = x.split_at(x.len() / 2);
                e.encode_chunk(first, 16, false)?;
                let start = Instant::now();
                let enc = e.encode_chunk(second, 16, false)?;
                let wall = start.elapsed().as_secs_f64() * 1000.;
                let gpu = enc.gpu_ms;
                Ok((enc, wall, gpu))
            },
            |a, b| {
                same_floats(&a.ctc_nonblank_prob_fp32, &b.ctc_nonblank_prob_fp32);
                same_floats(&a.ctc_blank_prob_fp16, &b.ctc_blank_prob_fp16);
            },
        )?;
    }
    e.whisper.set_fused_norm(false);
    arrival(&mut e, &x, &prefix, draft, true)?;
    let original = e.probe_forced(&prefix, false)?;
    same_floats(&reference.encoder_hidden, &original.encoder_hidden);
    same_floats(&reference.logits, &original.logits);
    e.whisper.set_fused_norm(true);
    let cfg = RuntimeConfig {
        enable_fp16_activations: true,
        ..Default::default()
    };
    let mut half = VulkanSirloinBackend::open(&source, &cfg)?;
    let enabled = half.ctx.features().fp16_activations;
    eprintln!("compact FFN enabled={enabled}");
    pair(
        "FP32 vs requested FP16",
        n,
        |on| {
            arrival(
                if on { &mut half } else { &mut e },
                &x,
                &prefix,
                draft,
                true,
            )
        },
        |a, b| {
            if enabled {
                assert_eq!(a.1.token_ids, b.1.token_ids);
                assert_eq!(a.1.stop, b.1.stop);
            } else {
                exact(a, b);
            }
        },
    )?;
    assert_eq!(
        e.whisper.ffn_bytes(),
        half.whisper.ffn_bytes() * if enabled { 2 } else { 1 }
    );
    let compact = half.probe_forced(&prefix, false)?;
    observe(
        &reference.encoder_hidden,
        &compact.encoder_hidden,
        "compact encoder",
    );
    observe(&reference.logits, &compact.logits, "compact decoder");
    assert_eq!(validation_counts().0, 0);
    Ok(())
}
