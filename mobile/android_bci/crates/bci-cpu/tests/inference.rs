mod support;

use bci_cpu::*;
use half::f16;
use std::fs::File;
use std::io::{Seek, SeekFrom};
use std::os::fd::{AsRawFd, IntoRawFd};
use support::*;

fn live_config(mode: KvCacheMode) -> RuntimeConfig {
    RuntimeConfig {
        kv_cache_override: Some(mode),
        reuse_frontend: true,
        revision_draft: true,
        ..Default::default()
    }
}

fn live_probe(b: &mut dyn SirloinBackend) -> ForcedLogitsResult {
    b.probe_forced(&[PREFIX, &[4, 5]].concat(), false).unwrap()
}

#[test]
fn live_beam_capture_retains_only_terminals_and_exact_uncommitted_sums() {
    let dir = speech_pack(true, true);
    let mut b = open_sirloin(&dir.source(), &live_config(KvCacheMode::Q8CrossBlocks)).unwrap();
    b.reset(8).unwrap();
    replay(&mut *b, &signal(32 * C), false);
    let prompt = [PREFIX, &[4, 5]].concat();
    let baseline = b.decode_live(&prompt, 3, 6, false).unwrap();
    assert!(b.last_live_candidates().is_empty());
    b.set_capture_live_nbest(true);
    for final_arrival in [false, true] {
        let best = b.decode_live(&prompt, 3, 6, final_arrival).unwrap();
        if !final_arrival {
            assert_eq!(best.token_ids, baseline.token_ids);
            assert_eq!(best.token_logprobs, baseline.token_logprobs);
            assert_eq!(best.stop, baseline.stop);
        }
        let candidates = b.last_live_candidates();
        assert_eq!(candidates.len(), 3);
        let mut previous = f64::INFINITY;
        for candidate in &candidates {
            let hyp = &candidate.hypothesis;
            assert!(hyp.token_ids.starts_with(&[4, 5]));
            assert_eq!(&hyp.token_logprobs[..2], &[0., 0.]);
            let stop = match hyp.stop {
                Some(StopReason::Wait) if !final_arrival => WAIT,
                Some(StopReason::Eos) => EOS,
                other => panic!("unexpected live terminal {other:?}"),
            };
            let ids = [PREFIX, hyp.token_ids.as_slice()].concat();
            let forced = b.probe_forced(&ids, false).unwrap();
            let row = forced.logits.as_chunks::<32>().0.last().unwrap();
            let peak = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut mass = row.iter().map(|&x| (x - peak).exp()).collect::<Vec<_>>();
            for stride in [16, 8, 4, 2, 1] {
                for i in 0..stride {
                    mass[i] += mass[i + stride];
                }
            }
            let tail = &hyp.token_logprobs[2..];
            let expected = tail.iter().map(|&v| f64::from(v)).sum::<f64>()
                + f64::from((row[stop as usize] - peak) - mass[0].ln());
            assert_eq!(candidate.acoustic_tail_sum, expected);
            let rank = expected / ((tail.len() + 1) as f64).powf(0.2);
            assert!(rank <= previous + 1e-6);
            previous = rank;
        }
    }
    b.decode_live(PREFIX, 3, 1, false).unwrap();
    assert_eq!(b.last_live_candidates().len(), 1);
    b.decode_live(PREFIX, 1, 4, false).unwrap();
    assert!(b.last_live_candidates().is_empty());
    b.decode_live(PREFIX, 3, 3, false).unwrap();
    b.set_capture_live_nbest(false);
    assert!(b.last_live_candidates().is_empty());
    b.set_capture_live_nbest(true);
    b.decode_live(PREFIX, 3, 3, false).unwrap();
    b.reset(3).unwrap();
    assert!(b.last_live_candidates().is_empty());
}

fn assert_same(a: &ForcedLogitsResult, b: &ForcedLogitsResult) {
    assert_eq!(a.encoder_hidden, b.encoder_hidden);
    assert_eq!(a.logits, b.logits);
}

fn same_prediction(a: &DecodeOutput, b: &DecodeOutput) {
    assert_eq!(a.token_ids, b.token_ids);
    assert_eq!(
        a.token_logprobs
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        b.token_logprobs
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    assert_eq!(a.mean_logprob.to_bits(), b.mean_logprob.to_bits());
    assert_eq!(a.text, b.text);
    assert_eq!(a.stop, b.stop);
    assert_eq!(a.gate_open, b.gate_open);
}

#[test]
fn live_greedy_draft_verification_is_bit_exact_across_reduction_boundaries() {
    use KvCacheMode::*;
    let dir = speech_pack(true, true);
    // Suppress the two stops in this deterministic fixture to exercise
    // all 15 speculative rows and ordinary decoding beyond the last row.
    let mut m = dir.json("bundle_manifest.json");
    let mut w = dir.read("metal_weights.bin");
    let v = &m["metal"]["tensors"]["vocab"];
    let bias = (v["offset"].as_u64().unwrap() + v["bytes"].as_u64().unwrap()) as usize - 64;
    for id in [EOS, WAIT] {
        let offset = bias + 2 * id as usize;
        w[offset..offset + 2].copy_from_slice(&f16::from_f32(-20.).to_le_bytes());
    }
    m["metal"]["weight_sha256"] = dir.put("metal_weights.bin", &w).into();
    dir.put_json("bundle_manifest.json", &m);

    for mode in [
        Fp16,
        Q8_0,
        Q8Decoder,
        Q8Source,
        Q8Cross,
        Q8CrossBlocks,
        Q11_0,
    ] {
        for fast in [false, true] {
            let mut config = live_config(mode);
            config.fast_int8 = fast;
            let mut model = open_sirloin(&dir.source(), &config).unwrap();
            model.reset(8).unwrap();
            replay(&mut *model, &signal(80 * C), false);
            let probe = live_probe(&mut *model);
            for committed in [0, 5, 6, 18] {
                let prompt = [PREFIX, &vec![4; committed]].concat();
                let baseline = model.decode_live(&prompt, 1, 19, false).unwrap();
                let tail = &baseline.token_ids[committed..];
                assert_eq!(tail.len(), 19);
                for pos in [None, Some(0), Some(7), Some(14), Some(15)] {
                    let mut draft = tail.to_vec();
                    if let Some(i) = pos {
                        draft[i] = if draft[i] == 4 { 5 } else { 4 };
                    }
                    let verified = model
                        .decode_live_with_draft(&prompt, 1, 19, false, &draft)
                        .unwrap();
                    same_prediction(&baseline, &verified);
                }
                for budget in [0, 1, 2, 12] {
                    let expected = model.decode_live(&prompt, 1, budget, true).unwrap();
                    let verified = model
                        .decode_live_with_draft(&prompt, 1, budget, true, tail)
                        .unwrap();
                    same_prediction(&expected, &verified);
                }
                let invalid = [tail[0], -1, 900, WAIT, EOS];
                same_prediction(
                    &baseline,
                    &model
                        .decode_live_with_draft(&prompt, 1, 19, false, &invalid)
                        .unwrap(),
                );
            }
            assert_same(&probe, &live_probe(&mut *model));
        }
    }
}

#[test]
fn chained_live_arrivals_match_separate_ctc_probes_and_search_through_fifo_wrap() {
    let dir = speech_pack(true, true);
    let mut config = live_config(KvCacheMode::Q8CrossBlocks);
    let mut chained = open_sirloin(&dir.source(), &config).unwrap();
    config.beam_draft = false;
    let mut separate = open_sirloin(&dir.source(), &config).unwrap();
    for beam in [1, 3] {
        separate.reset(3).unwrap();
        chained.reset(3).unwrap();
        let mut tail = vec![5; 15];
        for x in signal(159 * C).chunks(16 * C) {
            let n = (x.len() / C) as u32;
            let last = n != 16;
            let expected = separate.encode_chunk(x, n, last).unwrap();
            let hyp = separate.decode_live(PREFIX, beam, 16, last).unwrap();
            let (chunk, decoded) = chained
                .encode_and_decode_live(x, n, last, PREFIX, beam, 16, last, &tail)
                .unwrap();
            same_prediction(&hyp, &decoded);
            same_prediction(
                &hyp,
                &separate
                    .decode_live_with_draft(PREFIX, beam, 16, last, &tail)
                    .unwrap(),
            );
            assert_eq!(
                chunk.ctc_nonblank_prob_fp32,
                expected.ctc_nonblank_prob_fp32
            );
            assert_eq!(chunk.ctc_blank_prob_fp16, expected.ctc_blank_prob_fp16);
            assert_same(&live_probe(&mut *separate), &live_probe(&mut *chained));
            tail = decoded.token_ids;
        }
    }
}

fn replay(b: &mut dyn SirloinBackend, spikes: &[f32], gate: bool) -> EncoderChunkResult {
    let mut out = EncoderChunkResult::default();
    for chunk in spikes.chunks(if gate { 144 * C } else { 16 * C }) {
        let n = (chunk.len() / C) as u32;
        let v = if gate {
            b.encode_chunk_gate_only(chunk, n, false)
        } else {
            b.encode_chunk(chunk, n, false)
        }
        .unwrap();
        out.ctc_blank_prob_fp16.extend(v.ctc_blank_prob_fp16);
        out.ctc_nonblank_prob_fp32.extend(v.ctc_nonblank_prob_fp32);
    }
    out
}

#[test]
fn gate_only_preserves_ctc_and_wake_after_partial_and_fifo_wrap() {
    use KvCacheMode::*;
    let mut s = signal(159 * C);
    s[13 * C..21 * C].fill(-100.0);
    for stationary in [true, false] {
        let dir = speech_pack(true, stationary);
        for mode in [
            Fp16,
            Q8_0,
            Q8Decoder,
            Q8Source,
            Q8Cross,
            Q8CrossBlocks,
            Q11_0,
        ] {
            let mut m = open_sirloin(&dir.source(), &live_config(mode)).unwrap();
            assert_eq!(m.manifest().fp32_preprocess, stationary);
            assert_eq!(m.capabilities().kind, Some(BackendKind::Cpu));
            m.reset(8).unwrap();
            let normal = replay(&mut *m, &s, false);
            let probe = live_probe(&mut *m);
            assert_eq!(probe.encoder_hidden.len(), 15 * D);
            assert!(probe
                .logits
                .iter()
                .all(|&v| f16::from_f32(v).to_f32() == v && v.is_finite()));
            assert_eq!(normal.ctc_blank_prob_fp16.len(), 159);
            let paired = normal
                .ctc_blank_prob_fp16
                .iter()
                .zip(&normal.ctc_nonblank_prob_fp32);
            assert!(paired.clone().any(|(&p, &q)| p != 1.0 - q));
            for (&p, &q) in paired {
                assert_eq!(p, f16::from_f32(1.0 - q).to_f32());
                assert!((0.0..=1.0).contains(&q));
            }
            let before = m.score_forced_tail(PREFIX, &[5, 4, 3]).unwrap();
            let decoded = m.decode_live(PREFIX, 3, 6, true).unwrap();
            assert_eq!(before, m.score_forced_tail(PREFIX, &[5, 4, 3]).unwrap());
            assert!(m.encode_chunk(&s[..C], 1, false).is_err());
            m.reset(8).unwrap();
            let gated = replay(&mut *m, &s, true);
            assert_eq!(normal.ctc_blank_prob_fp16, gated.ctc_blank_prob_fp16);
            assert_eq!(normal.ctc_nonblank_prob_fp32, gated.ctc_nonblank_prob_fp32);
            assert_same(&probe, &live_probe(&mut *m));
            assert_eq!(before, m.score_forced_tail(PREFIX, &[5, 4, 3]).unwrap());
            assert_eq!(
                decoded.token_ids,
                m.decode_live(PREFIX, 3, 6, true).unwrap().token_ids
            );
            m.reset(8).unwrap();
            replay(&mut *m, &s[..80 * C], true);
            replay(&mut *m, &s[80 * C..], false);
            assert_same(&probe, &live_probe(&mut *m));
        }
    }
}

#[test]
fn mid_quantum_future_perturbation_is_exactly_zero() {
    for stationary in [false, true] {
        let dir = speech_pack(true, stationary);
        let mut m = open_sirloin(&dir.source(), &live_config(KvCacheMode::Q11_0)).unwrap();
        let spikes = signal(64 * C);
        let run = |m: &mut dyn SirloinBackend, s: &[f32]| {
            m.reset(3).unwrap();
            let mut h = Vec::new();
            let mut probs = Vec::new();
            for x in s.chunks(16 * C) {
                let ctc = m.encode_chunk(x, 16, false).unwrap();
                h.extend(live_probe(m).encoder_hidden);
                probs.extend(ctc.ctc_nonblank_prob_fp32);
            }
            (h, probs)
        };
        let (h, ctc) = run(&mut *m, &spikes);
        for cut in [1, 15, 16, 33, 56, 63] {
            let mut changed = spikes.clone();
            for v in &mut changed[cut * C..] {
                *v = 0.375 - *v;
            }
            let (other, p) = run(&mut *m, &changed);
            assert_eq!(&h[..cut * D], &other[..cut * D]);
            assert_eq!(&ctc[..cut], &p[..cut]);
            assert_ne!(&h[cut * D..], &other[cut * D..]);
        }
    }
}

#[test]
fn reset_drops_override_and_invalid_packets_leave_the_stream_intact() {
    let dir = speech_pack(true, false);
    let mut b = open_sirloin(&dir.source(), &Default::default()).unwrap();
    let spikes = signal(16 * C);
    assert!(b.encode_chunk(&spikes, 16, false).is_err());
    assert!(b.reset(-2).is_err());
    b.reset(8).unwrap();
    assert!(b.decode_live(PREFIX, 1, 5, false).is_err());
    assert!(b.encode_chunk(&spikes, 17, false).is_err());
    assert!(b.encode_chunk(&vec![f32::NAN; C], 1, false).is_err());
    assert!(b.encode_chunk(&vec![1e9; C], 1, false).is_err());
    b.encode_chunk(&spikes, 16, false).unwrap();
    let reference = live_probe(&mut *b);
    b.reset(8).unwrap();
    b.set_day_affine_override(&vec![0.0; C * 128], &vec![0.5; C])
        .unwrap();
    assert!(b
        .set_day_affine_override(&vec![1.0; C * 128], &vec![f32::NAN; C])
        .is_err());
    b.encode_chunk(&spikes, 16, false).unwrap();
    assert_ne!(reference.encoder_hidden, live_probe(&mut *b).encoder_hidden);
    b.reset(8).unwrap();
    b.encode_chunk(&spikes, 16, false).unwrap();
    assert_same(&reference, &live_probe(&mut *b));
    b.reset(-1).unwrap();
    b.encode_chunk(&spikes, 16, false).unwrap();
    let unseen = live_probe(&mut *b);
    assert_ne!(unseen.encoder_hidden, reference.encoder_hidden);
    b.reset(99).unwrap();
    b.encode_chunk(&spikes, 16, false).unwrap();
    assert_same(&unseen, &live_probe(&mut *b));
    b.discard_turn().unwrap();
    assert!(b.probe_forced(PREFIX, false).is_err());
    assert!(b.encode_chunk_gate_only(&spikes, 16, false).is_err());
}

#[test]
fn masked_bins_decay_the_center_across_arrivals() {
    // Isolate centering with a unit impulse smoother and a half-life of one
    // bin. Check the stream against explicitly centered binary16 inputs.
    let mut input = vec![0.0f32; 22 * C];
    for j in 0..C {
        input[14 * C + j] = [4.0, -2.0, 1.0, 0.0][j % 4];
    }
    input[15 * C..17 * C].fill(-100.0);
    let mut centered = input.clone();
    for t in 17..22 {
        for j in 0..C {
            centered[t * C + j] = -input[14 * C + j] / (1 << (t - 14)) as f32;
        }
    }
    for stationary in [false, true] {
        let dir = speech_pack(true, stationary);
        let mut manifest = dir.json("bundle_manifest.json");
        let mut weights = dir.read("metal_weights.bin");
        let smooth = &manifest["metal"]["tensors"]["smooth"];
        let start = smooth["offset"].as_u64().unwrap() as usize;
        let end = start + smooth["bytes"].as_u64().unwrap() as usize;
        weights[start..end].fill(0);
        if stationary {
            weights[end - 4..end].copy_from_slice(&1f32.to_le_bytes());
        } else {
            weights[end - 2..end].copy_from_slice(&f16::ONE.to_le_bytes());
        }
        manifest["metal"]["weight_sha256"] = dir.put("metal_weights.bin", &weights).into();
        let mut run = |tau: f32, spikes: &[f32]| {
            manifest["metal"]["center_tau"] = tau.into();
            dir.put_json("bundle_manifest.json", &manifest);
            let mut b = open_sirloin(&dir.source(), &RuntimeConfig::default()).unwrap();
            b.reset(8).unwrap();
            let ctc = replay(&mut *b, spikes, false);
            let live = live_probe(&mut *b);
            b.revise_turn(spikes, 22, 8, 1, 4, &[]).unwrap();
            (
                ctc.ctc_nonblank_prob_fp32,
                live,
                b.probe_forced(PREFIX, true).unwrap(),
            )
        };
        let (actual, live, pass) = run(std::f32::consts::LOG2_E, &input);
        let (expected, live_ref, pass_ref) = run(0.0, &centered);
        assert_eq!(actual, expected);
        assert_same(&live, &live_ref);
        assert_same(&pass, &pass_ref);
        let (_, uncentered, _) = run(0.0, &input);
        assert_ne!(live.encoder_hidden, uncentered.encoder_hidden);
    }
}

#[test]
fn revision_replays_ema_or_reuses_entries_and_checks_draft() {
    for stationary in [true, false] {
        let dir = speech_pack(true, stationary);
        let mut b = open_sirloin(&dir.source(), &live_config(KvCacheMode::Q8Source)).unwrap();
        let mut spikes = signal(79 * C);
        spikes[14 * C..32 * C].fill(-100.0);
        b.reset(8).unwrap();
        replay(&mut *b, &spikes, true);
        assert!(b.probe_forced(PREFIX, true).is_err());
        assert!(b.revise_turn(&[], 80, 8, 1, 12, &[]).is_err());
        let text = b.revise_turn(&[], 79, 8, 1, 12, &[]).unwrap();
        let saved = b.probe_forced(PREFIX, true).unwrap();
        assert_eq!(saved.encoder_hidden.len(), (79 + 4) * D);
        let replayed = b
            .revise_turn(&spikes, 79, 8, 1, 12, &[7, 8, 4, 4, 4, 4, 4, 4])
            .unwrap();
        assert_eq!(text.token_ids, replayed.token_ids);
        assert_eq!(text.token_logprobs, replayed.token_logprobs);
        assert_same(&saved, &b.probe_forced(PREFIX, true).unwrap());
        spikes[70 * C..].fill(-100.0);
        b.revise_turn(&spikes, 79, 8, 1, 12, &[]).unwrap();
        let changed = b.probe_forced(PREFIX, true).unwrap();
        // Pass 2 is intentionally bidirectional, including the sink frames.
        assert_ne!(&saved.encoder_hidden[..D], &changed.encoder_hidden[..D]);
        b.reset(3).unwrap();
        assert!(b.probe_forced(PREFIX, true).is_err());
    }
}

#[test]
fn ilme_matches_min_day_64_bin_stream_and_preserves_active_turn() {
    let dir = speech_pack(true, true);
    let mut b = open_sirloin(&dir.source(), &live_config(KvCacheMode::Fp16)).unwrap();
    let mut silent = open_sirloin(&dir.source(), &live_config(KvCacheMode::Fp16)).unwrap();
    silent.reset(3).unwrap();
    replay(&mut *silent, &vec![0.0; 64 * C], false);
    b.reset(8).unwrap();
    b.set_day_affine_override(&vec![0.0; 128 * C], &vec![1.25; C])
        .unwrap();
    replay(&mut *b, &signal(48 * C), false);
    let before = live_probe(&mut *b);
    b.prepare_ilme_background().unwrap();
    b.prepare_ilme_background().unwrap();
    for beam in [8, 16] {
        let trials = silent.turn_nbest(beam, 8).unwrap();
        assert_eq!(trials.len(), beam as usize);
        let mut paths: Vec<_> = trials.iter().map(|t| t.tokens.clone()).collect();
        paths.push(paths.last().unwrap().clone());
        let scores = b.ilme_background_logprobs(&paths).unwrap();
        assert_eq!(scores[trials.len() - 1], scores[trials.len()]);
        for (t, lp) in trials.iter().zip(scores) {
            assert!(
                (lp - t.raw_logprob).abs() < 1e-5,
                "{} vs {lp}",
                t.raw_logprob
            );
            assert!(t.tokens.iter().all(|&v| v < EOS && ![1, 2].contains(&v)));
            assert_ne!(t.tokens.first(), Some(&0));
        }
    }
    assert!(b.turn_nbest(3, 8).is_err());
    assert!(b.ilme_background_logprobs(&[vec![WAIT]]).is_err());
    assert!(b.ilme_background_logprobs(&[vec![0]]).is_err());
    assert_same(&before, &live_probe(&mut *b));
}

#[test]
fn offline_handles_padding_pooling_adapters_and_day_binding() {
    let dir = speech_pack(false, true);
    let mut m = open_fettuccine(&dir.source(), &Default::default()).unwrap();
    assert_eq!(m.manifest().adapter_day, Some(8));
    let mut spikes = signal(1723 * C);
    assert!(m.probe_trial(&spikes, 1723, -1, PREFIX).is_err());
    let large = m.probe_trial(&spikes, 1723, 8, PREFIX).unwrap();
    assert_eq!(large.encoder_hidden.len(), 1500 * D);
    assert!(large.logits.iter().any(|&v| f16::from_f32(v).to_f32() != v));
    let short = m.probe_trial(&spikes[..320 * C], 320, 8, PREFIX).unwrap();
    spikes[320 * C..].fill(-100.0);
    let padded = m.probe_trial(&spikes[..1500 * C], 1500, 8, PREFIX).unwrap();
    assert_same(&short, &padded);
    assert_ne!(short.encoder_hidden, large.encoder_hidden);
    let mut dense = vec![0.0; C * C];
    for i in 0..C {
        dense[i * C + i] = 1.0;
    }
    m.set_pre_adapter(FettuccinePreAdapterKind::Dense, &dense, &[], &[])
        .unwrap();
    assert_same(
        &short,
        &m.probe_trial(&spikes[..320 * C], 320, 8, PREFIX).unwrap(),
    );
    let mut blocks = vec![0.0; C * 128];
    for i in 0..C {
        blocks[i * 128 + (i + 1) % 128] = 1.0;
    }
    m.set_pre_adapter(
        FettuccinePreAdapterKind::BlockDiagonal128,
        &blocks,
        &vec![0.5; C],
        &vec![1.2; C],
    )
    .unwrap();
    let changed = m.probe_trial(&spikes[..320 * C], 320, 8, PREFIX).unwrap();
    assert_ne!(short.encoder_hidden, changed.encoder_hidden);
    assert!(m
        .set_pre_adapter(FettuccinePreAdapterKind::Dense, &blocks, &[], &[])
        .is_err());
    assert_same(
        &changed,
        &m.probe_trial(&spikes[..320 * C], 320, 8, PREFIX).unwrap(),
    );
    m.clear_pre_adapter().unwrap();
    assert_same(
        &short,
        &m.probe_trial(&spikes[..320 * C], 320, 8, PREFIX).unwrap(),
    );
    for beam in [1, 3, 8] {
        let y = m.decode_trial(&spikes[..320 * C], 320, 8, 0, beam).unwrap();
        assert!(y.token_ids.len() <= 96 && y.token_ids.iter().all(|&v| v < EOS));
        assert_eq!(y.token_ids.len(), y.token_logprobs.len());
    }
}

#[test]
fn qwen_all_formats_both_layouts_trie_and_flat_are_identical() {
    let candidates: Vec<_> = [
        "",
        "yes",
        "yes please",
        "yes please go",
        "yes",
        "a-a aaa",
        "é नमस्ते",
        "e\u{301} नमस्ते",
        "<|endoftext|>hi<|im_end|>",
        "i'm here",
        "   8 中文!",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let mut expected = Vec::new();
    for schema in [2, 1] {
        let dir = qwen_pack(schema);
        let mut m = open_qwen35(&dir.source(), &Default::default()).unwrap();
        assert_eq!(m.manifest().schema, schema);
        assert_eq!(
            m.weight_bytes(),
            dir.0.join("qwen35_weights.bin").metadata().unwrap().len()
        );
        for (i, format) in [
            Qwen35Format::RawLower,
            Qwen35Format::SentPeriod,
            Qwen35Format::SpokenPrompt,
        ]
        .into_iter()
        .enumerate()
        {
            let scores = m.score_candidates(&candidates, format, false).unwrap();
            assert_eq!(
                scores,
                m.score_candidates(&candidates, format, true).unwrap()
            );
            assert_eq!(scores[1], scores[4]);
            assert_eq!(scores[6], scores[7]);
            assert!(scores.iter().all(|x| x.is_finite() && *x < 0.0));
            assert!(scores[3] < scores[2] && scores[2] < scores[1]);
            assert_eq!(scores[0] == -50.0, i == 0);
            assert_eq!(
                scores[2],
                m.score_candidates(&candidates[2..3], format, false)
                    .unwrap()[0]
            );
            let reversed: Vec<_> = candidates.iter().cloned().rev().collect();
            let mut rev = m.score_candidates(&reversed, format, false).unwrap();
            rev.reverse();
            assert_eq!(scores, rev);
            if schema == 2 {
                expected.push(scores);
            } else {
                assert_eq!(scores, expected[i]);
            }
        }
        let format = Qwen35Format::RawLower;
        assert!(m.score_candidates(&[], format, false).unwrap().is_empty());
        assert_eq!(
            m.score_candidates(&[String::new()], format, false).unwrap(),
            [-50.0]
        );
        assert!(m
            .score_candidates(&vec![String::new(); 65], format, false)
            .is_err());
        assert!(m
            .score_candidates(&["x".repeat(4097)], format, false)
            .is_err());
        assert!(m
            .score_candidates(&["x".repeat(257)], format, false)
            .is_err());
        assert!(m
            .score_candidates(&vec!["x".repeat(256); 17], format, true)
            .is_err());
    }
}

#[test]
fn descriptors_preserve_positions_and_owned_weights_survive_close() {
    let dir = speech_pack(true, false);
    let mut files = Vec::new();
    let mut source = PackSource::default();
    for entry in dir.0.read_dir().unwrap() {
        let entry = entry.unwrap();
        let mut f = File::open(entry.path()).unwrap();
        f.seek(SeekFrom::Start(11)).unwrap();
        source
            .file_fds
            .insert(entry.file_name().into_string().unwrap(), f.as_raw_fd());
        files.push(f);
    }
    let mut borrowed = open_sirloin(&source, &Default::default()).unwrap();
    for mut f in files {
        assert_eq!(f.stream_position().unwrap(), 11);
        let _ = f.into_raw_fd(); // hand detached descriptor ownership to the next open
    }
    source.owns_fds = true;
    let mut owned = open_sirloin(&source, &Default::default()).unwrap();
    let spikes = signal(16 * C);
    for b in [&mut borrowed, &mut owned] {
        b.reset(8).unwrap();
        b.encode_chunk(&spikes, 16, false).unwrap();
    }
    assert_same(&live_probe(&mut *borrowed), &live_probe(&mut *owned));
}

#[test]
fn classic_zip_end_accepts_zip64_members_and_rejects_bad_local_metadata() {
    let dir = speech_pack(true, true);
    let mut spec = dir.json("bundle_manifest.json");
    let mut archive = dir.read("sink_states.npz");
    // NumPy uses ZIP64 local headers even when the directory is small
    // enough for the classic footer. Leave the extended members untouched.
    let at = archive.len() - 98;
    assert_eq!(&archive[at..at + 4], b"PK\x06\x06");
    let read = |i| u64::from_le_bytes(archive[at + i..at + i + 8].try_into().unwrap());
    let count = u16::try_from(read(32)).unwrap();
    let size = u32::try_from(read(40)).unwrap();
    let offset = u32::try_from(read(48)).unwrap();
    archive.truncate(at);
    archive.extend(b"PK\x05\x06\0\0\0\0");
    archive.extend(count.to_le_bytes().repeat(2));
    archive.extend(size.to_le_bytes());
    archive.extend(offset.to_le_bytes());
    archive.extend(b"\x04\x00note");
    let mut load = |bytes: &[u8]| {
        spec["metal"]["sidecar_sha256"]["sink_states.npz"] =
            dir.put("sink_states.npz", bytes).into();
        dir.put_json("bundle_manifest.json", &spec);
        open_sirloin(&dir.source(), &Default::default())
    };
    assert!(load(&archive).is_ok());
    for i in [6, 8, 30, offset as usize + 8, archive.len() - 1] {
        let mut broken = archive.clone();
        if i == archive.len() - 1 {
            broken.truncate(i);
        } else {
            broken[i] ^= 1;
        }
        assert!(load(&broken).is_err(), "accepted damaged ZIP at byte {i}");
    }
}

#[test]
fn loader_rejects_invalid_digests_zip64_and_nonvalidation_packs() {
    let dir = speech_pack(true, true);
    let source = dir.source();
    let root = "bundle_manifest.json";
    let mut spec = dir.json(root);
    spec["split"] = "train".into();
    dir.put_json(root, &spec);
    assert!(open_sirloin(&source, &Default::default()).is_err());
    spec["split"] = "val".into();
    spec["metal"]["lookahead_bins"] = 1.into();
    dir.put_json(root, &spec);
    assert!(open_sirloin(&source, &Default::default()).is_err());
    spec["metal"]["lookahead_bins"] = 0.into();
    dir.put_json(root, &spec);
    let mut archive = dir.read("sink_states.npz");
    let start = archive.windows(4).position(|s| s == b"PK\x01\x02").unwrap();
    archive[start + 16] ^= 1; // corrupt one central-directory CRC
    let new_hash = dir.put("sink_states.npz", &archive);
    assert!(open_sirloin(&source, &Default::default()).is_err());
    spec["metal"]["sidecar_sha256"]["sink_states.npz"] = new_hash.into();
    dir.put_json(root, &spec);
    assert!(open_sirloin(&source, &Default::default()).is_err());
    archive[start + 16] ^= 1;
    let count = archive.len();
    archive[count - 34..count - 26].fill(0xff); // ZIP64 end record offset
    spec["metal"]["sidecar_sha256"]["sink_states.npz"] =
        dir.put("sink_states.npz", &archive).into();
    dir.put_json(root, &spec);
    assert!(open_sirloin(&source, &Default::default()).is_err());
    for schema in [1, 2] {
        let dir = qwen_pack(schema);
        let name = "qwen35_weights.bin";
        let mut weights = dir.read(name);
        *weights.last_mut().unwrap() ^= 1;
        dir.put(name, &weights);
        assert!(open_qwen35(&dir.source(), &Default::default()).is_err());
    }
}

// Values below come from running the generated validation packs through the
// C++20 CPU backend. Sample the same four locations for small and large arrays.
// Allow for the platform's reduction order in unrounded FP32 paths.
fn reference<T: Copy + Into<f64>>(values: &[T], expected: [f64; 4], tol: f64) {
    let n = values.len();
    for (i, want) in [0, n / 3, n / 2, n - 1].into_iter().zip(expected) {
        let got = values[i].into();
        assert!(
            (got - want).abs() <= tol,
            "element {i} of {n}: got {got}, expected {want} within {tol}"
        );
    }
}

#[test]
fn reference_stream_search_ilme_and_revision() {
    let mut spikes = signal(79 * C);
    spikes[13 * C..21 * C].fill(-100.0);
    let dir = speech_pack(true, true);
    let mut model = open_sirloin(&dir.source(), &live_config(KvCacheMode::Fp16)).unwrap();
    model.reset(8).unwrap();
    let ctc = replay(&mut *model, &spikes, false);
    reference(
        &ctc.ctc_nonblank_prob_fp32,
        [0.95650929, 0.9414984, 0.942092, 0.93620247],
        5e-6,
    );
    let live = live_probe(&mut *model);
    reference(
        &live.encoder_hidden,
        [-1.06573379, -0.22605807, 0.25864515, -0.25706965],
        5e-5,
    );
    reference(
        &live.logits,
        [0.3798828125, -0.103515625, 0.235107421875, 3.009765625],
        0.0,
    );
    let tail = model.score_forced_tail(PREFIX, &[5, 4, 3]).unwrap();
    assert!((tail + 4.948_019_5).abs() < 1e-5);
    let nbest = model.turn_nbest(8, 8).unwrap();
    let raw: Vec<_> = nbest.iter().map(|t| t.raw_logprob).collect();
    reference(
        &raw,
        [-2.925211906, -5.496899128, -5.708097696, -5.824740887],
        5e-5,
    );
    let paths: Vec<_> = nbest.into_iter().map(|t| t.tokens).collect();
    let teacher = model.ilme_background_logprobs(&paths).unwrap();
    reference(
        &teacher,
        [-2.896577358, -5.479049444, -5.670097113, -5.828021049],
        5e-5,
    );
    model.revise_turn(&[], 79, 8, 1, 10, &[]).unwrap();
    let pass = model.probe_forced(&[26, 27, 4, 5], true).unwrap();
    reference(
        &pass.encoder_hidden,
        [-1.82489753, 0.98943037, 1.39015329, 0.46794924],
        5e-5,
    );
    reference(
        &pass.logits,
        [0.424072265625, -0.092041015625, 0.31591796875, 3.017578125],
        0.0,
    );
}

#[test]
fn reference_encoder_tap_and_offline_pooling() {
    let mut spikes = signal(1723 * C);
    spikes[13 * C..21 * C].fill(-100.0);
    let streaming = speech_pack(true, false);
    let mut live = open_sirloin(&streaming.source(), &Default::default()).unwrap();
    live.reset(8).unwrap();
    let ctc = replay(&mut *live, &spikes[..79 * C], true);
    reference(
        &ctc.ctc_nonblank_prob_fp32,
        [0.95618874, 0.94416159, 0.94623667, 0.94682384],
        5e-6,
    );
    let probe = live_probe(&mut *live);
    reference(
        &probe.encoder_hidden,
        [-0.93744105, -0.0883733, 0.24152932, -0.21407689],
        5e-5,
    );
    reference(
        &probe.logits,
        [0.39453125, -0.1531982421875, 0.255126953125, 2.9765625],
        0.0,
    );
    let dir = speech_pack(false, true);
    let mut model = open_fettuccine(&dir.source(), &Default::default()).unwrap();
    let probe = model
        .probe_trial(&spikes, 1723, 8, &[26, 27, 4, 5])
        .unwrap();
    reference(
        &probe.encoder_hidden,
        [-0.91092402, -1.62975633, 0.22023265, 1.27942956],
        5e-5,
    );
    reference(
        &probe.logits,
        [0.4105317, -0.20361295, 0.2856507, 3.06980372],
        5e-5,
    );
}

#[test]
fn reference_qwen_unicode_specials_and_prompt_boundaries() {
    use Qwen35Format::*;
    let dir = qwen_pack(1);
    let mut model = open_qwen35(&dir.source(), &Default::default()).unwrap();
    let text = [
        "yes",
        "yes please",
        "e\u{301} नमस्ते",
        "i'm here",
        "   8 中文!",
        "<|endoftext|>hi<|im_end|>",
    ]
    .map(String::from);
    // The C++ portable and NEON dot reductions can cross a half rounding
    // threshold. Trie and flat *within* either implementation must be exact.
    for (format, scores) in [
        (
            RawLower,
            [-5.78015518, -120.2149458, -46.79173326, -23.70300579],
        ),
        (
            SentPeriod,
            [-23.0885582, -125.8971796, -52.64832354, -29.6463809],
        ),
        (
            SpokenPrompt,
            [-28.55152035, -134.5738845, -57.99587631, -35.13136148],
        ),
    ] {
        let shared = model.score_candidates(&text, format, false).unwrap();
        assert_eq!(shared, model.score_candidates(&text, format, true).unwrap());
        reference(&shared, scores, 2e-3);
    }
}

fn check_incremental(run: &Qwen35IncrementalRun, reference: &[f64], terms: &[Vec<f64>]) {
    assert_eq!(run.scores.len(), reference.len());
    assert_eq!(run.tokens.len(), reference.len());
    for (i, &expected) in reference.iter().enumerate() {
        assert_eq!(run.scores[i].to_bits(), expected.to_bits(), "score {i}");
        assert_eq!(run.tokens[i].len(), terms[i].len());
        for (&v, &r) in run.tokens[i].iter().zip(&terms[i]) {
            assert_eq!(f64::from(v).to_bits(), r.to_bits(), "token in path {i}");
        }
    }
}

#[test]
fn qwen_memo_is_bounded_without_losing_the_committed_prefix() {
    use Qwen35Format::RawLower;
    let dir = qwen_pack(2);
    let mut model = CpuQwen35Backend::new(&dir.source(), &Default::default()).unwrap();
    let mut s = model.create_incremental_session().unwrap().unwrap();
    s.prefill_prefix(&["yes".into(), "next".into()], RawLower)
        .unwrap();
    let prefix = s.cached_token_count();
    assert!(prefix > 0);
    let mut score = |n, suffix| {
        s.score_incremental(&vec![String::new(); n], RawLower, suffix, None)
            .unwrap()
    };
    for n in 1..=64 {
        assert!(!score(n, false).memo_hit);
    }
    assert!(score(1, false).memo_hit);
    assert!(!score(1, true).memo_hit);
    assert!(score(1, true).memo_hit);
    assert!(!score(1, false).memo_hit);
    assert_eq!(s.cached_token_count(), prefix);
}

#[test]
fn qwen_progressive_commit_memo_rollback_and_alternate_forks() {
    use Qwen35Format::*;
    let cases = [
        "yes please",
        "yes plus",
        "yes please go",
        "yes plus",
        "yes please go now",
    ]
    .map(String::from);
    let words = ["yes", "please", "next"].map(String::from);
    for schema in [1, 2] {
        let dir = qwen_pack(schema);
        let mut q = CpuQwen35Backend::new(&dir.source(), &Default::default()).unwrap();
        let mut s = q.create_incremental_session().unwrap().unwrap();
        for format in [RawLower, SentPeriod, SpokenPrompt] {
            s.reset_turn();
            let reference = q.score_candidates(&cases, format, true).unwrap();
            for n in 0..=2 {
                let before = s.cached_token_count();
                let run = s
                    .score_incremental(&cases, format, true, (n > 0).then_some(&words[..n]))
                    .unwrap();
                check_incremental(&run, &reference, q.token_scores());
                assert_eq!(run.cache_hit_tokens, before);
                assert_eq!(run.advanced_tokens > 0, n > 0);
                assert_eq!(s.cached_token_count(), before + run.advanced_tokens);
                assert!(!run.memo_hit && !run.rolled_back);
                let hit = s.score_incremental(&cases, format, true, None).unwrap();
                assert!(hit.memo_hit && !hit.rolled_back);
                assert_eq!(
                    (hit.nodes, hit.rows, hit.advanced_tokens, hit.gpu_ms),
                    (0, 0, 0, 0.)
                );
                assert_eq!(hit.cache_hit_tokens, s.cached_token_count());
                assert_eq!(hit.tokens, run.tokens);
            }
            let order: Vec<_> = cases.iter().rev().cloned().collect();
            let swapped = s.score_incremental(&order, format, true, None).unwrap();
            assert!(!swapped.memo_hit && !swapped.rolled_back);
            assert_eq!(
                swapped.scores,
                reference.into_iter().rev().collect::<Vec<_>>()
            );
            let empty = s
                .score_incremental(&[String::new()], format, false, None)
                .unwrap();
            assert_eq!((empty.nodes, empty.rows, empty.cache_hit_tokens), (0, 0, 0));
            assert_eq!(empty.scores, [-50.]);
            assert!(!empty.rolled_back);
            let mixed = [
                String::new(),
                "yes please".to_string(),
                "yes please go".to_string(),
            ];
            let extended = s
                .score_incremental(&mixed, format, false, Some(&words))
                .unwrap();
            assert_eq!(extended.scores[0], -50.);
            assert!(!extended.memo_hit && !extended.rolled_back && extended.advanced_tokens > 0);
            s.prefill_prefix(&words, format).unwrap();
            let covered = s
                .score_incremental(&mixed[1..2], format, false, None)
                .unwrap();
            assert_eq!((covered.nodes, covered.rows), (0, 0));
            assert_eq!(covered.tokens[0], extended.tokens[1]);
            let suffix = s
                .score_incremental(&mixed[1..2], format, true, None)
                .unwrap();
            assert_eq!(suffix.nodes, if format == SpokenPrompt { 1 } else { 0 });
            assert_eq!(
                suffix.rows,
                match format {
                    RawLower => 0,
                    SentPeriod => 1,
                    SpokenPrompt => 2,
                }
            );
            let expected = q.score_candidates(&mixed[1..2], format, false).unwrap();
            check_incremental(&suffix, &expected, q.token_scores());
            let rewrite = s
                .score_incremental(&["yes pledge".to_owned()], format, false, None)
                .unwrap();
            assert!(rewrite.rolled_back && !rewrite.memo_hit);
            assert_eq!(s.cached_token_count(), 0);
            let revisit = s.score_incremental(&cases, format, true, None).unwrap();
            assert!(!revisit.memo_hit);
            s.prefill_prefix(&words, format).unwrap();
            let change = s
                .score_incremental(
                    &[],
                    if format == RawLower {
                        SentPeriod
                    } else {
                        RawLower
                    },
                    true,
                    None,
                )
                .unwrap();
            assert!(change.rolled_back && !change.memo_hit);
            assert_eq!(s.cached_token_count(), 0);
        }
    }
}

#[test]
fn qwen_prefix_stays_at_safe_bpe_and_never_includes_the_last_predicted_token() {
    use Qwen35Format::*;
    let dir = qwen_pack(2);
    let mut q = CpuQwen35Backend::new(&dir.source(), &Default::default()).unwrap();
    let mut s = q.create_incremental_session().unwrap().unwrap();
    let prompt = ["we", "say", "i"].map(String::from);
    s.prefill_prefix(&prompt, SentPeriod).unwrap();
    assert_eq!(s.cached_token_count(), 8);
    let candidates = [
        "we say in time",
        "we say i agree",
        "we say",
        "we say i'm here",
    ]
    .map(String::from);
    let expected = q.score_candidates(&candidates, SentPeriod, false).unwrap();
    let r = s
        .score_incremental(&candidates, SentPeriod, true, None)
        .unwrap();
    assert_eq!(r.cache_hit_tokens, 8);
    assert!(!r.rolled_back);
    check_incremental(&r, &expected, q.token_scores());
    let short = ["ab"].map(String::from);
    let wrong = ["ac", "x"].map(String::from);
    let r = s
        .score_incremental(&short, RawLower, false, Some(&wrong))
        .unwrap();
    assert!(r.rolled_back);
    assert_eq!(r.advanced_tokens, 0); // compare the terminal edge as well
    let r = s
        .score_incremental(&short, RawLower, false, Some(&["ab".into(), "x".into()]))
        .unwrap();
    assert_eq!(r.advanced_tokens, 2); // BOS and a, never b
    assert_eq!(r.nodes, 2);
    let r = s
        .score_incremental(&["ab".into(), "ac".into()], RawLower, false, None)
        .unwrap();
    assert_eq!((r.nodes, r.rows, r.cache_hit_tokens), (0, 1, 2));
    assert_eq!(r.tokens[0].len(), 2);
    let fresh = q
        .score_candidates(&["ab".into(), "ac".into()], RawLower, false)
        .unwrap();
    check_incremental(&r, &fresh, q.token_scores());
}

#[test]
fn qwen_gqa_growth_to_256_reset_and_session_lifetime() {
    use Qwen35Format::RawLower;
    let dir = qwen_pack(2);
    let mut q = CpuQwen35Backend::new(&dir.source(), &Default::default()).unwrap();
    let mut s = q.create_incremental_session().unwrap().unwrap();
    let mut other = q.create_incremental_session().unwrap().unwrap();
    for n in [0, 1, 2, 3, 31, 32, 63, 64, 65, 127, 128, 192, 255] {
        let body = "z".repeat(n);
        s.prefill_prefix(&[body.clone(), "hold".into()], RawLower)
            .unwrap();
        assert_eq!(s.cached_token_count(), n as u32 + 1);
        let candidates = [format!("{body}a"), format!("{body}b"), body.clone()];
        let r = s
            .score_incremental(&candidates, RawLower, true, None)
            .unwrap();
        assert_eq!((r.nodes, r.rows), (0, 1));
        let expected = q.score_candidates(&candidates, RawLower, false).unwrap();
        check_incremental(&r, &expected, q.token_scores());
        if n < 252 {
            let branches = [
                format!("{body} abc"),
                format!("{body} ac"),
                format!("{body} aby"),
            ];
            let changed = s
                .score_incremental(&branches, RawLower, true, None)
                .unwrap();
            assert!(!changed.memo_hit && !changed.rolled_back);
            let expected = q.score_candidates(&branches, RawLower, false).unwrap();
            check_incremental(&changed, &expected, q.token_scores());
        }
        assert_eq!(other.cached_token_count(), 0);
    }
    assert!(s
        .prefill_prefix(&["z".repeat(256), "hold".into()], RawLower)
        .is_err());
    assert!(s
        .score_incremental(&["z".repeat(257)], RawLower, true, None)
        .is_err());
    assert!(s
        .score_incremental(&vec![String::new(); 65], RawLower, true, None)
        .is_err());
    assert!(s
        .score_incremental(&["x".repeat(4097)], RawLower, true, None)
        .is_err());
    assert_eq!(s.cached_token_count(), 256);
    s.reset_turn();
    assert_eq!(s.cached_token_count(), 0);
    let cases = ["z quite different now", "z quite different then"].map(String::from);
    let expected = q.score_candidates(&cases, RawLower, false).unwrap();
    let terms = q.token_scores().to_vec();
    drop(q);
    s.prefill_prefix(&["z".into(), "next".into()], RawLower)
        .unwrap();
    let r = s.score_incremental(&cases, RawLower, true, None).unwrap();
    check_incremental(&r, &expected, &terms);
    let r2 = other
        .score_incremental(&cases, RawLower, true, None)
        .unwrap();
    assert_eq!(r.tokens, r2.tokens);
}

#[test]
fn qwen_question_forks_share_the_prefix_and_keep_the_winning_terms() {
    use Qwen35Format::*;
    let dir = qwen_pack(2);
    let mut model = CpuQwen35Backend::new(&dir.source(), &Default::default()).unwrap();
    let mut session = model.create_incremental_session().unwrap().unwrap();
    let candidates = ["yes please", "yes there", "yes", "yes please"].map(String::from);
    for format in [SentPeriod, SpokenPrompt] {
        session.reset_turn();
        let period = session
            .score_incremental(&candidates, format, true, None)
            .unwrap();
        let alt: Vec<_> = candidates
            .iter()
            .map(|s| format!("{s}{}", if format == SentPeriod { "?" } else { "?\"" }))
            .collect();
        let question = session
            .score_incremental(&alt, format, false, None)
            .unwrap();
        let both = session
            .score_incremental_with_punct(&candidates, format, true, true, None)
            .unwrap();
        assert!(!both.memo_hit);
        assert!(both.nodes < period.nodes + question.nodes);
        assert!(both.rows < period.rows + question.rows);
        if format == SentPeriod {
            assert_eq!((period.nodes, period.rows), (both.nodes, both.rows));
        }
        for i in 0..candidates.len() {
            let expected = if question.scores[i] > period.scores[i] {
                &question
            } else {
                &period
            };
            assert_eq!(both.scores[i], expected.scores[i]);
            assert_eq!(both.tokens[i], expected.tokens[i]);
        }
        assert!(
            session
                .score_incremental_with_punct(&candidates, format, true, true, None)
                .unwrap()
                .memo_hit
        );
        let committed = ["yes".into(), "next".into()];
        session.prefill_prefix(&committed, format).unwrap();
        let cached = session
            .score_incremental_with_punct(&candidates, format, true, true, Some(&committed))
            .unwrap();
        assert_eq!(cached.tokens, both.tokens);
        let pending = session
            .score_incremental_with_punct(&candidates, format, false, true, None)
            .unwrap();
        assert_eq!(
            pending.tokens,
            session
                .score_incremental(&candidates, format, false, None)
                .unwrap()
                .tokens
        );
    }
}

#[test]
fn qwen_conversation_conditions_current_terms_only_and_survives_prefix_rollback() {
    use Qwen35Format::*;
    let dir = qwen_pack(2);
    let mut model = CpuQwen35Backend::new(&dir.source(), &Default::default()).unwrap();
    let mut session = model.create_incremental_session().unwrap().unwrap();
    let previous = ["yes".into(), "go".into()];
    let candidates = ["next".into(), "no".into()];
    for (format, formatted, prefix) in [
        (RawLower, "yes\ngo\nnext", "yes\ngo\n"),
        (SentPeriod, "\nYes.\nGo.\nNext.", "\nYes.\nGo.\n"),
        (
            SpokenPrompt,
            "The person said: \"Yes.\"\nThe person said: \"Go.\"\nThe person said: \"Next.\"",
            "The person said: \"Yes.\"\nThe person said: \"Go.\"\nThe person said: \"",
        ),
    ] {
        session.set_conversation_context(&previous, format).unwrap();
        let before = session.cached_token_count();
        assert!(before > 1);
        let run = session
            .score_incremental(&candidates, format, true, None)
            .unwrap();
        assert_eq!(run.cache_hit_tokens, before);
        model
            .score_candidates(&[formatted.into(), prefix.into()], RawLower, true)
            .unwrap();
        let flat = model.token_scores();
        let current: Vec<f32> = flat[0][flat[1].len()..].iter().map(|&x| x as f32).collect();
        assert_eq!(run.tokens[0], current);
        session
            .prefill_prefix(&["wrong".into(), "hold".into()], format)
            .unwrap();
        let rollback = session
            .score_incremental(&candidates, format, true, None)
            .unwrap();
        assert!(rollback.rolled_back);
        assert_eq!(rollback.tokens, run.tokens);
        session.reset_turn();
        let bare = session
            .score_incremental(&candidates, format, true, None)
            .unwrap();
        assert_ne!(bare.tokens, run.tokens);
        assert_eq!(
            bare.scores,
            model.score_candidates(&candidates, format, false).unwrap()
        );
        session.set_conversation_context(&previous, format).unwrap();
        session.set_conversation_context(&[], format).unwrap();
        assert_eq!(session.cached_token_count(), 0);
        assert_eq!(
            session
                .score_incremental(&candidates, format, true, None)
                .unwrap()
                .scores,
            bare.scores
        );
    }
    session
        .set_conversation_context(&["z".repeat(500)], RawLower)
        .unwrap();
    assert_eq!(session.cached_token_count(), 129);
    let max = ["z".repeat(256)];
    let run = session
        .score_incremental(&max, RawLower, true, None)
        .unwrap();
    assert_eq!(
        run.scores,
        model.score_candidates(&max, RawLower, false).unwrap()
    );
}

#[test]
fn pass2_and_live_teachers_match_their_own_nbest_without_mutating_either_source() {
    let dir = speech_pack(true, true);
    let mut model = open_sirloin(&dir.source(), &live_config(KvCacheMode::Q8Cross)).unwrap();
    let spikes = signal(79 * C);
    model.reset(8).unwrap();
    replay(&mut *model, &spikes, true);
    assert!(model.can_defer_gate_encode());
    assert_eq!(model.finish_gate_encode().unwrap(), 0.);
    assert_eq!(model.finish_gate_encode().unwrap(), 0.);
    let before = live_probe(&mut *model);
    assert!(model.score_revision_paths(&[vec![4]]).is_err());
    assert!(model.turn_nbest_revision(&[], 79, 8, 3, 10).is_err());
    assert!(model.turn_nbest_revision(&[], 80, 8, 8, 10).is_err());
    for beam in [8, 16] {
        let causal = model.turn_nbest(beam, 10).unwrap();
        let revision = model.turn_nbest_revision(&spikes, 79, 8, beam, 10).unwrap();
        assert_eq!(revision.len(), beam as usize);
        assert_eq!(
            model.turn_nbest_revision(&[], 79, 8, beam, 10).unwrap(),
            revision
        );
        let paths: Vec<_> = causal
            .iter()
            .chain(&revision)
            .map(|p| p.tokens.clone())
            .collect();
        let live = model.score_live_paths(&paths).unwrap();
        let pass2 = model.score_revision_paths(&paths).unwrap();
        assert_eq!((live.len(), pass2.len()), (paths.len(), paths.len()));
        assert_ne!(live, pass2);
        for (t, lp) in causal
            .iter()
            .zip(&live)
            .chain(revision.iter().zip(&pass2[causal.len()..]))
        {
            assert!(
                (lp - t.raw_logprob).abs() < 1e-5,
                "{} vs {lp}",
                t.raw_logprob
            );
        }
        assert_eq!(model.score_live_paths(&paths).unwrap(), live);
        assert!(model.score_revision_paths(&[vec![WAIT]]).is_err());
        assert!(model.score_live_paths(&[vec![EOS]]).is_err());
        assert_same(&before, &live_probe(&mut *model));
    }
    model.reset(8).unwrap();
    assert!(model.score_revision_paths(&[vec![4]]).is_err());
}

#[test]
fn live_beam_five_and_eight_capture_preserves_the_acoustic_winner() {
    let dir = speech_pack(true, true);
    let mut model = open_sirloin(&dir.source(), &live_config(KvCacheMode::Fp16)).unwrap();
    model.reset(8).unwrap();
    replay(&mut *model, &signal(32 * C), false);
    for beam in [5, 8] {
        model.set_capture_live_nbest(false);
        let acoustic = model.decode_live(PREFIX, beam, 8, false).unwrap();
        model.set_capture_live_nbest(true);
        let captured = model.decode_live(PREFIX, beam, 8, false).unwrap();
        same_prediction(&acoustic, &captured);
        let paths = model.last_live_candidates();
        assert_eq!(paths.len(), beam as usize);
        assert!(paths.iter().all(|p| p.acoustic_tail_sum.is_finite()
            && matches!(p.hypothesis.stop, Some(StopReason::Eos | StopReason::Wait))));
        same_prediction(&captured, &paths[0].hypothesis);
    }
}
