//! Replay only integrity-checked, synthetic validation fixtures. Set
//! BCI_VULKAN_FIXTURES to the directory containing fixtures.json to run an
//! exported suite outside the local Android validation build.
use bci_vulkan::*;
use serde_json::Value;
#[path = "support/fixtures.rs"]
mod exported;
use exported::{checked, fixtures, read};
use std::{fs, path::Path};

fn modes() -> [RuntimeConfig; 3] {
    std::array::from_fn(|i| RuntimeConfig {
        force_virtual_subgroup16: i == 1,
        force_split_lane: i == 2,
        ..Default::default()
    })
}
#[test]
fn qwen_schemas_and_trie_parity() -> Result<()> {
    enable_validation();
    let cases = fixtures("qwen35");
    let mut worst_error = 0.0_f64;
    let mut worst_flat = 0.0_f64;
    let mut baseline = std::collections::HashMap::new();
    for mode in modes() {
        for (pack, corpus, golden, _) in &cases {
            let mut engine = open_qwen35(&PackSource::from_dir(pack), &mode)?;
            assert_eq!(
                engine.manifest().val_index_sha256.as_deref(),
                corpus["val_index_sha256"].as_str()
            );
            assert_eq!(
                engine.weight_bytes(),
                fs::metadata(pack.join("qwen35_weights.bin"))?.len()
            );
            let candidates: Vec<String> =
                serde_json::from_value(corpus["candidates"].clone()).unwrap();
            let format = match corpus["format"].as_str().unwrap() {
                "rawLower" => Qwen35Format::RawLower,
                "sentPeriod" => Qwen35Format::SentPeriod,
                "spokenPrompt" => Qwen35Format::SpokenPrompt,
                _ => panic!(),
            };
            let scores = engine.score_candidates(&candidates, format, false)?;
            let flat = engine.score_candidates(&candidates, format, true)?;
            assert_eq!(scores, engine.score_candidates(&candidates, format, false)?);
            assert_eq!(scores.len(), candidates.len());
            if format == Qwen35Format::RawLower {
                assert_eq!(scores[0], -50.);
            }
            for (i, (&trie, &control)) in scores.iter().zip(&flat).enumerate() {
                worst_error = worst_error.max((trie - golden["scores"][i].as_f64().unwrap()).abs());
                worst_flat = worst_flat.max((trie - control).abs());
            }
            assert_eq!(
                &scores,
                baseline.entry(format).or_insert_with(|| scores.clone())
            );
            assert!(
                worst_error <= 0.05 && worst_flat <= 1e-5,
                "{pack:?} {format:?} reference error {worst_error}, trie-flat {worst_flat}"
            );
        }
    }
    eprintln!("Qwen {} fixture/mode pairs, max reference error {worst_error}, trie-flat {worst_flat}, validation {:?}",3*cases.len(),validation_counts());
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[path = "../src/npz.rs"]
mod npz;
fn pack_error(s: impl Into<String>) -> BciError {
    BciError::PackValidation(s.into())
}
fn samples(base: &Path, t: &Value, key: &str) -> Vec<f32> {
    assert_eq!(t["dtype"], "<f4");
    let data = checked(
        &base.join(t[key].as_str().unwrap()),
        &t[format!("{key}_sha256")],
    );
    npz::floats(&data, true).unwrap()
}
fn ids(v: &Value) -> Vec<i32> {
    serde_json::from_value(v.clone()).unwrap()
}
fn u(v: &Value) -> u32 {
    v.as_u64().unwrap().try_into().unwrap()
}
fn check_path(out: &DecodeOutput, path: &Value) {
    assert_eq!(out.token_ids, ids(&path["token_ids"]));
    assert_eq!(out.token_ids.len(), out.token_logprobs.len());
    assert!(out.token_logprobs.iter().all(|v| v.is_finite() && *v <= 0.));
    assert!(matches!(
        out.stop,
        Some(StopReason::Wait | StopReason::Budget | StopReason::Eos)
    ));
}
#[derive(Default, Debug)]
struct Differences {
    max: f64,
    rmse: f64,
    cosine_loss: f64,
    arrays: usize,
}
impl Differences {
    fn compare(&mut self, got: &[f32], array: &npz::Array, n: usize, width: u32) {
        assert_eq!(array.dtype, "<f4");
        assert_eq!(array.shape, [n, width as usize]);
        let want = array.floats().unwrap();
        assert_eq!(got.len(), want.len());
        let (mut sum, mut dot, mut a2, mut b2) = (0., 0., 0., 0.);
        for (&a, &b) in got.iter().zip(&want) {
            assert!(a.is_finite());
            let (a, b) = (f64::from(a), f64::from(b));
            self.max = self.max.max((a - b).abs());
            sum += (a - b) * (a - b);
            dot += a * b;
            a2 += a * a;
            b2 += b * b;
        }
        let cosine = if a2 * b2 == 0. {
            f64::from(u32::from(got == want))
        } else {
            dot / (a2 * b2).sqrt()
        };
        self.rmse = self.rmse.max((sum / got.len() as f64).sqrt());
        self.cosine_loss = self.cosine_loss.max(1. - cosine);
        self.arrays += 1;
        assert!(
            self.max <= 0.05 && self.rmse <= 0.005 && cosine >= 0.99999,
            "{self:?}"
        );
    }
}
#[test]
fn fettuccine_validation() -> Result<()> {
    enable_validation();
    let cases = fixtures("fettuccine");
    let mut stats = Differences::default();
    let mut trials = 0;
    for cfg in modes() {
        for (pack, corpus, reference, base) in &cases {
            eprintln!(
                "FETTUCCINE {} virtual16={} split={}",
                base.display(),
                cfg.force_virtual_subgroup16,
                cfg.force_split_lane
            );
            let mut engine = open_fettuccine(&PackSource::from_dir(pack), &cfg)?;
            let m = engine.manifest().clone();
            assert_eq!(
                m.val_index_sha256,
                corpus["val_index_sha256"].as_str().unwrap()
            );
            let archive = npz::read(&checked(&base.join("golden.npz"), &reference["npz_sha256"]))?;
            for (i, t) in corpus["trials"].as_array().unwrap().iter().enumerate() {
                let x = samples(base, t, "spikes");
                let prompt = ids(&t["decoder_input_ids"]);
                let n = u(&t["num_bins"]);
                let day = t["day"].as_i64().unwrap() as i32;
                if let Some(id) = m.adapter_day {
                    assert!(engine.probe_trial(&x, n, id + 1, &prompt).is_err());
                    assert!(engine.decode_trial(&x, n, -1, 5, 1).is_err());
                }
                let probe = engine.probe_trial(&x, n, day, &prompt)?;
                stats.compare(
                    &probe.encoder_hidden,
                    &archive[&format!("trial_{i}_encoder_hidden")],
                    m.capacity_bins as usize,
                    m.d_model,
                );
                stats.compare(
                    &probe.logits,
                    &archive[&format!("trial_{i}_logits")],
                    prompt.len(),
                    m.vocab_size,
                );
                let out = engine.decode_trial(&x, n, day, u(&corpus["max_tokens"]), 1)?;
                check_path(&out, &reference["trials"][i]["greedy"]);
                if i == 0 && m.pre_adapter_kind == FettuccinePreAdapterKind::None {
                    let c = m.in_channels as usize;
                    for (kind, width) in [
                        (FettuccinePreAdapterKind::Dense, c),
                        (FettuccinePreAdapterKind::BlockDiagonal128, 128),
                    ] {
                        let mut identity = vec![0.; c * width];
                        for j in 0..c {
                            identity[j * width + j % width] = 1.;
                        }
                        engine.set_pre_adapter(kind, &identity, &vec![0.; c], &vec![1.; c])?;
                        assert!(engine.set_pre_adapter(kind, &[f32::NAN], &[], &[]).is_err());
                        let repeat = engine.probe_trial(&x, n, day, &prompt)?;
                        assert_eq!(probe.logits, repeat.logits);
                        assert_eq!(probe.encoder_hidden, repeat.encoder_hidden);
                    }
                    engine.clear_pre_adapter()?;
                    let beam = engine.decode_trial(&x, n, day, 4, 3)?;
                    assert!(beam.stop.is_some() && beam.token_ids.len() <= 4);
                }
                trials += 1;
            }
        }
    }
    eprintln!(
        "FETTUCCINE {trials} trials {stats:?} validation {:?}",
        validation_counts()
    );
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[derive(Default)]
struct Recording {
    hidden: Vec<f32>,
    blank: Vec<f32>,
    nonblank: Vec<f32>,
    winners: Vec<u8>,
    logits: Vec<Vec<f32>>,
}
fn replay(
    engine: &mut VulkanSirloinBackend,
    x: &[f32],
    day: i32,
    prompt: &[i32],
) -> Result<Recording> {
    let c = engine.manifest().in_channels as usize;
    assert_eq!(x.len() % c, 0);
    engine.reset(day)?;
    let mut r = Recording::default();
    for samples in x.chunks(16 * c) {
        let out = engine.encode_chunk(samples, (samples.len() / c) as u32, false)?;
        assert!(out.encode_ms > 0. && out.gpu_ms >= 0.);
        let probe = engine.probe_forced(prompt, false)?;
        r.hidden.extend(probe.encoder_hidden);
        r.logits.push(probe.logits);
        r.blank.extend(out.ctc_blank_prob_fp16);
        r.nonblank.extend(out.ctc_nonblank_prob_fp32);
        r.winners.extend(engine.ctc_blank_winners());
    }
    Ok(r)
}
fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            assert!(x.is_finite() && y.is_finite());
            (x - y).abs()
        })
        .fold(0., f32::max)
}
fn logp(row: &[f32], id: usize) -> f64 {
    let peak = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    f64::from(row[id])
        - peak
        - row
            .iter()
            .map(|&v| (f64::from(v) - peak).exp())
            .sum::<f64>()
            .ln()
}
fn verify_live_candidates(
    engine: &mut VulkanSirloinBackend,
    tok: &Value,
    prompt: &[i32],
    budget: u32,
    beam: u32,
) -> Result<usize> {
    let prefix = ids(&tok["prefix_tokens"]);
    let committed = prompt.strip_prefix(prefix.as_slice()).unwrap();
    let vocab = engine.manifest().vocab_size as usize;
    let reference = engine.decode_live(prompt, beam, budget, false)?;
    assert!(engine.last_live_candidates().is_empty());
    engine.set_capture_live_nbest(true);
    let winner = engine.decode_live(prompt, beam, budget, false)?;
    assert_eq!(winner.token_ids, reference.token_ids);
    assert_eq!(winner.token_logprobs, reference.token_logprobs);
    assert_eq!(winner.stop, reference.stop);
    let candidates = engine.last_live_candidates();
    engine.set_capture_live_nbest(false);
    assert!(engine.last_live_candidates().is_empty());
    assert!(!candidates.is_empty() && candidates.len() <= beam as usize);
    let mut previous_rank = f64::INFINITY;
    for candidate in &candidates {
        let path = &candidate.hypothesis;
        let tail = path.token_ids.strip_prefix(committed).unwrap();
        let stop = match path.stop {
            Some(StopReason::Eos) => u(&tok["eos_id"]),
            Some(StopReason::Wait) => u(&tok["wait_id"]),
            _ => panic!("A captured candidate must have a terminal edge"),
        } as i32;
        let forced = [prompt, tail].concat();
        let probe = engine.probe_forced(&forced, false)?;
        let logits = probe.logits.chunks_exact(vocab).skip(prompt.len() - 1);
        assert_eq!(logits.len(), tail.len() + 1);
        let expected = tail
            .iter()
            .copied()
            .chain([stop])
            .zip(logits)
            .map(|(id, row)| logp(row, id as usize))
            .sum::<f64>();
        assert!((candidate.acoustic_tail_sum - expected).abs() < 0.001);
        let rank = candidate.acoustic_tail_sum / ((tail.len() + 1) as f64).powf(0.2);
        assert!(rank <= previous_rank + 1e-5);
        previous_rank = rank;
    }
    Ok(candidates.len())
}

fn verify_turns(engine: &mut VulkanSirloinBackend, tok: &Value, budget: u32) -> Result<()> {
    let prefix = ids(&tok["prefix_tokens"]);
    let eos = u(&tok["eos_id"]) as usize;
    let vocab = engine.manifest().vocab_size as usize;
    for width in [8, 16] {
        let nbest = engine.turn_nbest(width, budget)?;
        assert_eq!(nbest.len(), width as usize);
        for candidate in &nbest {
            assert!(candidate.raw_logprob.is_finite() && candidate.raw_logprob <= 0.);
            assert!(candidate.tokens.len() < budget as usize);
            assert!(candidate.tokens.iter().all(|&v| (v as usize) < eos));
        }
        let best = &nbest[0];
        let prompt = [prefix.as_slice(), &best.tokens].concat();
        let probe = engine.probe_forced(&prompt, false)?;
        let mut expected = 0.;
        for (j, &target) in best.tokens.iter().chain([eos as i32].iter()).enumerate() {
            let first = (prefix.len() - 1 + j) * vocab;
            let mut row = probe.logits[first..=first + eos].to_vec();
            let mut suppressed = ids(&tok["suppress_tokens"]);
            if j == 0 {
                suppressed.extend(ids(&tok["begin_suppress_tokens"]));
            }
            for id in suppressed {
                if (id as usize) < eos {
                    row[id as usize] = f32::NEG_INFINITY;
                }
            }
            expected += logp(&row, target as usize);
        }
        assert!(
            (best.raw_logprob - expected).abs() <= 0.02 * (1 + best.tokens.len()) as f64,
            "{best:?}, expected {expected}"
        );
    }
    Ok(())
}

#[test]
fn sirloin_validation() -> Result<()> {
    enable_validation();
    let cases = fixtures("sirloin");
    let mut stats = Differences::default();
    let mut max_ilme = 0f64;
    let mut max_ctc = 0f32;
    let mut boundaries = 0;
    let mut captured = 0;
    for mut cfg in modes() {
        cfg.reuse_frontend = true;
        cfg.revision_draft = true;
        for (pack, corpus, reference, base) in &cases {
            eprintln!(
                "SIRLOIN {} virtual16={} split={}",
                base.display(),
                cfg.force_virtual_subgroup16,
                cfg.force_split_lane
            );
            cfg.kv_cache_override = Some(KvCacheMode::from_str_name(
                reference["kv_cache"].as_str().unwrap(),
            )?);
            let mut engine = VulkanSirloinBackend::open(&PackSource::from_dir(pack), &cfg)?;
            let m = engine.manifest().clone();
            assert_eq!(
                m.val_index_sha256,
                corpus["val_index_sha256"].as_str().unwrap()
            );
            let archive = npz::read(&checked(&base.join("golden.npz"), &reference["npz_sha256"]))?;
            let tok = read(&pack.join("tokenizer_meta.json"));
            let prefix = ids(&tok["prefix_tokens"]);
            let wait = u(&tok["wait_id"]) as i32;
            let c = m.in_channels as usize;
            let budget = u(&corpus["max_tokens"]);
            assert_eq!(corpus["ilme_bins"], 64);
            assert_eq!(
                corpus["ilme_day"],
                *m.day_affines.day_ids.iter().min().unwrap()
            );
            for (i, t) in corpus["trials"].as_array().unwrap().iter().enumerate() {
                let want = &reference["trials"][i];
                let x = samples(base, t, "spikes");
                let prompt = ids(&t["decoder_input_ids"]);
                let n = u(&t["num_bins"]) as usize;
                let day = t["day"].as_i64().unwrap() as i32;
                let a = |key: &str| &archive[&format!("trial_{i}_{key}")];
                let r = replay(&mut engine, &x, day, &prompt)?;
                stats.compare(&r.hidden, a("encoder_hidden"), n, m.d_model);
                stats.compare(
                    r.logits.last().unwrap(),
                    a("logits"),
                    prompt.len(),
                    m.vocab_size,
                );
                max_ctc = max_ctc
                    .max(max_diff(&r.blank, &a("ctc_blank").floats()?))
                    .max(max_diff(&r.nonblank, &a("ctc_nonblank").floats()?));
                assert!(max_ctc <= 0.002, "CTC error {max_ctc}");
                assert_eq!(r.winners, a("ctc_blank_winner").data);
                if n % 16 != 0 {
                    assert!(engine.encode_chunk(&x[..16 * c], 16, false).is_err());
                }
                let greedy = engine.decode_live(&prefix, 1, budget, true)?;
                check_path(&greedy, &want["greedy"]);
                check_path(
                    &engine.decode_live(&prefix, 3, budget, true)?,
                    &want["beam3"],
                );
                check_path(
                    &engine.decode_live(&prefix, 8, budget, true)?,
                    &want["beam8"],
                );
                for beam in [3, 5, 8] {
                    captured += verify_live_candidates(&mut engine, &tok, &prompt, budget, beam)?;
                }
                let paths: Vec<Vec<i32>> =
                    serde_json::from_value(corpus["ilme_paths"].clone()).unwrap();
                let ilme = engine.ilme_background_logprobs(&paths)?;
                assert_eq!(ilme.len(), paths.len());
                for (j, lp) in ilme.iter().enumerate() {
                    max_ilme =
                        max_ilme.max((lp - want["ilme_logprobs"][j].as_f64().unwrap()).abs());
                }
                assert!(max_ilme <= 0.001, "ILME error {max_ilme}");
                assert_eq!(
                    engine.probe_forced(&prompt, false)?.logits,
                    *r.logits.last().unwrap()
                );
                let tail = &prompt[prefix.len()..];
                let forced = engine.score_forced_tail(&prefix, tail)?;
                let expected = tail
                    .iter()
                    .chain([wait].iter())
                    .zip(
                        r.logits
                            .last()
                            .unwrap()
                            .chunks_exact(m.vocab_size as usize)
                            .skip(prefix.len() - 1),
                    )
                    .map(|(&id, row)| logp(row, id as usize))
                    .sum::<f64>()
                    / (tail.len() + 1) as f64;
                assert!(
                    (f64::from(forced) - expected).abs() < 0.002,
                    "forced {forced}, expected {expected}"
                );
                verify_turns(&mut engine, &tok, budget)?;
                let revision = u(&t["revision_bins"]);
                let raw = engine.revise_turn(
                    &x[..revision as usize * c],
                    revision,
                    day,
                    1,
                    budget,
                    &[],
                )?;
                check_path(&raw, &want["pass2"]);
                let pass = engine.probe_forced(&prompt, true)?;
                stats.compare(
                    &pass.encoder_hidden,
                    a("pass2_encoder_hidden"),
                    (revision + m.prefix_sink_bins) as usize,
                    m.d_model,
                );
                stats.compare(&pass.logits, a("pass2_logits"), prompt.len(), m.vocab_size);
                let reused =
                    engine.revise_turn(&[], revision, day, 1, budget, &greedy.token_ids)?;
                check_path(&reused, &want["pass2"]);
                let saved = engine.probe_forced(&prompt, true)?;
                assert!(max_diff(&saved.encoder_hidden, &pass.encoder_hidden) <= 1e-4);
                assert!(max_diff(&saved.logits, &pass.logits) <= 0.01);
                assert_eq!(
                    engine.probe_forced(&prompt, false)?.logits,
                    *r.logits.last().unwrap()
                );
                let future = samples(base, t, "future_spikes");
                let cuts = t["future_cuts"].as_array().unwrap();
                assert_eq!(cuts.len(), u(&want["future_boundaries"]) as usize);
                for cut in cuts {
                    let cut = u(cut) as usize;
                    let mut alternate = future.clone();
                    alternate[..cut * c].copy_from_slice(&x[..cut * c]);
                    let z = replay(&mut engine, &alternate, day, &prompt)?;
                    assert_eq!(
                        z.hidden[..cut * m.d_model as usize],
                        r.hidden[..cut * m.d_model as usize]
                    );
                    assert_eq!(z.blank[..cut], r.blank[..cut]);
                    assert_eq!(z.nonblank[..cut], r.nonblank[..cut]);
                    assert_eq!(z.winners[..cut], r.winners[..cut]);
                    assert_eq!(z.logits[..cut / 16], r.logits[..cut / 16]);
                    assert_ne!(z.hidden, r.hidden);
                    boundaries += 1;
                }
                assert!(engine.can_defer_gate_encode());
                for first in [16, 144] {
                    engine.reset(day)?;
                    let mut start = 0;
                    while start < n {
                        let len = (n - start).min(if start == 0 { first } else { 16 });
                        let chunk = &x[start * c..(start + len) * c];
                        let gate = engine.encode_chunk_gate_only(chunk, len as u32, false)?;
                        assert_eq!(gate.ctc_nonblank_prob_fp32, r.nonblank[start..start + len]);
                        assert_eq!(gate.ctc_blank_prob_fp16, r.blank[start..start + len]);
                        assert_eq!(engine.ctc_blank_winners(), &r.winners[start..start + len]);
                        start += len;
                    }
                    assert!(engine.decode_live(&prefix, 1, budget, false).is_err());
                    engine.finish_gate_encode()?;
                    let wake = engine.probe_forced(&prompt, false)?;
                    let start = (n - 1) / 16 * 16 * m.d_model as usize;
                    assert_eq!(wake.encoder_hidden, r.hidden[start..]);
                    assert_eq!(wake.logits, *r.logits.last().unwrap());
                    let resumed = engine.decode_live(&prefix, 1, budget, true)?;
                    assert_eq!(resumed.token_ids, greedy.token_ids);
                    assert_eq!(resumed.token_logprobs, greedy.token_logprobs);
                    assert_eq!(resumed.stop, greedy.stop);
                }
                engine.reset(day)?;
                engine.set_day_affine_override(&vec![0.; 128 * c], &vec![0.; c])?;
                engine.encode_chunk(&x[..16 * c], 16, false)?;
                assert_ne!(
                    engine.probe_forced(&prompt, false)?.encoder_hidden,
                    r.hidden[..16 * m.d_model as usize]
                );
                engine.reset(day)?;
                engine.encode_chunk(&x[..16 * c], 16, false)?;
                assert_eq!(engine.probe_forced(&prompt, false)?.logits, r.logits[0]);
                engine.discard_turn()?;
                assert!(engine.probe_forced(&prompt, false).is_err());
            }
        }
    }
    eprintln!("SIRLOIN {} case/mode pairs {boundaries} future cuts {captured} Beam-3/5/8 terminals {stats:?}, CTC {max_ctc}, ILME {max_ilme}, validation {:?}",cases.len()*3,validation_counts());
    assert_eq!(validation_counts().0, 0);
    Ok(())
}
