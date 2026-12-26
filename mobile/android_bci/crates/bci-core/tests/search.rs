#![forbid(unsafe_code)]
use bci_core::*;

fn tok() -> WhisperTokenizer {
    WhisperTokenizer {
        prefix_tokens: vec![7],
        suppress_tokens: vec![],
        begin_suppress_tokens: vec![],
        eos_id: 6,
        wait_id: 8,
        bytes: [" in", "side", ",", " now", " no", " later", "", "", ""]
            .map(|s| s.as_bytes().to_vec())
            .to_vec(),
        cleanup: true,
    }
}
fn hyp(ids: &[i32]) -> DecodeOutput {
    DecodeOutput {
        token_ids: ids.to_vec(),
        token_logprobs: vec![-0.01; ids.len()],
        stop: Some(StopReason::Wait),
        ..Default::default()
    }
}

#[test]
fn confla3_filters_punctuation_and_uses_geometric_mean() {
    let tok = tok();
    let mut output = hyp(&[0, 1, 2, 3]);
    output.token_logprobs = [0.80f32, 0.71, 0.01, 0.1].map(f32::ln).to_vec();
    let mut conf = SearchPolicy::default();
    let mut la = SearchPolicy::new(DecodePolicy::La3);
    for n in 1..=3 {
        conf.update(&output, false, &tok, |_| unreachable!())
            .unwrap();
        assert_eq!(conf.committed.is_empty(), n < 3);
    }
    assert_eq!(conf.committed, [0, 1, 2]);
    output.token_logprobs[1] = 0.69f32.ln();
    conf.reset();
    for _ in 0..3 {
        for p in [&mut la, &mut conf] {
            p.update(&output, false, &tok, |_| unreachable!()).unwrap();
        }
    }
    assert_eq!(la.committed, [0, 1, 2]);
    assert!(conf.committed.is_empty());
    let mut calls = Vec::new();
    conf.update(&hyp(&[4]), false, &tok, |tail| {
        calls.push(tail.to_vec());
        Ok(if tail == [4] { 0.149 } else { 0. })
    })
    .unwrap();
    assert_eq!(calls, [output.token_ids.clone(), vec![4]]);
    assert_eq!(conf.display, output.token_ids);
    conf.update(&hyp(&[4]), false, &tok, |tail| {
        Ok(if tail == [4] { 0.15 } else { 0. })
    })
    .unwrap();
    assert_eq!(conf.display, [4]);
    conf.update(&hyp(&[5]), true, &tok, |_| unreachable!())
        .unwrap();
    assert_eq!(conf.committed, [5]);
    assert!(conf
        .update(&hyp(&[0]), true, &tok, |_| unreachable!())
        .is_err());
}

#[test]
fn both_forced_tails_exclude_committed_tokens() {
    let mut policy = SearchPolicy::default();
    let t = tok();
    for _ in 0..3 {
        policy
            .update(&hyp(&[0, 3]), false, &t, |_| unreachable!())
            .unwrap();
    }
    let mut tails = Vec::new();
    policy
        .update(&hyp(&[0, 4]), false, &t, |tail| {
            tails.push(tail.to_vec());
            Ok(-1.)
        })
        .unwrap();
    assert_eq!(tails, [vec![3], vec![4]]);
    assert_eq!(policy.committed, [0]);
    assert_eq!(policy.display, [0, 3]);
}

#[test]
fn whisper_greedy_wait_final_eos_and_beams() {
    let t = tok();
    let search = WhisperSearch::new(&t, 16, false).unwrap();
    let model = |input: &[i32]| {
        let mut logits = vec![-8.; 9];
        if input.len() == 1 {
            logits[4] = 6.;
        } else {
            logits[8] = 4.;
            logits[6] = 3.;
        }
        Ok(logits)
    };
    for beam in [1, 3, 8, 16] {
        for final_arrival in [false, true] {
            let out = search.decode(&[7], beam, 5, final_arrival, model).unwrap();
            assert_eq!(
                out.stop,
                Some(if final_arrival {
                    StopReason::Eos
                } else {
                    StopReason::Wait
                })
            );
            assert_eq!(out.token_ids, [4]);
        }
    }
    let mut called = Vec::new();
    search
        .score_forced_tail(&[7], &[4], |ids| {
            called.push(ids.to_vec());
            model(ids)
        })
        .unwrap();
    assert_eq!(called, [vec![7], vec![7, 4]]);
    let tied = search
        .decode(&[7], 3, 1, false, |_| {
            Ok(vec![0., 0., 0., -1., -1., -1., -10., -10., -10.])
        })
        .unwrap();
    assert_eq!(tied.token_ids, [2]);
    assert_eq!(tied.stop, Some(StopReason::Budget));
}

#[test]
fn turn_nbest_uses_allowed_mass_including_eos_and_excluding_wait() {
    let mut t = tok();
    t.suppress_tokens = vec![1, 2, 3, 4, 5];
    let search = WhisperSearch::new(&t, 16, false).unwrap();
    let logits = |_: &[i32]| Ok(vec![0., 10., 0., 0., 0., 0., 0., 0., 12.]);
    let paths = search.turn_nbest(8, 2, logits).unwrap();
    assert_eq!(paths.len(), 2);
    assert!(paths[0].tokens.is_empty());
    assert!((paths[0].raw_logprob + 2f64.ln()).abs() < 1e-6);
    assert!((paths[1].raw_logprob + 4f64.ln()).abs() < 1e-6);
    let out = search.decode(&[7], 1, 1, true, logits).unwrap();
    assert_eq!(out.token_ids, [0]);
    assert!(out.token_logprobs[0] < -12.);
    assert!(search
        .decode(&[7], 1, 2, true, |_| Ok(vec![f32::NAN; 9]))
        .is_err());
    assert!(search
        .decode(&[7], 1, 2, true, |_| Ok(vec![0.; 8]))
        .is_err());
}

#[test]
fn edit_distance_and_double_precision_penalty() {
    assert_eq!(word_edits(&["a", "b", "c"], &["a", "c"]), 1);
    assert_eq!(word_edits(&["a", "b", "c"], &["d", "e"]), 3);
    for n in 1..=128 {
        assert_eq!(
            search_policy::length_penalty(n),
            (n as f64).powf(0.2) as f32
        );
    }
}

#[test]
fn offline_begin_suppression_and_committed_prefix_budget() {
    let mut t = tok();
    t.wait_id = -1;
    t.suppress_tokens = vec![0];
    t.begin_suppress_tokens = vec![1, t.eos_id];
    let model = WhisperSearch::new(&t, 2, true).unwrap();
    let logits = |_: &[i32]| Ok(vec![20., 14., 4., -8., -8., -8., 19., 1., 15.]);
    for beam in [1, 3, 8, 16] {
        let out = model.decode(&[7], beam, 8, true, logits).unwrap();
        assert_eq!(out.token_ids, [2]);
        assert_eq!(out.stop, Some(StopReason::Eos));
        assert_eq!(out.mean_logprob, out.token_logprobs[0]);
        let out = model.decode(&[7, 2], beam, 8, true, logits).unwrap();
        assert_eq!(out.token_ids, [2]);
        assert_eq!(out.token_logprobs, [0.]);
        assert_eq!(out.mean_logprob, -1e30);
        assert_eq!(out.stop, Some(StopReason::Eos));
    }
    assert!(model.score_forced_tail(&[7], &[2], logits).is_err());
    let t = tok();
    let live = WhisperSearch::new(&t, 2, false).unwrap();
    let out = live
        .decode(&[7, 4], 3, 8, false, |_| unreachable!())
        .unwrap();
    assert_eq!(out.stop, Some(StopReason::Budget));
    assert_eq!(out.token_ids, [4]);
    assert!(live.decode(&[4], 1, 1, true, logits).is_err());
    assert!(live.decode(&[7], 17, 1, true, logits).is_err());
}

#[test]
fn edit_distance_exhaustive_short_repetitions() {
    fn slow(a: &[u8], b: &[u8]) -> usize {
        if a.is_empty() || b.is_empty() {
            return a.len() + b.len();
        }
        let replace = slow(&a[1..], &b[1..]) + usize::from(a[0] != b[0]);
        replace.min(1 + slow(&a[1..], b)).min(1 + slow(a, &b[1..]))
    }
    let words: Vec<Vec<_>> = (1..64u32)
        .map(|mask| (0..mask.ilog2()).map(|i| ((mask >> i) & 1) as u8).collect())
        .collect();
    for a in &words {
        for b in &words {
            assert_eq!(word_edits(a, b), slow(a, b));
        }
    }
}

/// Golden outputs from the C++ Decoder::search and Decoder::score_tail using
/// the same four-valued logit rows. The many tied logits expose heap order,
/// stable ancestry sorting, the 32-lane sum and both probability normalizers.
#[test]
fn tied_cpp_search_matches_heap_order_and_terminal_scores() {
    let t = WhisperTokenizer {
        prefix_tokens: vec![64, 65],
        suppress_tokens: vec![1, 5, 20],
        begin_suppress_tokens: vec![0, 6, 9, 63],
        eos_id: 63,
        wait_id: 66,
        bytes: vec![vec![b'a']; 67],
        cleanup: false,
    };
    let row = |ids: &[i32]| {
        let next = |state: u32| state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let mut state = ids
            .iter()
            .fold(16, |state, &id| next(state).wrapping_add(id as u32));
        Ok((0..67)
            .map(|_| {
                state = next(state);
                ((state >> 16) & 3) as f32
            })
            .collect())
    };
    let search = WhisperSearch::new(&t, 16, false).unwrap();
    for (beam, id) in [(3, 11), (8, 28), (16, 28)] {
        let live = search
            .decode(&t.prefix_tokens, beam, 17, false, row)
            .unwrap();
        assert_eq!(live.stop, Some(StopReason::Wait));
        assert!(live.token_ids.is_empty());
        let closed = search
            .decode(&t.prefix_tokens, beam, 17, true, row)
            .unwrap();
        assert_eq!(closed.stop, Some(StopReason::Eos));
        assert_eq!(closed.token_ids, [id]);
        assert!((closed.mean_logprob + 3.22655).abs() < 2e-6);
    }
    let paths = search.turn_nbest(8, 17, row).unwrap();
    let top: Vec<_> = paths.iter().map(|p| p.tokens.as_slice()).collect();
    let expected: [&[i32]; 8] = [&[28], &[11], &[], &[18], &[15], &[14], &[28, 47], &[28, 46]];
    assert_eq!(top, expected);
    assert!((paths[0].raw_logprob + 6.071948051452637).abs() < 2e-6);
    assert!((paths[7].raw_logprob + 9.354980230331421).abs() < 2e-6);
    let score = search
        .score_forced_tail(&t.prefix_tokens, &[10, 4, 13], row)
        .unwrap();
    assert!((score + 5.4997053).abs() < 2e-6);
}
