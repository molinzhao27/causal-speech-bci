//! Validation-only, self-contained replay through both public session APIs.
use bci_vulkan::*;
use Qwen35Format::{RawLower, SentPeriod, SpokenPrompt};
#[path = "support/qwen.rs"]
mod qwen;
mod support;

fn words<const N: usize>(texts: [&str; N]) -> [String; N] {
    texts.map(String::from)
}

/// Exercise complete exported packs (including multi-GiB validation stubs)
/// without requiring the long-running conversation replay for each one.
#[test]
fn packed_qwen_geometry_and_fresh_prefix_scores() -> Result<()> {
    enable_validation();
    let tiny = qwen::build(2);
    let mut paths = vec![tiny.0.clone()];
    if let Some(packs) = std::env::var_os("BCI_VULKAN_GEOMETRY_PACKS") {
        paths.extend(std::env::split_paths(&packs));
    }
    for path in paths {
        let mut model =
            VulkanQwen35Backend::open(&PackSource::from_dir(path), &RuntimeConfig::default())?;
        // The sparse full-width validation exports populate vocabulary
        // rows 0..8 and the last page. These unmerged ASCII byte pairs
        // hit populated rows on both sides of the cached boundary.
        let (texts, prefix) = if model.manifest().num_layers == 32 {
            (
                words(["!#%$!", "!#%$&", "!#%$!"]),
                words(["!#%", "next"]).to_vec(),
            )
        } else {
            (
                words(["we can go", "we can stay", "we can go"]),
                words(["we", "can", "go"]).to_vec(),
            )
        };
        let trie = model.score_candidates(&texts, SentPeriod, false)?;
        let terms = model.token_scores().to_vec();
        assert_eq!(trie[0], trie[2]);
        assert!((trie[0] - trie[1]).abs() > 1e-5, "uniform score control");
        let flat = model.score_candidates(&texts, SentPeriod, true)?;
        let mut session = model.create_incremental_session()?.unwrap();
        let mut times = vec![];
        let mut max_error = 0_f64;
        let repeats = if std::env::var_os("BCI_VULKAN_BENCH").is_some() {
            13
        } else {
            1
        };
        for i in 0..repeats {
            session.reset_turn();
            session.prefill_prefix(&prefix, SentPeriod)?;
            let run = session.score_incremental(&texts, SentPeriod, true, None)?;
            assert!(!run.memo_hit && !run.rolled_back && run.cache_hit_tokens > 2 && run.nodes > 0);
            assert_eq!(run.tokens.len(), terms.len());
            for j in 0..terms.len() {
                assert_eq!(run.tokens[j].len(), terms[j].len());
                assert_eq!(model.token_scores()[j].len(), terms[j].len());
                max_error = max_error
                    .max((flat[j] - trie[j]).abs())
                    .max((run.scores[j] - trie[j]).abs());
                for (k, &expected) in terms[j].iter().enumerate() {
                    max_error = max_error
                        .max((model.token_scores()[j][k] - expected).abs())
                        .max((f64::from(run.tokens[j][k]) - expected).abs());
                }
            }
            assert!(
                max_error <= 1e-4,
                "maximum trie, flat and cached score error {max_error}"
            );
            if i >= 2 || repeats == 1 {
                times.push(run.gpu_ms);
            }
        }
        times.sort_by(f64::total_cmp);
        let m = model.manifest();
        eprintln!("{} {} layers, {} bytes, trie/flat/incremental max error {max_error}, token bits {:x?}, cached GPU p50 {:.4} ms (n={})",
            m.model_name, m.num_layers, m.weight_bytes,
            terms.iter().flatten().map(|&x| (x as f32).to_bits()).collect::<Vec<_>>(), times[times.len()/2],times.len());
        if m.num_layers != 32 && repeats == 1 {
            // With the production BPE the question mark and closing
            // quote can be one target. Score it explicitly as a control.
            for (format, suffix) in [(SentPeriod, "?"), (SpokenPrompt, "?\"")] {
                session.set_conversation_context(&words(["where", "i know"]), format)?;
                let questions = texts.each_ref().map(|text| format!("{text}{suffix}"));
                let period = session.score_incremental(&texts, format, true, None)?;
                let question = session.score_incremental(&questions, format, false, None)?;
                let best =
                    session.score_incremental_with_punct(&texts, format, true, true, None)?;
                assert!(best.nodes <= period.nodes + 2 && best.cache_hit_tokens > 2);
                for i in 0..texts.len() {
                    let winner = if period.scores[i] >= question.scores[i] {
                        &period
                    } else {
                        &question
                    };
                    assert_eq!(best.tokens[i], winner.tokens[i]);
                    assert_eq!(best.scores[i], winner.scores[i]);
                }
            }
        }
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

fn check_stateless(
    model: &mut VulkanQwen35Backend,
    texts: &[String],
    format: Qwen35Format,
    run: &Qwen35IncrementalRun,
) -> Result<()> {
    let expected = model.score_candidates(texts, format, false)?;
    assert_eq!(expected.len(), run.scores.len());
    assert_eq!(model.token_scores().len(), run.tokens.len());
    for (row, (tokens, reference)) in run.tokens.iter().zip(model.token_scores()).enumerate() {
        assert_eq!(tokens.len(), reference.len());
        for (col, (&term, &want)) in tokens.iter().zip(reference).enumerate() {
            assert_eq!(f64::from(term), want, "candidate {row} token {col}");
        }
    }
    assert_eq!(run.scores, expected);
    Ok(())
}

#[test]
fn conditioned_punctuation_matches_manual_context_and_suffix_paths() -> Result<()> {
    enable_validation();
    let pack = qwen::build(2);
    let mut model = VulkanQwen35Backend::open(&pack.source(), &RuntimeConfig::default())?;
    let mut session = model.create_incremental_session()?.unwrap();
    let turns = words(["i came", "where"]);
    let texts = words([
        "i can go",
        "i can stay",
        "i can go",
        "i can",
        "i can wait",
        "i can see",
    ]);
    let bodies = [
        "I can go",
        "I can stay",
        "I can go",
        "I can",
        "I can wait",
        "I can see",
    ];
    let mut choices = [0; 2];
    for (format, prefix, endings) in [
        (SentPeriod, "\nI came.\nWhere.\n", [".", "?"]),
        (
            SpokenPrompt,
            "The person said: \"I came.\"\nThe person said: \"Where.\"\nThe person said: \"",
            [".\"", "?\""],
        ),
    ] {
        // The fixture is byte-only. Score a manually formatted conversation
        // as one raw, uncached text, then remove the conditioning terms.
        let raw = endings
            .iter()
            .flat_map(|ending| {
                bodies
                    .iter()
                    .map(move |body| format!("{prefix}{body}{ending}"))
            })
            .collect::<Vec<_>>();
        model.score_candidates(&raw, RawLower, true)?;
        let reference = model
            .token_scores()
            .iter()
            .map(|v| {
                v[prefix.len()..]
                    .iter()
                    .map(|&x| x as f32)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        session.set_conversation_context(&turns, format)?;
        let cached = (1 + prefix.len()) as u32;
        assert_eq!(session.cached_token_count(), cached);
        let period = session.score_incremental(&texts, format, true, None)?;
        assert_eq!(period.tokens, &reference[..texts.len()]);
        let paired = session.score_incremental_with_punct(&texts, format, true, true, None)?;
        assert!(!paired.memo_hit && !paired.rolled_back);
        assert_eq!(paired.cache_hit_tokens, cached);
        // One-token endings add only a target edge. In this byte tokenizer
        // the closing quote needs one additional node per unique body.
        let extra = if format == SpokenPrompt { 5 } else { 0 };
        assert_eq!(
            (paired.nodes, paired.rows),
            (period.nodes + extra, period.rows + extra)
        );
        for i in 0..texts.len() {
            let mut winning = i;
            let sum = |j: usize| reference[j].iter().copied().map(f64::from).sum::<f64>();
            if sum(i + texts.len()) > sum(i) {
                winning += texts.len();
            }
            choices[usize::from(winning != i)] += 1;
            assert_eq!(paired.tokens[i], reference[winning]);
            assert_eq!(paired.scores[i], sum(winning));
        }
        let again = session.score_incremental_with_punct(&texts, format, true, true, None)?;
        assert!(again.memo_hit && again.gpu_ms == 0.);
        assert_eq!(again.tokens, paired.tokens);
        let bare = session.score_incremental_with_punct(&texts, format, false, true, None)?;
        assert_eq!(
            bare.tokens,
            session
                .score_incremental(&texts, format, false, None)?
                .tokens
        );
        let advance = session.score_incremental_with_punct(
            &texts,
            format,
            true,
            true,
            Some(&words(["i", "can", "go"])),
        )?;
        assert_eq!(advance.tokens, paired.tokens);
        assert_eq!(advance.advanced_tokens, 5);
        let edit = session.score_incremental(&words(["else"]), format, true, None)?;
        assert!(edit.rolled_back);
        let rebuilt = session.score_incremental_with_punct(&texts, format, true, true, None)?;
        assert!(!rebuilt.memo_hit);
        assert_eq!(rebuilt.tokens, paired.tokens);
        session.reset_turn();
        let reset = session.score_incremental(&texts, format, true, None)?;
        check_stateless(&mut model, &texts, format, &reset)?;
        assert_ne!(reset.tokens, period.tokens);
    }
    assert!(
        choices.iter().all(|&n| n > 0),
        "period and question wins {choices:?}"
    );
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn history_is_bounded_by_the_longest_candidate_and_never_scored() -> Result<()> {
    enable_validation();
    let pack = qwen::build(2);
    let mut model = VulkanQwen35Backend::open(&pack.source(), &RuntimeConfig::default())?;
    let mut s = model.create_incremental_session()?.unwrap();
    let history = ["x".repeat(150), "tail".into()];
    s.set_conversation_context(&history, RawLower)?;
    assert_eq!(s.cached_token_count(), 129);
    let short = words(["a", "b"]);
    let full = s.score_incremental_with_punct(&short, RawLower, true, true, None)?;
    assert_eq!(full.cache_hit_tokens, 129);
    assert_eq!(full.tokens[0].len(), 1);
    let candidates = ["a".into(), "a".repeat(250)];
    let run = s.score_incremental(&candidates, RawLower, true, None)?;
    assert!(run.rolled_back);
    let raw = candidates.each_ref().map(|text| format!("\ntail\n{text}"));
    model.score_candidates(&raw, RawLower, false)?;
    for (terms, reference) in run.tokens.iter().zip(model.token_scores()) {
        assert_eq!(
            terms.iter().copied().map(f64::from).collect::<Vec<_>>(),
            &reference[6..]
        );
    }
    let original = s.score_incremental(&short, RawLower, true, None)?;
    assert!(original.rolled_back && !original.memo_hit);
    assert_eq!(original.tokens, full.tokens);
    s.prefill_prefix(&["z".repeat(255), "future".into()], RawLower)?;
    assert_eq!(s.cached_token_count(), 256);
    let longest = ["z".repeat(256)];
    let last = s.score_incremental(&longest, RawLower, true, None)?;
    assert_eq!(last.cache_hit_tokens, 256);
    check_stateless(&mut model, &longest, RawLower, &last)?;
    assert!(s
        .set_conversation_context(&words(["a", "b", "c"]), RawLower)
        .is_err());
    assert!(s
        .set_conversation_context(&["a".repeat(4097)], RawLower)
        .is_err());
    assert_eq!(s.cached_token_count(), 256);
    s.set_conversation_context(&words([" ", ""]), SentPeriod)?;
    assert_eq!(s.cached_token_count(), 0);
    let blank = s.score_incremental(&short, SentPeriod, true, None)?;
    check_stateless(&mut model, &short, SentPeriod, &blank)?;
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn memo_limit_preserves_committed_prefix() -> Result<()> {
    enable_validation();
    let pack = qwen::build(2);
    let mut model = VulkanQwen35Backend::open(&pack.source(), &RuntimeConfig::default())?;
    let mut s = model.create_incremental_session()?.unwrap();
    s.prefill_prefix(&words(["yes", "next"]), RawLower)?;
    let prefix = s.cached_token_count();
    assert!(prefix > 0);
    let mut score =
        |n, suffix| s.score_incremental(&vec![String::new(); n], RawLower, suffix, None);
    for n in 1..=64 {
        assert!(!score(n, false)?.memo_hit);
    }
    assert!(score(1, false)?.memo_hit);
    assert!(!score(1, true)?.memo_hit);
    assert!(score(1, true)?.memo_hit);
    assert!(!score(1, false)?.memo_hit);
    assert_eq!(s.cached_token_count(), prefix);
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn incremental_prefix_edits_boundary_scores_and_nonconsecutive_memo() -> Result<()> {
    enable_validation();
    let pack = qwen::build(2);
    let mut model = VulkanQwen35Backend::open(&pack.source(), &RuntimeConfig::default())?;
    let mut session = model.create_incremental_session()?.unwrap();
    let mut other = model.create_incremental_session()?.unwrap();
    let a = words(["go home now", "go home soon", "go home now", ""]);
    let b = words(["go home tonight", "go home later"]);
    let committed = words(["go", "home"]);
    session.prefill_prefix(&words(["unfinished"]), RawLower)?;
    assert_eq!(session.cached_token_count(), 1);
    let first = session.score_incremental(&a, RawLower, true, Some(&committed))?;
    assert_eq!((first.cache_hit_tokens, first.advanced_tokens), (1, 2));
    assert_eq!(first.scores[3], -50.);
    assert_eq!(first.tokens[0], first.tokens[2]);
    assert!(!first.memo_hit && !first.rolled_back);
    check_stateless(&mut model, &a, RawLower, &first)?;
    let second =
        session.score_incremental(&b, RawLower, true, Some(&words(["go", "home", "later"])))?;
    assert_eq!((second.cache_hit_tokens, second.advanced_tokens), (3, 5));
    assert_eq!(session.cached_token_count(), 8);
    check_stateless(&mut model, &b, RawLower, &second)?;
    let again = session.score_incremental(&a, RawLower, true, None)?;
    assert!(again.memo_hit && !again.rolled_back);
    assert_eq!((again.cache_hit_tokens, again.advanced_tokens), (8, 0));
    assert_eq!((again.nodes, again.rows, again.gpu_ms), (0, 0, 0.));
    assert_eq!(again.tokens, first.tokens);
    assert_eq!(again.scores, first.scores);
    let none = session.score_incremental(&words([""]), RawLower, true, None)?;
    assert_eq!(none.scores, [-50.]);
    assert_eq!(none.cache_hit_tokens, 0);
    assert_eq!(session.cached_token_count(), 8);
    let branches = words(["go homes", "go homex"]);
    let boundary = session.score_incremental(&branches, RawLower, true, None)?;
    assert_eq!(
        (boundary.nodes, boundary.rows, boundary.cache_hit_tokens),
        (0, 1, 8)
    );
    check_stateless(&mut model, &branches, RawLower, &boundary)?;
    let exact = words(["go home"]);
    let cached = session.score_incremental(&exact, RawLower, true, None)?;
    assert_eq!((cached.nodes, cached.rows, cached.gpu_ms), (0, 0, 0.));
    check_stateless(&mut model, &exact, RawLower, &cached)?;
    assert_eq!(other.cached_token_count(), 0);
    let edited = words(["go here now"]);
    let edit =
        session.score_incremental(&edited, RawLower, true, Some(&words(["go", "here", "now"])))?;
    assert!(edit.rolled_back && !edit.memo_hit);
    assert_eq!((edit.cache_hit_tokens, edit.advanced_tokens), (0, 8));
    check_stateless(&mut model, &edited, RawLower, &edit)?;
    for (format, suffix, prompt) in [(SpokenPrompt, 2, 19), (SentPeriod, 1, 2)] {
        let changed = session.score_incremental(&a, format, true, Some(&committed))?;
        // The empty candidate still scores the suffix, so only the shared
        // format prompt (including BOS) can be committed.
        assert!(changed.rolled_back);
        assert_eq!(changed.advanced_tokens, prompt);
        assert_eq!(changed.cache_hit_tokens, 0);
        check_stateless(&mut model, &a, format, &changed)?;
        let bare = session.score_incremental(&a, format, false, None)?;
        assert!(!bare.memo_hit && !bare.rolled_back);
        assert_eq!(bare.scores[3], -50.);
        for (path, full) in bare.tokens.iter().zip(&changed.tokens) {
            assert_eq!(path, &full[..full.len() - suffix]);
        }
    }
    session.reset_turn();
    let mismatch = session.score_incremental(
        &words(["toy"]),
        RawLower,
        true,
        Some(&words(["top", "word"])),
    )?;
    assert!(!mismatch.rolled_back && mismatch.advanced_tokens == 0);
    assert_eq!(session.cached_token_count(), 0);
    let cold = session.score_incremental(&a, RawLower, true, None)?;
    let upgraded = session.score_incremental(&a, RawLower, true, Some(&committed))?;
    assert!(!cold.memo_hit && !upgraded.memo_hit);
    assert_eq!(upgraded.advanced_tokens, 3);
    assert_eq!(upgraded.scores, cold.scores);

    // Both sessions keep independent device state after dropping the factory.
    other.prefill_prefix(&words(["go", "home", "later"]), RawLower)?;
    drop(model);
    let other_run = other.score_incremental(&a, RawLower, true, None)?;
    assert_eq!(other_run.cache_hit_tokens, 8);
    assert_eq!(other_run.tokens, first.tokens);
    assert_eq!(session.cached_token_count(), 3);
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn incremental_gqa_and_deltanet_grow_to_last_rope_position() -> Result<()> {
    enable_validation();
    let pack = qwen::build(1);
    let mut model = VulkanQwen35Backend::open(&pack.source(), &RuntimeConfig::default())?;
    let mut session = model.create_incremental_session()?.unwrap();
    for length in [16, 17, 32, 63, 64, 65, 129, 193, 256] {
        let word = "a".repeat(length - 1);
        session.prefill_prefix(&words([&word, "next"]), RawLower)?;
        assert_eq!(session.cached_token_count(), length as u32);
        let mut candidates = [format!("{word}x"), format!("{word}y")];
        if length < 256 {
            candidates[0].push('z');
        }
        let run = session.score_incremental(&candidates, RawLower, true, None)?;
        assert_eq!(run.cache_hit_tokens, length as u32);
        assert!(run.rows > 0 && !run.rolled_back);
        check_stateless(&mut model, &candidates, RawLower, &run)?;
    }
    assert!(session
        .prefill_prefix(&["a".repeat(256), "next".into()], RawLower)
        .is_err());
    for invalid in [
        vec!["x".repeat(257)],
        vec!["x".repeat(4097)],
        vec!["x".into(); 65],
    ] {
        assert!(session
            .score_incremental(&invalid, RawLower, true, None)
            .is_err());
    }
    assert_eq!(session.cached_token_count(), 256);
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn live_beam_three_capture_is_opt_in_and_clears_on_reset() -> Result<()> {
    enable_validation();
    let pack = support::speech(2);
    let mut engine = open_sirloin(&pack.source(), &RuntimeConfig::default())?;
    engine.reset(8)?;
    for chunk in support::spikes(32).chunks(16 * 128) {
        engine.encode_chunk(chunk, 16, false)?;
    }
    let prompt = [27, 28, 3, 4];
    let original = engine.decode_live(&prompt, 3, 8, false)?;
    assert!(engine.last_live_candidates().is_empty());
    engine.set_capture_live_nbest(true);
    let captured = engine.decode_live(&prompt, 3, 8, false)?;
    assert_eq!(captured.token_ids, original.token_ids);
    assert_eq!(captured.token_logprobs, original.token_logprobs);
    assert_eq!(captured.stop, original.stop);
    let candidates = engine.last_live_candidates();
    assert_eq!(candidates.len(), 3);
    for candidate in candidates {
        let path = &candidate.hypothesis;
        assert_eq!(&path.token_ids[..2], &prompt[2..]);
        assert_eq!(&path.token_logprobs[..2], &[0., 0.]);
        assert!(path.text.starts_with("de"));
        assert!(matches!(
            path.stop,
            Some(StopReason::Wait | StopReason::Eos)
        ));
        let lp = engine.score_forced_tail(&prompt, &path.token_ids[2..])?;
        if path.stop == Some(StopReason::Wait) {
            let sum = f64::from(lp) * (path.token_ids.len() - 1) as f64;
            assert!((sum - candidate.acoustic_tail_sum).abs() < 0.001);
        }
    }
    engine.decode_live(&prompt, 1, 3, false)?;
    assert!(engine.last_live_candidates().is_empty());
    engine.decode_live(&prompt, 3, 8, true)?;
    assert!(!engine.last_live_candidates().is_empty());
    engine.decode_live(&prompt, 3, 0, true)?;
    assert!(engine.last_live_candidates().is_empty());
    engine.decode_live(&prompt, 3, 8, false)?;
    engine.set_capture_live_nbest(false);
    assert!(engine.last_live_candidates().is_empty());
    engine.set_capture_live_nbest(true);
    engine.decode_live(&prompt, 3, 8, true)?;
    engine.reset(8)?;
    assert!(engine.last_live_candidates().is_empty());
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

fn check_cached_batch(
    model: &mut VulkanQwen35Backend,
    session: &mut dyn Qwen35IncrementalSession,
    texts: &[String],
) -> Result<()> {
    let prefix = session.cached_token_count();
    let run = session.score_incremental(texts, SpokenPrompt, true, None)?;
    assert_eq!(run.cache_hit_tokens, prefix);
    assert!(!run.rolled_back && !run.memo_hit);
    check_stateless(model, texts, SpokenPrompt, &run)?;
    let memo = session.score_incremental(texts, SpokenPrompt, true, None)?;
    assert_eq!((memo.nodes, memo.rows, memo.gpu_ms), (0, 0, 0.));
    assert!(memo.memo_hit);
    assert_eq!(memo.scores, run.scores);
    assert_eq!(memo.tokens, run.tokens);
    Ok(())
}

#[test]
fn changing_spoken_tails_on_mixed_bit_and_optional_deployment_packs() -> Result<()> {
    enable_validation();
    let tiny = qwen::build(2);
    let mut paths = vec![tiny.0.clone()];
    if let Some(packs) = std::env::var_os("BCI_VULKAN_QWEN_PACKS") {
        paths.extend(std::env::split_paths(&packs));
    }
    let corpus = std::env::var_os("BCI_VULKAN_QWEN_CORPUS").map(|path| {
        let data: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(data["split"], "val");
        assert_eq!(data["format"], "spokenPrompt");
        let texts: Vec<String> = serde_json::from_value(data["candidates"].clone()).unwrap();
        assert!(!texts.is_empty());
        texts
    });
    for path in paths {
        let mut model =
            VulkanQwen35Backend::open(&PackSource::from_dir(&path), &RuntimeConfig::default())?;
        let mut session = model.create_incremental_session()?.unwrap();
        let mut batches = 0;
        if let Some(texts) = &corpus {
            session.prefill_prefix(&[], SpokenPrompt)?;
            check_cached_batch(&mut model, &mut *session, texts)?;
            batches += 1;
            session.reset_turn();
        }
        session.prefill_prefix(
            &words(["i", "would", "like", "some", "water", "please"]),
            SpokenPrompt,
        )?;
        let texts = words([
            "i would like some water please",
            "i would like some water now",
            "i would like some water cold",
        ]);
        check_cached_batch(&mut model, &mut *session, &texts)?;
        batches += 1;
        session.reset_turn();

        let phrase = "when you go to the store please remember to pick up some fresh vegetables and a carton of milk and then come back home";
        let mut stream = phrase.split_whitespace().map(String::from).cycle();
        let mut completed = vec![];
        for n in [
            2, 3, 5, 9, 13, 17, 23, 30, 46, 51, 64, 72, 82, 103, 127, 161, 198, 225, 243,
        ] {
            if model.manifest().hidden == 64 && n > 30 {
                // The byte-only fixture uses one token per byte.
                break;
            }
            completed.extend(stream.by_ref().take(n - completed.len()));
            let body = completed.join(" ");
            completed.push("now".into());
            session.prefill_prefix(&completed, SpokenPrompt)?;
            completed.pop();
            let texts =
                ["please remember", "this afternoon", "now"].map(|tail| format!("{body} {tail}"));
            check_cached_batch(&mut model, &mut *session, &texts)?;
            batches += 1;
        }
        let positions = session.cached_token_count();
        if model.manifest().hidden > 64 {
            assert!(positions > 192);
        }
        eprintln!(
            "{}: {batches} exact fresh and memoized batches through {positions} tokens",
            path.display()
        );
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}
