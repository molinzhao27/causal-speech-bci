//! Opt in with BCI_OLMO2_INPUTS pointing at the local Apple .inputs directory.
//! Read only the frozen validation batches. Never fetch or export model data.
use bci_types::{BackendKind, PackSource, Qwen35Backend, Qwen35Format::SentPeriod, RuntimeConfig};
use serde_json::Value;
use std::{fs, path::PathBuf};

#[test]
fn olmo2_linear_validation_packs() {
    let Some(root) = std::env::var_os("BCI_OLMO2_INPUTS").map(PathBuf::from) else {
        return;
    };
    let read = |file: &str| fs::read_to_string(root.join("olmo-verify").join(file)).unwrap();
    let bench = read("v32bench.jsonl");
    let ids = read("ids.jsonl");
    let ids: Vec<_> = ids.lines().skip(1211).collect();
    assert_eq!(ids.len(), 713);
    let mut cases = Vec::new();
    for (i, line) in bench.lines().enumerate() {
        let texts: Vec<String> = serde_json::from_str(line).unwrap();
        let expected: Value = serde_json::from_str(ids[i * 712 / 50]).unwrap();
        for (j, text) in texts.into_iter().enumerate() {
            let tokens: Vec<u32> = serde_json::from_value(expected["ids"][j].clone()).unwrap();
            cases.push((text, tokens));
        }
    }
    assert_eq!(cases.len(), 816);
    for precision in ["W8", "W4E8"] {
        let source = PackSource::from_dir(root.join(format!("OLMo2-1B-{precision}-linear")));
        let mut meta: Value = serde_json::from_slice(
            &fs::read(
                source
                    .directory_path
                    .as_ref()
                    .unwrap()
                    .join(bci_core::olmo2::MANIFEST),
            )
            .unwrap(),
        )
        .unwrap();
        assert!(bci_core::olmo2::manifest(&meta).is_ok());
        for key in [
            "schema",
            "layout",
            "split",
            "postNorm",
            "numKeyValueHeads",
            "weightBytes",
        ] {
            let saved = meta[key].take();
            assert!(bci_core::olmo2::manifest(&meta).is_err());
            meta[key] = saved;
        }
        meta["tensors"]["1.in"]["offset"] = 0.into();
        assert!(bci_core::olmo2::manifest(&meta).is_err());
        for backend in [BackendKind::Cpu, BackendKind::Vulkan] {
            let cfg = RuntimeConfig {
                backend,
                ..Default::default()
            };
            macro_rules! check {
                ($model:expr) => {{
                    let mut lm = $model.unwrap();
                    assert!(lm.manifest().is_olmo2());
                    for (text, ids) in &cases {
                        assert_eq!(&lm.token_ids(text, SentPeriod, true), ids);
                        assert_eq!(lm.token_ids(text, SentPeriod, false), ids[..ids.len() - 1]);
                    }
                    assert_eq!(lm.token_ids(" ", SentPeriod, true), [100257]);
                    assert_ne!(
                        lm.token_ids("é", SentPeriod, false),
                        lm.token_ids("e\u{301}", SentPeriod, false)
                    );
                    assert_eq!(
                        lm.token_ids("|||EMAIL_ADDRESS|||", SentPeriod, false),
                        [100257, 100262]
                    );
                    let mut session = lm.create_incremental_session().unwrap().unwrap();
                    let words = ["can".into(), "i".into(), "go".into()];
                    session.prefill_prefix(&words, SentPeriod).unwrap();
                    let batch = [
                        "can i".into(),
                        "can i go".into(),
                        "can i go".into(),
                        "".into(),
                    ];
                    let hit = session
                        .score_incremental(&batch, SentPeriod, false, None)
                        .unwrap();
                    assert_eq!(hit.cache_hit_tokens, 3);
                    assert_eq!(hit.nodes, 0);
                    assert_eq!(hit.scores[1], hit.scores[2]);
                    assert_eq!(hit.scores[3], -50.);
                    assert!(
                        session
                            .score_incremental(&batch, SentPeriod, false, None)
                            .unwrap()
                            .memo_hit
                    );
                    let baseline = lm.score_candidates(&batch, SentPeriod, true).unwrap();
                    let end = session
                        .score_incremental(&batch, SentPeriod, true, None)
                        .unwrap();
                    assert_eq!(baseline, end.scores);
                    assert!(
                        session
                            .score_incremental(&["different".into()], SentPeriod, false, None)
                            .unwrap()
                            .rolled_back
                    );
                    session.reset_turn();
                    assert_eq!(session.cached_token_count(), 0);

                    // Commit through a 64-position reallocation while scoring
                    // a fork, then read both sides of the old buffer boundary.
                    let words = vec!["go".to_owned(); 68];
                    session.prefill_prefix(&words[..60], SentPeriod).unwrap();
                    let prefix = words.join(" ");
                    let paths = [format!("{prefix} now"), format!("{prefix} later")];
                    let advancing = session
                        .score_incremental(&paths, SentPeriod, false, Some(&words))
                        .unwrap();
                    assert_eq!(advancing.cache_hit_tokens, 60);
                    assert_eq!(advancing.advanced_tokens, 8);
                    let cached = session
                        .score_incremental(&paths, SentPeriod, true, None)
                        .unwrap();
                    assert_eq!(cached.cache_hit_tokens, 68);
                    let flat = lm.score_candidates(&paths, SentPeriod, true).unwrap();
                    assert_eq!(cached.scores, flat);
                    for (i, row) in lm.token_scores().iter().enumerate() {
                        let values: Vec<_> = row.iter().map(|&x| x as f32).collect();
                        assert_eq!(cached.tokens[i], values);
                        assert_eq!(advancing.tokens[i], values[..values.len() - 1]);
                    }
                }};
            }
            match backend {
                BackendKind::Cpu => check!(bci_cpu::CpuQwen35Backend::new(&source, &cfg)),
                BackendKind::Vulkan => check!(bci_vulkan::VulkanQwen35Backend::open(&source, &cfg)),
            }
        }
    }
}
