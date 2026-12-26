//! Public API coverage independent of the optional reference export tree.
use bci_vulkan::*;
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{Seek, SeekFrom},
    os::unix::io::AsRawFd,
};
#[path = "support/qwen.rs"]
mod qwen;
mod support;

fn modes() -> [RuntimeConfig; 3] {
    std::array::from_fn(|i| RuntimeConfig {
        force_virtual_subgroup16: i == 1,
        force_split_lane: i == 2,
        reuse_frontend: true,
        revision_draft: true,
        ..Default::default()
    })
}
#[test]
fn public_probe_and_per_engine_cache_headers() -> Result<()> {
    enable_validation();
    let caps = probe_vulkan_capabilities()?;
    assert_eq!(caps.kind, Some(BackendKind::Vulkan));
    assert!(!caps.has_coopmat && !caps.device_name.is_empty());
    assert!(caps.subgroup_size > 0 && caps.max_storage_buffer_range > 0);
    let pack = support::speech(2);
    let cfg = RuntimeConfig {
        pipeline_cache_path: Some(pack.0.join("shared.cache")),
        ..Default::default()
    };
    // Android may kill a background process without running destructors.
    // Check the persisted cache while each prewarmed model is still live.
    let live = open_sirloin(&pack.source(), &cfg)?;
    let offline = open_fettuccine(&support::speech(0).source(), &cfg)?;
    let lm = open_qwen35(&qwen::build(2).source(), &cfg)?;
    for name in ["sirloin", "fettuccine", "qwen35"] {
        let bytes = fs::read(pack.0.join(format!("shared.cache.{name}")))?;
        assert_eq!(&bytes[..8], b"BCIVK001");
        assert_eq!(
            u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
            (bytes.len() - 80) as u64
        );
        assert_eq!(
            &bytes[16..80],
            format!("{:x}", Sha256::digest(&bytes[80..])).as_bytes()
        );
    }
    drop((live, offline, lm));
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn both_causal_schemas_public_stream_and_revision() -> Result<()> {
    enable_validation();
    let data = support::spikes(39);
    let prompt = [27, 28];
    let mut baseline = HashMap::new();
    for version in [1, 2] {
        let pack = support::speech(version);
        for cfg in modes() {
            let mut e = open_sirloin(&pack.source(), &cfg)?;
            assert_eq!(e.manifest().metal_version, version);
            assert_eq!(e.manifest().fp32_preprocess, version == 2);
            assert!(e.encode_chunk(&data[..128], 1, false).is_err());
            e.reset(8)?;
            assert!(e.set_day_affine_override(&[1.], &[]).is_err());
            assert!(e.encode_chunk(&[f32::NAN; 128], 1, false).is_err());
            for x in data.chunks(16 * 128) {
                let bins = x.len() / 128;
                let ctc = e.encode_chunk(x, bins as u32, false)?;
                assert_eq!(ctc.ctc_blank_prob_fp16.len(), bins);
                for (&blank, &nonblank) in ctc
                    .ctc_blank_prob_fp16
                    .iter()
                    .zip(&ctc.ctc_nonblank_prob_fp32)
                {
                    assert!((1. - blank - nonblank).abs() < 0.0003);
                }
            }
            assert!(e.encode_chunk(&data[..128], 1, true).is_err());
            let probe = e.probe_forced(&prompt, false)?;
            assert_eq!(probe.encoder_hidden.len(), 7 * 64);
            let decoded = e.decode_live(&prompt, 1, 18, true)?;
            assert_eq!(decoded.token_ids, vec![4; 18]);
            assert_eq!(decoded.text, "e".repeat(18));
            assert_eq!(decoded.stop, Some(StopReason::Budget));
            let initial = (probe.logits.clone(), decoded.token_logprobs.clone());
            assert_eq!(
                &initial,
                baseline.entry(version).or_insert_with(|| initial.clone())
            );
            let tail = e.score_forced_tail(&prompt, &decoded.token_ids)?;
            assert!(tail.is_finite() && tail < 0.);
            assert_eq!(e.turn_nbest(8, 4)?.len(), 8);
            assert_eq!(e.turn_nbest(16, 4)?.len(), 16);
            let revision = e.revise_turn(&data, 39, 8, 1, 18, &[]);
            if version == 1 {
                assert!(revision.is_err());
            } else {
                let raw = revision?;
                let hidden = e.probe_forced(&prompt, true)?;
                assert_eq!(hidden.encoder_hidden.len(), 43 * 64);
                let saved = e.revise_turn(&[], 39, 8, 1, 18, &decoded.token_ids)?;
                assert_eq!(saved.token_ids, raw.token_ids);
                assert_eq!(saved.token_logprobs, raw.token_logprobs);
                assert_eq!(
                    hidden.encoder_hidden,
                    e.probe_forced(&prompt, true)?.encoder_hidden
                );
                assert!(e.revise_turn(&[], 39, 3, 1, 8, &[]).is_err());
            }
            e.prepare_ilme_background()?;
            // Four disjoint 40-token paths exceed one teacher group.
            let paths = (4..8).map(|token| vec![token; 40]).collect::<Vec<_>>();
            let shared = e.ilme_background_logprobs(&paths)?;
            for (i, path) in paths.iter().enumerate() {
                let single = e.ilme_background_logprobs(std::slice::from_ref(path))?;
                assert!((shared[i] - single[0]).abs() <= 1e-5);
            }
            assert!(e.ilme_background_logprobs(&[vec![1]]).is_err());
            assert_eq!(probe.logits, e.probe_forced(&prompt, false)?.logits);
            e.discard_turn()?;
            assert!(e.decode_live(&prompt, 1, 4, false).is_err());
        }
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn offline_masking_day_binding_and_hot_swap() -> Result<()> {
    enable_validation();
    let pack = support::speech(0);
    let data = support::spikes(1501);
    let mut baseline = None;
    for cfg in modes() {
        let mut e = open_fettuccine(&pack.source(), &cfg)?;
        assert!(e.decode_trial(&data, 1501, 3, 4, 1).is_err());
        assert!(e.probe_trial(&data, 1501, 3, &[27, 28]).is_err());
        let first = e.probe_trial(&data, 1501, 8, &[27, 28])?;
        assert_eq!(first.encoder_hidden.len(), 1500 * 64);
        assert_eq!(
            &first.logits,
            baseline.get_or_insert_with(|| first.logits.clone())
        );
        let mut identity = vec![0.; 128 * 128];
        for i in 0..128 {
            identity[i * 129] = 1.;
        }
        for kind in [
            FettuccinePreAdapterKind::BlockDiagonal128,
            FettuccinePreAdapterKind::Dense,
        ] {
            e.set_pre_adapter(kind, &identity, &[0.; 128], &[1.; 128])?;
            assert_eq!(
                e.probe_trial(&data, 1501, 8, &[27, 28])?.encoder_hidden,
                first.encoder_hidden
            );
            e.set_pre_adapter(kind, &identity, &[0.; 128], &[0.; 128])?;
            assert_ne!(
                e.probe_trial(&data, 1501, 8, &[27, 28])?.encoder_hidden,
                first.encoder_hidden
            );
        }
        e.clear_pre_adapter()?;
        let greedy = e.decode_trial(&data, 1501, 8, 0, 1)?;
        assert_eq!(greedy.token_ids, vec![4; 96]);
        let beam = e.decode_trial(&data, 1501, 8, 8, 3)?;
        assert_eq!(beam.token_ids, vec![4; 8]);
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn qwen_mixed_bit_layouts_with_shared_and_flat_paths() -> Result<()> {
    enable_validation();
    let mut baseline = HashMap::new();
    for schema in [1, 2] {
        let pack = qwen::build(schema);
        for cfg in modes() {
            let mut e = open_qwen35(&pack.source(), &cfg)?;
            assert_eq!(e.manifest().schema, schema);
            let candidates = [
                "",
                "we",
                "we are",
                "we go",
                "we",
                "i spoke",
                "i spoke!",
                "go é",
                "go e\u{301}",
            ]
            .map(String::from);
            for format in [
                Qwen35Format::RawLower,
                Qwen35Format::SentPeriod,
                Qwen35Format::SpokenPrompt,
            ] {
                let trie = e.score_candidates(&candidates, format, false)?;
                let flat = e.score_candidates(&candidates, format, true)?;
                assert_eq!(trie.len(), candidates.len());
                assert_eq!(trie[1], trie[4]);
                assert_eq!(trie[7], trie[8]);
                assert_ne!(trie[1], trie[2]);
                if format == Qwen35Format::RawLower {
                    assert_eq!(trie[0], -50.);
                }
                assert!(trie
                    .iter()
                    .zip(&flat)
                    .all(|(a, b)| a.is_finite() && *a < 0. && (a - b).abs() <= 1e-5));
                assert_eq!(
                    &trie,
                    baseline.entry(format).or_insert_with(|| trie.clone())
                );
            }
            assert_eq!(
                e.score_candidates(&[String::new()], Qwen35Format::RawLower, false)?,
                [-50.]
            );
            assert!(e
                .score_candidates(&["a".repeat(257)], Qwen35Format::RawLower, false)
                .is_err());
        }
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn incompatible_qwen_head_counts_and_projection_shapes_fail_before_upload() -> Result<()> {
    enable_validation();
    let pack = qwen::build(2);
    let path = pack.0.join("qwen35_manifest.json");
    let original: serde_json::Value = serde_json::from_slice(&fs::read(&path)?).unwrap();
    for (pointer, value) in [
        ("/linearNumKeyHeads", serde_json::json!(32)),
        ("/linearNumValueHeads", serde_json::json!(32)),
        ("/numAttentionHeads", serde_json::json!(16)),
        ("/numKeyValueHeads", serde_json::json!(4)),
        ("/headDim", serde_json::json!(128)),
        ("/tieWordEmbeddings", serde_json::json!(false)),
        ("/tensors/0.conv/cols", serde_json::json!(8192)),
        ("/tensors/0.in/rows", serde_json::json!(12288)),
        ("/tensors/1.out/cols", serde_json::json!(4096)),
        ("/tensors/lm_head", original["tensors"]["vocab"].clone()),
    ] {
        let mut bad = original.clone();
        let (parent, name) = pointer.rsplit_once('/').unwrap();
        bad.pointer_mut(parent).unwrap()[name] = value;
        fs::write(&path, bad.to_string())?;
        assert!(
            matches!(
                open_qwen35(&pack.source(), &RuntimeConfig::default()),
                Err(BciError::PackValidation(_))
            ),
            "{pointer}"
        );
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn borrowed_fds_are_positional_and_invalid_packs_fail_closed() -> Result<()> {
    enable_validation();
    let pack = support::speech(2);
    let mut source = PackSource::default();
    let mut files = vec![];
    for path in fs::read_dir(&pack.0)? {
        let path = path?;
        let mut file = File::open(path.path())?;
        file.seek(SeekFrom::Start(13))?;
        source
            .file_fds
            .insert(path.file_name().into_string().unwrap(), file.as_raw_fd());
        files.push(file);
    }
    let cfg = RuntimeConfig::default();
    drop(open_sirloin(&source, &cfg)?);
    for mut f in files {
        assert_eq!(f.stream_position()?, 13);
    }
    let path = pack.0.join("bundle_manifest.json");
    let original = fs::read_to_string(&path)?;
    for modified in [
        original.replacen("\"val\"", "\"invalid\"", 1),
        original.replacen('{', "{\"split\":\"val\",", 1),
    ] {
        fs::write(&path, modified)?;
        assert!(matches!(
            open_sirloin(&pack.source(), &cfg),
            Err(BciError::PackValidation(_))
        ));
    }
    fs::write(path, original)?;
    pack.write("sink_states.npz", b"corrupt");
    assert!(matches!(
        open_sirloin(&pack.source(), &cfg),
        Err(BciError::PackValidation(_))
    ));
    assert_eq!(validation_counts().0, 0);
    Ok(())
}

#[test]
fn transferred_descriptors_close_on_success_and_early_failure() -> Result<()> {
    enable_validation();
    let pack = support::speech(2);
    for broken in [false, true] {
        let mut source = PackSource {
            owns_fds: true,
            ..Default::default()
        };
        let mut allocated = Vec::new();
        for entry in fs::read_dir(&pack.0)? {
            let path = entry?;
            let file = File::open(path.path())?;
            // Keep these numbers clear of concurrently opened loader/pack
            // files. The constructor receives the duplicates, never file.
            let fd = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 192) };
            assert!(fd >= 192);
            source
                .file_fds
                .insert(path.file_name().into_string().unwrap(), fd);
            allocated.push(fd);
        }
        source
            .file_fds
            .insert("extra-alias".to_string(), allocated[0]);
        if broken {
            let n = source.file_fds.remove("bundle_manifest.json").unwrap();
            source.file_fds.insert("unexpected-manifest".to_string(), n);
        }
        let result = open_sirloin(&source, &RuntimeConfig::default());
        assert_eq!(result.is_err(), broken);
        for fd in allocated {
            // F_GETFD checks the raw number without taking ownership.
            assert_eq!(unsafe { libc::fcntl(fd, libc::F_GETFD) }, -1);
            assert_eq!(
                std::io::Error::last_os_error().raw_os_error(),
                Some(libc::EBADF)
            );
        }
        if let Ok(mut engine) = result {
            engine.reset(8)?;
            engine.encode_chunk(&support::spikes(16), 16, false)?;
        }
    }
    assert_eq!(validation_counts().0, 0);
    Ok(())
}
