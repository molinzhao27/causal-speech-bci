#![forbid(unsafe_code)]
#[path = "common/archive.rs"]
mod archive;
#[path = "common/speech.rs"]
mod speech;
#[path = "common/temp.rs"]
mod temp;
use archive::{npy, npz};
use bci_core::pack_io::*;
use bci_core::*;
use serde_json::{json, Value};
use speech::speech_manifest;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Seek, SeekFrom};
use std::os::fd::{AsRawFd, OwnedFd};
use temp::TempDir;

fn make_pack(live: bool, fp32: bool, days: bool) -> TempDir {
    let dir = TempDir::new();
    let mut root = speech_manifest(live, fp32, live);
    let mut metadata = json!({"prefix_tokens":[5],"suppress_tokens":[],"begin_suppress_tokens":[],
        "eos_id":4,"tokenizer":{"decoder":{"type":"ByteLevel"},"model":{"vocab":{"Ġyes":0,"Ġno":1,",":2,".":3}}}});
    if live {
        metadata["wait_id"] = json!(7);
    } else {
        root["has_day_input"] = json!(days);
    }
    let mut arrays = vec![
        (
            "enc_embed_positions",
            npy("<f4", &[1500, 64], &vec![0; 1500 * 64 * 4], 1),
        ),
        (
            "dec_embed_positions",
            npy("<f4", &[64, 64], &vec![0; 64 * 64 * 4], 2),
        ),
    ];
    if live {
        arrays.push(("mode_embedding", npy("<f4", &[2, 64], &[0; 512], 1)));
        arrays.push(("prefix_sink", npy("<f4", &[4, 64], &[0; 1024], 1)));
        for key in [
            "enc_k_cache",
            "enc_v_cache",
            "cross_k_cache",
            "cross_v_cache",
        ] {
            arrays.push((key, npy("<f2", &[1, 1, 4, 64], &[0; 512], 1)));
        }
    }
    let (manifest, weights, sidecar) = if live {
        (
            "bundle_manifest.json",
            "metal_weights.bin",
            "sink_states.npz",
        )
    } else {
        (
            "fettuccine_manifest.json",
            "fettuccine_weights.bin",
            "fettuccine_sidecars.npz",
        )
    };
    let spec = if live { &mut root["metal"] } else { &mut root };
    let mut save = |name: &str, data: Vec<u8>| {
        spec["sidecar_sha256"][name] = json!(sha256(&data));
        fs::write(dir.0.join(name), data).unwrap();
    };
    save("tokenizer_meta.json", metadata.to_string().into_bytes());
    save(sidecar, npz(&arrays, true, true));
    if days {
        save(
            "day_affines.bin",
            vec![0; 2 * 128 * 129 * if fp32 { 4 } else { 2 }],
        );
    }
    fs::write(
        dir.0.join(weights),
        vec![0; spec["weight_bytes"].as_u64().unwrap() as usize],
    )
    .unwrap();
    fs::write(dir.0.join(manifest), root.to_string()).unwrap();
    dir
}

#[test]
fn mapped_packs_borrowed_and_owned_saf_descriptors() {
    let dir = make_pack(true, true, true);
    let path = load_sirloin_pack(&PackSource::from_dir(&dir.0)).unwrap();
    assert!(path.weights.mapped() && path.manifest.fp32_preprocess);
    assert_eq!(path.day_affines.len(), 2 * 128 * 129);
    let mut files = HashMap::new();
    let mut source = PackSource::default();
    for entry in fs::read_dir(&dir.0).unwrap() {
        let entry = entry.unwrap();
        let mut f = File::open(entry.path()).unwrap();
        f.seek(SeekFrom::Start(1)).unwrap();
        let name = entry.file_name().into_string().unwrap();
        source.file_fds.insert(name.clone(), f.as_raw_fd());
        files.insert(name, f);
    }
    let borrowed = load_sirloin_pack(&source).unwrap();
    let snapshot = load_sirloin_pack(&PackReader::new(&source).unwrap().pread_only()).unwrap();
    assert!(!snapshot.weights.mapped());
    assert_eq!(snapshot.weights.as_ref(), path.weights.as_ref());
    for f in files.values_mut() {
        assert_eq!(f.stream_position().unwrap(), 1);
    }
    let reader = PackReader::from_owned_fds(
        files
            .into_iter()
            .map(|(name, f)| (name, OwnedFd::from(f)))
            .collect(),
    )
    .unwrap();
    let owned = load_sirloin_pack(&reader).unwrap();
    // The two backend factories share one owner, including on early return.
    let pair = reader
        .with_source(|src| {
            assert!(!src.owns_fds);
            Ok((load_sirloin_pack(src)?, load_sirloin_pack(src)?))
        })
        .unwrap();
    drop(reader);
    assert_eq!(pair.0.weights.as_ref(), pair.1.weights.as_ref());
    drop(dir);
    assert!(borrowed.weights.mapped() && owned.weights.mapped());
    assert_eq!(path.weights.as_ref(), borrowed.weights.as_ref());
    assert_eq!(path.weights.as_ref(), owned.weights.as_ref());
    assert_eq!(owned.tokenizer.text(&[0, 2, 1]).unwrap(), " yes, no");
}

#[test]
fn optional_offline_affines_and_corrupt_hashes() {
    for days in [true, false] {
        let dir = make_pack(false, false, days);
        let p = load_fettuccine_pack(&PackSource::from_dir(&dir.0)).unwrap();
        assert_eq!(p.day_affines.is_empty(), !days);
        assert!(p.weights.mapped());
    }
    for name in [
        "day_affines.bin",
        "tokenizer_meta.json",
        "sink_states.npz",
        "metal_weights.bin",
    ] {
        let dir = make_pack(true, false, true);
        let path = dir.0.join(name);
        let mut raw = fs::read(&path).unwrap();
        raw[0] ^= 1;
        fs::write(path, raw).unwrap();
        let e = load_sirloin_pack(&PackSource::from_dir(dir.0.clone())).unwrap_err();
        assert!(e.to_string().contains("SHA-256"), "{e}");
    }
}

#[test]
fn speech_profiles_and_rejections() {
    let parse = |m: &Value| parse_sirloin_manifest(m.to_string().as_bytes());
    let mut m = speech_manifest(true, false, false);
    for kv in [
        KvCacheMode::Fp16,
        KvCacheMode::Q8_0,
        KvCacheMode::Q8Decoder,
        KvCacheMode::Q8Source,
        KvCacheMode::Q8Cross,
        KvCacheMode::Q8CrossBlocks,
        KvCacheMode::Q11_0,
    ] {
        m["metal"]["kv_cache"] = json!(kv.as_str());
        assert_eq!(parse(&m).unwrap().kv_cache, kv);
    }
    m["metal"]["version"] = json!(1);
    m["pass2_max_bins"] = json!(0);
    assert!(parse(&m).is_err());
    for key in ["quant_overrides", "kv_cache"] {
        m["metal"].as_object_mut().unwrap().remove(key);
    }
    assert_eq!(parse(&m).unwrap().kv_cache, KvCacheMode::Fp16);
    let baseline = speech_manifest(true, true, true);
    for (pointer, bad) in [
        ("/metal/version", json!(3)),
        ("/arch_variant", json!("hybrid")),
        ("/functions", json!({"encoder":"CoreML"})),
        ("/metal/kv_cache", json!("q8")),
        ("/metal/tensors/ctc/bits", json!(8)),
        ("/metal/quant_overrides", json!({"ctc":16})),
        ("/metal/quant_overrides", json!({"vocab":4})),
        ("/metal/tensors/smooth/bits", json!(16)),
        ("/metal/tensors/mid.0/offset", json!(0)),
        ("/metal/tensors/enc.0.fc2/bytes", json!(u64::MAX)),
        ("/day_affines/dtype", json!("<f2")),
        ("/day_affines/day_ids", json!([8, 8])),
        ("/calibration/packed_bytes", json!(1)),
        ("/split", json!("train")),
        ("/val_index_sha256", json!("invalid")),
        ("/n_heads", json!(0)),
        ("/prefix_sink_bins", json!(u32::MAX)),
        ("/metal/lookahead_bins", json!(1)),
    ] {
        let mut root = baseline.clone();
        *root.pointer_mut(pointer).unwrap() = bad;
        assert!(parse(&root).is_err(), "accepted {pointer}");
    }
    let mut offline = speech_manifest(false, true, false);
    for value in [
        json!(-1),
        Value::Null,
        json!(1.2),
        json!(false),
        json!("3"),
        json!(2147483648u32),
    ] {
        offline["adapter_day"] = value;
        assert!(parse_fettuccine_manifest(offline.to_string().as_bytes()).is_err());
    }
    offline["adapter_day"] = json!(3);
    assert_eq!(
        parse_fettuccine_manifest(offline.to_string().as_bytes())
            .unwrap()
            .adapter_day,
        Some(3)
    );
    assert_eq!(&physical_order(256).unwrap()[127..130], &[223, 0, 1]);
    assert_eq!(physical_order(512).unwrap()[64], 256);
}

#[test]
fn qwen_panel_parity_and_bounds() {
    // Independent NumPy unswizzle + linear_planes digests from the C++ suite.
    for (bits, n, digest) in [
        (
            4,
            160,
            "4ff1c71e645e33a9fe3e3615c200591212ec997caf439fa5f313dcff0c41d6c2",
        ),
        (
            6,
            224,
            "a1abbdd048dfa98c49168f4a88e25ae421f3cf4a44ac1433fa9bbf00292e6f5f",
        ),
        (
            8,
            272,
            "4c0bfd7d07f4d8da274a5f8dedb76d5c14d4b8ff59bcbe9ff5aff8db1293c0fa",
        ),
        (
            16,
            512,
            "986b0b6573e42949999f43cb27112db0d05bb73eb81977bb49ca0e15d1e667af",
        ),
    ] {
        let src: Vec<_> = (0..4 * n)
            .map(|i| (i * 37 + (i >> 8) * 19 + 7) as u8)
            .collect();
        let t = TensorEntry {
            offset: 0,
            bytes: src.len() as u64,
            rows: 16,
            cols: 64,
            bits,
            group: 32,
            raw: false,
        };
        let mut dst = vec![0xa5; src.len()];
        unswizzle_qwen35_rows(&src[..2 * n], &t, 0, &mut dst).unwrap();
        unswizzle_qwen35_rows(&src[2 * n..], &t, 8, &mut dst).unwrap();
        assert_eq!(sha256(&dst), digest);
        assert!(unswizzle_qwen35_rows(&src[..n], &t, 0, &mut dst).is_err());
        assert!(unswizzle_qwen35_rows(&src, &t, 8, &mut dst).is_err());
        assert!(unswizzle_qwen35_rows(&src, &t, 0, &mut dst[1..]).is_err());
    }
}

// Full tiny Qwen geometry. The raw pages plus zero-valued weight tiles
// have the same contents in Apple SIMD and linear layout. Nonzero strip
// conversion is independently checked against NumPy in qwen_panel_parity.
fn make_qwen_pack(schema: u32) -> (TempDir, Value) {
    let dir = TempDir::new();
    let mut tensors = json!({});
    let mut end = 0usize;
    let mut add = |name: &str, rows: usize, cols: usize, bits: usize| {
        let offset = end.next_multiple_of(256);
        let bytes = if bits == 0 {
            rows * cols * 4
        } else {
            rows / 8
                * (cols / 32)
                * match bits {
                    4 => 160,
                    6 => 224,
                    8 => 272,
                    16 => 512,
                    _ => unreachable!(),
                }
        };
        tensors[name] = json!({"offset":offset,"bytes":bytes,"rows":rows,"cols":cols,"bits":bits});
        end = offset + bytes;
    };
    add("vocab", 320, 64, 8);
    add("norm", 1, 64, 0);
    for i in [0, 1] {
        add(&format!("{i}.pre"), 1, 64, 0);
        add(&format!("{i}.post"), 1, 64, 0);
        add(&format!("{i}.in"), if i == 0 { 8192 } else { 5120 }, 64, 4);
        add(&format!("{i}.out"), 64, 2048, 6);
        if i == 0 {
            add("0.ab", 32, 64, 0);
            add("0.conv", 4, 6144, 0);
            add("0.gate", 1, 160, 0);
        } else {
            add("1.qk", 1, 512, 0);
        }
        add(&format!("{i}.ff"), 256, 64, 16);
        add(&format!("{i}.down"), 64, 128, 8);
    }
    let mut weights = vec![0; end.next_multiple_of(16384)];
    // Check that raw data is carried unchanged across panel boundaries.
    let raw = tensors["0.conv"]["offset"].as_u64().unwrap() as usize;
    weights[raw..raw + 4].copy_from_slice(&0.5f32.to_le_bytes());
    let tokenizer=json!({"schema":1,"regex":bci_core::tokenizer::QWEN35_REGEX,"bos":300,"added":{"<|endoftext|>":300},
        "byteIDs":(0..256).collect::<Vec<_>>(),"merges":""}).to_string().into_bytes();
    let root = json!({"schema":schema,"layout":if schema==1 {"metal_simd"}else{"linear"},
        "split":"val","val_index_sha256":sha256(b"validation"),"modelName":"tiny","revision":"test",
        "hidden":64,"intermediate":128,"vocabulary":320,"groupSize":32,"refine":0,
        "layerTypes":["linear_attention","full_attention"],"weightBytes":weights.len(),
        "weightSHA256":sha256(&weights),"tokenizerSHA256":sha256(&tokenizer),"tensors":tensors});
    fs::write(dir.0.join("qwen35_tokenizer.json"), tokenizer).unwrap();
    fs::write(dir.0.join("qwen35_weights.bin"), weights).unwrap();
    fs::write(dir.0.join("qwen35_manifest.json"), root.to_string()).unwrap();
    (dir, root)
}

#[test]
fn both_qwen_layouts_full_digest_and_index_contract() {
    let (simd, manifest) = make_qwen_pack(1);
    let (linear, linear_manifest) = make_qwen_pack(2);
    let open = |dir: &TempDir| load_qwen35_pack(&PackSource::from_dir(&dir.0));
    let parse = |m: &Value| parse_qwen35_manifest(m.to_string().as_bytes());
    {
        let old = open(&simd).unwrap();
        let current = open(&linear).unwrap();
        assert!(!old.weights.mapped() && current.weights.mapped());
        // Cloning either layout must share storage, including the expensive
        // converted legacy blob.
        for data in [&old.weights, &current.weights] {
            let cloned = data.clone();
            assert_eq!(cloned.as_ptr(), data.as_ptr());
        }
        assert!(old.weights.as_ref() == current.weights.as_ref());
        let snapshot = PackReader::new(&PackSource::from_dir(&linear.0))
            .unwrap()
            .pread_only();
        let snapshot = load_qwen35_pack(&snapshot).unwrap();
        assert!(!snapshot.weights.mapped());
        assert!(snapshot.weights.as_ref() == current.weights.as_ref());
        assert_eq!(old.manifest.val_index_sha256, Some(sha256(b"validation")));
    }
    let mut legacy = manifest.clone();
    for key in ["layout", "split", "val_index_sha256"] {
        legacy.as_object_mut().unwrap().remove(key);
    }
    assert!(parse(&legacy).unwrap().val_index_sha256.is_none());
    legacy["val_index_sha256"] = json!("bad");
    assert!(parse(&legacy).is_err());
    for (dir, mut root) in [(&simd, manifest), (&linear, linear_manifest)] {
        root.as_object_mut().unwrap().remove("val_index_sha256");
        assert!(parse(&root).is_err());
        root["val_index_sha256"] = json!(sha256(b"validation"));
        root["split"] = json!("train");
        assert!(parse(&root).is_err());
        root["split"] = json!("val");
        root["layout"] = json!("unexpected");
        assert!(parse(&root).is_err());
        let path = dir.0.join("qwen35_weights.bin");
        let mut bytes = fs::read(&path).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        fs::write(&path, bytes).unwrap();
        assert!(open(dir).unwrap_err().to_string().contains("SHA-256"));
        fs::write(dir.0.join("qwen35_tokenizer.json"), b"{}").unwrap();
        assert!(open(dir)
            .unwrap_err()
            .to_string()
            .contains("qwen35_tokenizer.json"));
    }
}

#[test]
fn large_qwen_manifests_validate_grouped_heads_untied_output_and_wide_offsets() {
    for (name, hidden, ff, tied) in [
        ("Qwen/Qwen3.5-4B-Base", 2560_u64, 9216_u64, true),
        ("Qwen/Qwen3.5-9B-Base", 4096_u64, 12288_u64, false),
    ] {
        let mut tensors = json!({});
        let mut end = 0u64;
        let mut add = |key: &str, rows: u64, cols: u64, packed: bool| {
            let offset = end.next_multiple_of(256);
            let bytes = if packed {
                rows * cols / 256 * 160
            } else {
                rows * cols * 4
            };
            tensors[key] = json!({"offset":offset, "bytes":bytes, "rows":rows,
                "cols":cols, "bits":if packed { 4 } else { 0 }});
            end = offset + bytes;
        };
        add("vocab", 248320, hidden, true);
        if !tied {
            add("lm_head", 248320, hidden, true);
        }
        add("norm", 1, hidden, false);
        let mut layers = vec![];
        for i in 0..32 {
            let delta = i % 4 != 3;
            layers.push(if delta {
                "linear_attention"
            } else {
                "full_attention"
            });
            add(&format!("{i}.pre"), 1, hidden, false);
            add(&format!("{i}.post"), 1, hidden, false);
            add(
                &format!("{i}.in"),
                if delta { 12288 } else { 10240 },
                hidden,
                true,
            );
            add(&format!("{i}.out"), hidden, 4096, true);
            if delta {
                add(&format!("{i}.ab"), 64, hidden, false);
                add(&format!("{i}.conv"), 4, 8192, false);
                add(&format!("{i}.gate"), 1, 192, false);
            } else {
                add(&format!("{i}.qk"), 1, 512, false);
            }
            add(&format!("{i}.ff"), 2 * ff, hidden, true);
            add(&format!("{i}.down"), hidden, ff, true);
        }
        let root = json!({"schema":2, "layout":"linear", "split":"val",
            "val_index_sha256":sha256(b"validation"), "modelName": name, "revision":"test",
            "hidden":hidden, "intermediate":ff, "vocabulary":248320, "groupSize":32, "refine":0,
            "numAttentionHeads":16, "numKeyValueHeads":4, "linearNumKeyHeads":16,
            "linearNumValueHeads":32, "tieWordEmbeddings": tied,
            "layerTypes":layers, "weightBytes":end.next_multiple_of(16384),
            "weightSHA256":sha256(b"weights"), "tokenizerSHA256":sha256(b"tokenizer"), "tensors":tensors});
        let parse = |m: &Value| parse_qwen35_manifest(m.to_string().as_bytes());
        let manifest = parse(&root).unwrap();
        assert_eq!(manifest.has_separate_lm_head(), !tied);
        if !tied {
            assert!(manifest.tensors["31.down"].offset > u64::from(u32::MAX));
        }
        for key in [
            "numAttentionHeads",
            "numKeyValueHeads",
            "linearNumKeyHeads",
            "linearNumValueHeads",
            "intermediate",
        ] {
            let mut bad = root.clone();
            bad[key] = json!(7);
            assert!(parse(&bad).is_err());
        }
        let mut bad = root.clone();
        bad["tieWordEmbeddings"] = json!(!tied);
        assert!(parse(&bad).is_err());
        let mut bad = root;
        // Same byte count, invalid layout. Bounds alone cannot catch this.
        bad["tensors"]["0.conv"]["rows"] = json!(8);
        bad["tensors"]["0.conv"]["cols"] = json!(4096);
        assert!(parse(&bad).is_err());
    }
}
