//! Optional independent verification against make_android_fixtures.py --val-only.
//! Set BCI_CORE_FIXTURES to its output directory. No data is written there.
//! BCI_CORE_QWEN_FIXTURES overrides the root for freshly exported Qwen packs.
//! If present, qwen35/tokenizer-oracle.json contains a list of rows with
//! text, format, ids, start and optional NFC regex pieces.
#![forbid(unsafe_code)]
use bci_core::*;
use std::path::Path;

fn verify(dir: &Path, counts: &mut [usize; 3]) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        let path = entry.path();
        if entry.file_type().unwrap().is_dir() {
            verify(&path, counts);
            continue;
        }
        let src = PackSource::from_dir(dir);
        match entry.file_name().to_str() {
            Some("bundle_manifest.json") => {
                let p =
                    load_sirloin_pack(&src).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                assert!(p.weights.mapped());
                counts[0] += 1;
            }
            Some("fettuccine_manifest.json") => {
                let p = load_fettuccine_pack(&src)
                    .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                assert!(p.weights.mapped());
                counts[1] += 1;
            }
            Some("qwen35_manifest.json") => {
                let p =
                    load_qwen35_pack(&src).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                assert_eq!(p.weights.mapped(), p.manifest.schema == 2);
                counts[2] += 1;
            }
            _ => {}
        }
    }
}

#[test]
fn independent_validation_packs() {
    let Some(dir) = std::env::var_os("BCI_CORE_FIXTURES") else {
        return;
    };
    let dir = Path::new(&dir);
    let mut counts = [0; 3];
    for pipeline in ["sirloin", "fettuccine", "studio"] {
        verify(&dir.join(pipeline), &mut counts);
    }
    let lm_root = std::env::var_os("BCI_CORE_QWEN_FIXTURES");
    let dir = lm_root.as_deref().map(Path::new).unwrap_or(dir);
    verify(&dir.join("qwen35"), &mut counts);
    assert!(counts.iter().all(|&n| n > 0));
    let qwen = |layout: &str| {
        load_qwen35_pack(&PackSource::from_dir(dir.join("qwen35").join(layout))).unwrap()
    };
    let metal = qwen("metal_simd");
    let linear = qwen("linear");
    assert_eq!(sha256(&metal.weights), linear.manifest.weight_sha256);
    assert!(metal.weights.as_ref() == linear.weights.as_ref());
    let oracle = dir.join("qwen35/tokenizer-oracle.json");
    if oracle.is_file() {
        let rows: Vec<serde_json::Value> =
            serde_json::from_slice(&std::fs::read(oracle).unwrap()).unwrap();
        for row in &rows {
            let fmt = match row["format"].as_str().unwrap() {
                "sentPeriod" => Qwen35Format::SentPeriod,
                "spokenPrompt" => Qwen35Format::SpokenPrompt,
                "rawLower" => Qwen35Format::RawLower,
                other => panic!("unexpected format {other}"),
            };
            let text = row["text"].as_str().unwrap();
            let seq = linear.tokenizer.sequence(text, fmt);
            if let Some(pieces) = row.get("pieces") {
                assert_eq!(
                    serde_json::json!(Qwen35Tokenizer::split_nfc(text)),
                    *pieces,
                    "{row}"
                );
            }
            assert_eq!(serde_json::json!(seq.ids), row["ids"], "{row}");
            assert_eq!(seq.start as u64, row["start"].as_u64().unwrap());
        }
        eprintln!(
            "Verified {} sequences against the Python tokenizer",
            rows.len()
        );
    }
    eprintln!("Verified {counts:?} SIRLOIN, FETTUCCINE, Qwen packs and Qwen linear parity");
}
