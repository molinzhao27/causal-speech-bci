//! Use the full 4B / 9B attention widths and hidden sizes. Two layers, a
//! narrow FFN and a byte vocabulary keep the fixture independent of real packs.
use super::*;
use crate::{pack::WeightBytes, TensorEntry};

fn synthetic(hidden: u32) -> CpuQwen35Backend {
    let mut tensors = HashMap::new();
    let mut data = Vec::new();
    let mut random = 37_u32;
    let mut add = |key: &str, rows: u32, cols: u32, raw: Option<f32>| {
        let offset = data.len();
        let len = rows as usize * cols as usize;
        if let Some(value) = raw {
            data.extend(value.to_le_bytes().into_iter().cycle().take(len * 4));
        } else {
            data.extend((0..len / 2).map(|_| {
                random ^= random << 13;
                random ^= random >> 17;
                random ^= random << 5;
                random as u8
            }));
            // W4 group scale and offset, range [-8, 7] / 256.
            let s = ::half::f16::from_f32(1. / 256.).to_le_bytes();
            let b = ::half::f16::from_f32(-8. / 256.).to_le_bytes();
            data.extend(s.into_iter().chain(b).cycle().take(len / 8));
        }
        tensors.insert(
            key.to_owned(),
            TensorEntry {
                offset: offset as u64,
                rows,
                cols,
                bytes: (data.len() - offset) as u64,
                raw: raw.is_some(),
                group: if raw.is_some() { 0 } else { 32 },
                bits: if raw.is_some() { 0 } else { 4 },
            },
        );
    };
    add("vocab", 320, hidden, None);
    if hidden == 4096 {
        add("lm_head", 320, hidden, None);
    }
    add("norm", 1, hidden, Some(1.));
    for i in 0..2 {
        add(&format!("{i}.pre"), 1, hidden, Some(1.));
        add(&format!("{i}.post"), 1, hidden, Some(1.));
        add(
            &format!("{i}.in"),
            if i == 0 { 12288 } else { 10240 },
            hidden,
            None,
        );
        add(&format!("{i}.out"), hidden, 4096, None);
        add(&format!("{i}.ff"), 64, hidden, None);
        add(&format!("{i}.down"), hidden, 32, None);
    }
    add("0.conv", 4, 8192, Some(0.4));
    add("0.gate", 1, 192, Some(0.5));
    add("0.ab", 64, hidden, Some(0.001));
    add("1.qk", 1, 512, Some(1.));
    let m = Qwen35Manifest {
        model_name: format!("Qwen/Qwen3.5-{}B-Base", if hidden == 2560 { 4 } else { 9 }),
        revision: "synthetic".into(),
        schema: 2,
        hidden,
        intermediate: 32,
        vocabulary: 320,
        group_size: 32,
        num_layers: 2,
        layer_types: vec!["linear_attention".into(), "full_attention".into()],
        weight_bytes: data.len() as u64,
        weight_sha256: String::new(),
        tokenizer_sha256: String::new(),
        val_index_sha256: None,
        refine: 0,
        tensors,
    };
    let meta = serde_json::json!({
        "schema": 1, "bos": 300, "byteIDs": (0..256).collect::<Vec<_>>(),
        "added": {"<|endoftext|>":300}, "merges":"", "regex": crate::tokenizer::SPLIT,
    });
    let tokens = QwenTokenizer::load(meta.to_string().as_bytes(), m.vocabulary).unwrap();
    let w = Weights::new(&m.tensors, WeightBytes::Linear(data), true, false).unwrap();
    CpuQwen35Backend {
        model: Arc::new(Model { m, tokens, w }),
        token_scores: Vec::new(),
    }
}

#[test]
fn qwen_4b_9b_grouped_attention_flat_trie_and_incremental_are_bit_exact() {
    let cases = ["abc", "abd", "abe", "abc"].map(String::from);
    let format = Qwen35Format::RawLower;
    for hidden in [2560, 4096] {
        let mut backend = synthetic(hidden);
        let flat = backend.score_candidates(&cases, format, true).unwrap();
        let terms = backend.token_scores().to_vec();
        assert_ne!(flat[0], flat[1]);
        assert_eq!(
            backend.score_candidates(&cases, format, false).unwrap(),
            flat
        );
        assert_eq!(backend.token_scores(), terms);
        let mut session = backend.create_incremental_session().unwrap().unwrap();
        session
            .prefill_prefix(&["a".into(), "hold".into()], format)
            .unwrap();
        let cached = session
            .score_incremental(&cases, format, true, None)
            .unwrap();
        assert_eq!(cached.scores, flat);
        assert_eq!(
            (cached.cache_hit_tokens, cached.nodes, cached.rows),
            (2, 1, 2)
        );
        for (row, expected) in cached.tokens.iter().zip(terms) {
            assert!(row.iter().copied().map(f64::from).eq(expected));
        }
        if hidden == 4096 {
            drop(session);
            let model = Arc::get_mut(&mut backend.model).unwrap();
            model.m.tensors.remove("lm_head");
            assert_ne!(
                backend.score_candidates(&cases, format, false).unwrap(),
                flat
            );
        }
    }
}

#[test]
fn grouped_delta_shares_each_key_but_has_independent_values_and_gates() {
    let shape = DeltaShape {
        keys: 16,
        values: 32,
    };
    let trie = Trie::new(&[(vec![0, 1], 1)], true, 0, 0, false).unwrap();
    let mut factors = Tensor::new(1, shape.qkv() + 64);
    let row = factors.row_mut(0);
    for h in 0..16 {
        row[h * DELTA] = (h + 1) as f32;
        row[(16 + h) * DELTA] = 2.;
    }
    for h in 0..32 {
        row[(32 + h) * DELTA] = (h + 2) as f32;
        row[shape.qkv() + 32 + h] = 0.5;
    }
    for h in 0..32 {
        let mut y = [0.; DELTA];
        reverse_delta_head(shape, &trie, &factors, &[], 0, h, &mut y);
        assert_eq!(y[0], ((h / 2 + 1) * (h + 2)) as f32);
        assert!(y[1..].iter().all(|v| *v == 0.));
    }
}

#[test]
fn sixteen_queries_read_separate_groups_of_four_from_the_kv_cache() {
    // With zero Q/K and gates, attention is a uniform average followed
    // by sigmoid(0) = 1/2. Exercise both cached and current V rows.
    let mut cache = LayerCache {
        kv: vec![0.; 8 * GQA],
        ..Default::default()
    };
    for h in 0..4 {
        cache.kv[(4 + h) * GQA..(5 + h) * GQA].fill(2. * h as f32);
    }
    let trie = Trie::new(&[(vec![0, 1, 2], 1)], true, 1, 1, false).unwrap();
    let mut mixed = Tensor::new(trie.nodes.len(), 40 * GQA);
    for h in 0..4 {
        mixed.row_mut(0)[(36 + h) * GQA..(37 + h) * GQA].fill(4. + 2. * h as f32);
    }
    let y = gqa(16, 4, &trie, &[1.; 2 * GQA], &mut mixed, Some(&mut cache));
    for (h, head) in y.row(0).as_chunks::<GQA>().0.iter().enumerate() {
        assert!(
            head.iter().all(|&v| v == 1. + (h / 4) as f32),
            "query head {h}"
        );
    }
}
