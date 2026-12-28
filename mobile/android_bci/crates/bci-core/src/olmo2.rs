//! Portable OLMo-2-0425-1B packs share the existing LM scoring interface.
//! Validate the complete linear directory before mapping or uploading a byte.
use crate::{json::field, pack_error, require, PackSource, Qwen35Manifest, Result, TensorEntry};
use serde_json::Value;
use std::collections::HashMap;

pub const MANIFEST: &str = "olmo2_manifest.json";
pub const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub fn detected(src: &PackSource) -> bool {
    src.file_fds.contains_key(MANIFEST)
        || src
            .directory_path
            .as_ref()
            .is_some_and(|p| p.join(MANIFEST).is_file())
}

pub fn manifest(r: &Value) -> Result<Qwen35Manifest> {
    let layer_types: Vec<String> = field(r, "layerTypes")?;
    let index: String = field(r, "val_index_sha256")?;
    let weight_sha256: String = field(r, "weightSHA256")?;
    let tokenizer_sha256: String = field(r, "tokenizerSHA256")?;
    let layout = &r["linearLayout"];
    require(
        r["schema"] == 2
            && r["layout"] == "linear"
            && r["split"] == "val"
            && index == "bc7c6edc8f21d94bc0191062d2f3bcfe5c10c4f7b05fab462b8f3aa3b2dc10f4"
            && layout["alignment"] == 256
            && layout["endianness"] == "little"
            && layout["groupSize"] == 32
            && r["modelName"] == Qwen35Manifest::OLMO2
            && r["hidden"] == 2048
            && r["intermediate"] == 8192
            && r["vocabulary"] == 100352
            && r["groupSize"] == 32
            && layer_types.len() == 16
            && layer_types.iter().all(|k| k == "full_attention")
            && r["numAttentionHeads"] == 16
            && r["numKeyValueHeads"] == 16
            && r["headDim"] == 128
            && r["ropeTheta"] == 500000
            && r["partialRotaryFactor"].as_f64() == Some(1.)
            && r["rmsNormEps"].as_f64() == Some(1e-6)
            && r["qkNormDim"] == 2048
            && r["postNorm"] == true
            && r["tieWordEmbeddings"] == false
            && r["eosTokenId"] == 100257
            && weight_sha256.len() == 64
            && weight_sha256.bytes().all(|c| c.is_ascii_hexdigit())
            && tokenizer_sha256
                == "e2d0ab7d62372ce85262f6c6dddca24858bf888a4c476995ff0c39a5825b637e",
        "Invalid OLMo-2 validation pack, architecture or digest",
    )?;
    let entries = r["tensors"]
        .as_object()
        .ok_or_else(|| pack_error("Missing OLMo-2 tensors"))?;
    let bits: u32 = field(&r["tensors"]["0.in"], "bits")?;
    require(
        matches!(bits, 4 | 8) && entries.len() == 115,
        "Unsupported OLMo-2 quantization or tensor count",
    )?;
    let mut tensors = HashMap::new();
    let mut cursor = 0u64;
    let mut tensor = |name: &str, rows: u32, cols: u32, bits: u32| -> Result<()> {
        let t = &r["tensors"][name];
        let offset = cursor.next_multiple_of(256);
        let bytes = u64::from(rows) * u64::from(cols) / 32
            * match bits {
                0 => 128,
                8 => 34,
                4 => 20,
                _ => unreachable!(),
            };
        if t["rows"] != rows
            || t["cols"] != cols
            || t["bits"] != bits
            || t["offset"] != offset
            || t["bytes"] != bytes
        {
            return Err(pack_error(format!("Invalid OLMo-2 tensor {name}")));
        }
        tensors.insert(
            name.to_owned(),
            TensorEntry {
                rows,
                cols,
                bits,
                offset,
                bytes,
                raw: bits == 0,
                group: if bits == 0 { 0 } else { 32 },
            },
        );
        cursor = offset + bytes;
        Ok(())
    };
    tensor("vocab", 100352, 2048, 8)?;
    tensor("lm_head", 100352, 2048, 8)?;
    tensor("norm", 1, 2048, 0)?;
    for i in 0..16 {
        for (key, rows, cols, b) in [
            ("post_attention", 1, 2048, 0),
            ("post_feedforward", 1, 2048, 0),
            ("in", 6144, 2048, bits),
            ("out", 2048, 2048, bits),
            ("qk", 1, 4096, 0),
            ("ff", 16384, 2048, bits),
            ("down", 2048, 8192, bits),
        ] {
            tensor(&format!("{i}.{key}"), rows, cols, b)?;
        }
    }
    let weight_bytes = cursor.next_multiple_of(16384);
    require(
        r["weightBytes"] == weight_bytes,
        "Invalid OLMo-2 padded weight length",
    )?;
    Ok(Qwen35Manifest {
        schema: 2,
        model_name: field(r, "modelName")?,
        revision: field(r, "revision")?,
        hidden: 2048,
        intermediate: 8192,
        vocabulary: 100352,
        group_size: 32,
        num_layers: 16,
        layer_types,
        tensors,
        weight_bytes,
        weight_sha256,
        tokenizer_sha256,
        val_index_sha256: Some(index),
        refine: field(r, "refine")?,
    })
}

/// ASCII case rules from the Metal harness. No Unicode normalization.
pub fn sentence(text: &str) -> String {
    let mut chars: Vec<_> = text.chars().collect();
    for i in 0..chars.len() {
        if i == 0
            || (chars[i] == 'i'
                && !chars[i - 1].is_ascii_alphabetic()
                && !chars.get(i + 1).is_some_and(char::is_ascii_alphabetic))
        {
            chars[i].make_ascii_uppercase();
        }
    }
    chars.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cl100k_preserves_marks_and_groups_digits() {
        assert_eq!(
            crate::Qwen35Tokenizer::split_pieces("it's e\u{301} 1234567!", true),
            ["it", "'s", " e", "\u{301}", " ", "123", "456", "7", "!"]
        );
        assert_eq!(sentence("élan i i9 bi i'm"), "élan I I9 bi I'm");
        assert_eq!(sentence("can i go"), "Can I go");
    }
}
