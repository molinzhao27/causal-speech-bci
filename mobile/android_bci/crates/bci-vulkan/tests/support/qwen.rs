//! Build a tiny mixed-bit model in either row-major layout or the original
//! Apple SIMD layout. Generate each byte directly from logical coordinates.
use super::support::{Pack, Weights};
use half::f16;
use serde_json::json;

pub(super) fn quantized(rows: usize, cols: usize, bits: usize, metal: bool) -> Vec<u8> {
    let params = match bits {
        16 => 0,
        8 => 1,
        _ => 2,
    };
    let tile_bytes = 32 * bits + 16 * params;
    let groups = cols / 32;
    let mut dst = vec![0u8; rows / 8 * groups * tile_bytes];
    for i in 0..rows {
        for g in 0..groups {
            let tile = (i / 8 * groups + g) * tile_bytes;
            let row = i % 8;
            let scale = if (i + g) % 2 == 0 {
                0.001953125
            } else {
                0.0009765625
            };
            for (p, value) in [scale, -scale * (1 << (bits - 1)) as f32]
                .into_iter()
                .take(params)
                .enumerate()
            {
                let offset = if metal {
                    tile + 32 * bits + 4 * ((row / 2) * params + p) + 2 * (row % 2)
                } else {
                    rows * cols * bits / 8 + 2 * ((i * groups + g) * params + p)
                };
                dst[offset..offset + 2].copy_from_slice(&f16::from_f32(value).to_le_bytes());
            }
            for k in 0..32 {
                let index = (i * groups + g) * 32 + k;
                let code = (index * 37 + i * 17 + g * 3 + 11) % (1 << bits);
                let lane = (k % 4) * 16
                    + (k / 4 % 2) * 128
                    + (k / 8) * 2
                    + (row % 2)
                    + (row / 2 % 2) * 8
                    + (row / 4) * 64;
                let (base, j) = if metal { (tile, lane) } else { (0, index) };
                match bits {
                    16 => {
                        let h = f16::from_f32((code as f32 - 32768.) / 1048576.);
                        dst[base + j * 2..base + j * 2 + 2].copy_from_slice(&h.to_le_bytes());
                    }
                    8 => dst[base + j] = code as u8,
                    _ if metal => {
                        dst[base + j / 2] |= (code as u8 & 15) << (4 * (j % 2));
                        if bits == 6 {
                            dst[base + 128 + j / 4] |= (code as u8 >> 4) << (2 * (j % 4));
                        }
                    }
                    _ => {
                        let bit = j * bits;
                        dst[bit / 8] |= (code as u8) << (bit % 8);
                        if bit % 8 + bits > 8 {
                            dst[bit / 8 + 1] |= (code as u8) >> (8 - bit % 8);
                        }
                    }
                }
            }
        }
    }
    dst
}
pub fn build(schema: u32) -> Pack {
    let pack = Pack::new();
    let mut w = Weights::new();
    let mut add = |name: &str, r: usize, c: usize, bits: usize| {
        let data = if bits == 0 {
            (0..r * c)
                .flat_map(|i| {
                    let v = if name.ends_with(".ab")
                        || name.ends_with(".conv")
                        || (name.ends_with(".gate") && i < 32)
                    {
                        ((i * 31 % 51) as f32 - 25.) / 128.
                    } else {
                        1.0
                    };
                    v.to_le_bytes()
                })
                .collect()
        } else {
            quantized(r, c, bits, schema == 1)
        };
        w.add(name, r, c, bits, bits == 0, data);
    };
    add("vocab", 320, 64, 8);
    add("norm", 1, 64, 0);
    for l in 0..2 {
        for (key, r, c, bits) in [
            ("pre", 1, 64, 0),
            ("post", 1, 64, 0),
            ("in", if l == 0 { 8192 } else { 5120 }, 64, 6),
            ("out", 64, 2048, 8),
            ("ff", 256, 64, 4),
            ("down", 64, 128, 16),
        ] {
            add(&format!("{l}.{key}"), r, c, bits);
        }
    }
    add("0.ab", 32, 64, 0);
    add("0.conv", 4, 6144, 0);
    add("0.gate", 1, 160, 0);
    add("1.qk", 1, 512, 0);
    w.pad();
    let hash = pack.write("qwen35_weights.bin", &w.bytes);
    let tokens = json!({
        "schema":1,"bos":300,"added":{"<|endoftext|>":300},"byteIDs":(0..256).collect::<Vec<_>>(),"merges":"",
        "regex":r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    });
    let tokenizer = pack.write("qwen35_tokenizer.json", tokens.to_string().as_bytes());
    let root = json!({"schema":schema,"layout":if schema==1{"metal_simd"}else{"linear"},"split":"val","val_index_sha256":"c".repeat(64),
        "modelName":"tiny-validation","revision":"synthetic","hidden":64,"intermediate":128,"vocabulary":320,"groupSize":32,
        "layerTypes":["linear_attention","full_attention"],"tensors":w.directory,"weightBytes":w.bytes.len(),
        "weightSHA256":hash,"tokenizerSHA256":tokenizer,"refine":0});
    pack.write("qwen35_manifest.json", root.to_string().as_bytes());
    pack
}
