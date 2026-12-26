use super::{fp, fp16, hash, samples, Pack, Weights};
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::json;

const REGEX: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}|",
    r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
);

fn scale(group: usize, bits: usize) -> f32 {
    (1.0 + (group % 7) as f32 / 16.0) / (8 << bits) as f32
}
fn params(group: usize, bits: usize, field: usize) -> [u8; 2] {
    let s = scale(group, bits);
    fp16(if field == 0 {
        s
    } else {
        -s * (1 << (bits - 1)) as f32
    })
}

fn codes(out: &mut Vec<u8>, src: &[u8], bits: usize, simd: bool) {
    match bits {
        16 => out.extend(fp(src.iter().map(|&v| v as i8 as f32 / 2048.0), false)),
        8 => out.extend(src),
        6 if !simd => {
            for q in src.chunks(4) {
                out.extend([
                    q[0] | q[1] << 6,
                    q[1] >> 2 | q[2] << 4,
                    q[2] >> 4 | q[3] << 2,
                ]);
            }
        }
        4 | 6 => {
            for q in src.chunks(2) {
                out.push((q[0] & 15) | q[1] << 4);
            }
            if bits == 6 {
                for q in src.chunks(4) {
                    out.push((q[0] >> 4) | (q[1] >> 4) << 2 | (q[2] >> 4) << 4 | (q[3] >> 4) << 6);
                }
            }
        }
        _ => unreachable!(),
    }
}

// Independent forward permutation matching the exporter's reshape/transpose.
// In particular, W6 SIMD panels store two separate bit planes.
fn matrix(w: &mut Weights, schema: u32, name: &str, rows: usize, cols: usize, bits: usize) {
    let mask = (1usize << bits) - 1;
    let raw: Vec<_> = samples(rows * cols, w.data.len() + bits)
        .map(|v| v as u8 & mask as u8)
        .collect();
    let fields = match bits {
        16 => 0,
        8 => 1,
        _ => 2,
    };
    let mut out = Vec::new();
    if schema == 2 {
        codes(&mut out, &raw, bits, false);
        for g in 0..rows * cols / 32 {
            for j in 0..fields {
                out.extend(params(g, bits, j));
            }
        }
    } else {
        for row in (0..rows).step_by(8) {
            for col in (0..cols).step_by(32) {
                let mut tile = Vec::with_capacity(256);
                for bank in [0, 4] {
                    for half in [0, 4] {
                        for k in 0..4 {
                            for pair in [0, 2] {
                                for lane in [0, 8, 16, 24] {
                                    for r in 0..2 {
                                        let i =
                                            (row + half + pair + r) * cols + col + bank + k + lane;
                                        tile.push(raw[i]);
                                    }
                                }
                            }
                        }
                    }
                }
                codes(&mut out, &tile, bits, true);
                for pair in (row..row + 8).step_by(2) {
                    for j in 0..fields {
                        for r in [pair, pair + 1] {
                            out.extend(params((r * cols + col) / 32, bits, j));
                        }
                    }
                }
            }
        }
    }
    w.insert(name, (rows, cols), bits, 32, false, &out);
}

fn raw(w: &mut Weights, key: &str, rows: usize, cols: usize, base: f32) {
    let v = samples(rows * cols, w.data.len()).map(|i| base + i as f32 / 1024.0);
    w.insert(key, (rows, cols), 0, 0, true, &fp(v, true));
}

pub fn qwen_pack(schema: u32) -> Pack {
    let dir = Pack::new();
    let mut w = Weights::new();
    matrix(&mut w, schema, "vocab", 320, 64, 8);
    raw(&mut w, "norm", 1, 64, 1.0);
    for layer in 0..2 {
        raw(&mut w, &format!("{layer}.pre"), 1, 64, 1.0);
        raw(&mut w, &format!("{layer}.post"), 1, 64, 1.0);
        if layer == 0 {
            matrix(&mut w, schema, "0.in", 8192, 64, 4);
            raw(&mut w, "0.conv", 4, 6144, 0.4);
            raw(&mut w, "0.ab", 32, 64, 0.0);
            raw(&mut w, "0.gate", 1, 160, 0.5);
        } else {
            matrix(&mut w, schema, "1.in", 5120, 64, 6);
            raw(&mut w, "1.qk", 1, 512, 1.0);
        }
        matrix(&mut w, schema, &format!("{layer}.out"), 64, 2048, 8);
        matrix(&mut w, schema, &format!("{layer}.ff"), 256, 64, 16);
        matrix(&mut w, schema, &format!("{layer}.down"), 64, 128, 4);
    }
    let digest = w.save(&dir, "qwen35_weights.bin");
    let merges: Vec<u8> = [121i32, 101, 256, 256, 115, 257, 97, 97, 258]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
    let meta = dir.put_json(
        "qwen35_tokenizer.json",
        &json!({
            "schema":1,"regex":REGEX,"bos":300,"byteIDs":(0..256).collect::<Vec<_>>(),
            "added":{"<|endoftext|>":300,"<|im_end|>":301},"merges":STANDARD.encode(merges)
        }),
    );
    dir.put_json("qwen35_manifest.json",&json!({
        "schema":schema,"layout":if schema==1 {"metal_simd"} else {"linear"},
        "split":"val","val_index_sha256":hash(b"test fixture validation split"),
        "modelName":"two-layer-stub","revision":"test","hidden":64,"intermediate":128,
        "vocabulary":320,"groupSize":32,"refine":2,"layerTypes":["linear_attention","full_attention"],
        "tensors":w.entries,"weightBytes":w.data.len(),"weightSHA256":digest,"tokenizerSHA256":meta
    }));
    dir
}
