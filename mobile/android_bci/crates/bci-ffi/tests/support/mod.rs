//! Small, deterministic, validation-only packs for the actual loaders. Reuse
//! the core test's tensor layout. No downloaded packs or Cargo dev-deps.
#![forbid(unsafe_code)]
#[path = "../../../bci-core/tests/common/speech.rs"]
mod layout;

use bci_core::sha256;
use serde_json::{json, Value};
use std::ffi::CString;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

pub const CHANNELS: usize = 128;

pub struct Pack(pub PathBuf);
impl Drop for Pack {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
impl Pack {
    pub fn new() -> Self {
        static SERIAL: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "bci-ffi-🧠-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    pub fn path(&self) -> CString {
        cpath(&self.0)
    }
    pub fn put(&self, name: &str, bytes: &[u8]) -> String {
        fs::write(self.0.join(name), bytes).unwrap();
        sha256(bytes)
    }
    pub fn corpus(&self, bins: usize) -> CString {
        let data = json!({"split":"val","val_index_sha256":sha256(b"validation"),
            "max_tokens":4, "trials":[{"id":1, "num_bins":bins,"day":8,
            "spikes":vec![0.;bins*CHANNELS]}]});
        self.put("corpus.json", data.to_string().as_bytes());
        cpath(&self.0.join("corpus.json"))
    }
}

pub fn cpath(path: &Path) -> CString {
    CString::new(path.as_os_str().as_encoded_bytes()).unwrap()
}

// ZIP stored entries with zero-valued NPY payloads. All dimensions below
// are fixed by the tiny speech manifest and verified by both loaders.
fn sidecars(live: bool) -> Vec<u8> {
    let mut data = Vec::new();
    let mut directory = Vec::new();
    let mut count = 0u16;
    let mut add = |name: &str, shape: &[usize], width: usize| {
        let key = format!("{name}.npy");
        let dims = shape.iter().map(|n| format!("{n},")).collect::<String>();
        let mut header =
            format!("{{'descr': '<f{width}', 'fortran_order': False, 'shape': ({dims}), }}");
        header.push_str(&" ".repeat(63 - (10 + header.len()) % 64));
        header.push('\n');
        let mut entry = b"\x93NUMPY\x01\x00".to_vec();
        entry.extend((header.len() as u16).to_le_bytes());
        entry.extend(header.bytes());
        entry.resize(entry.len() + width * shape.iter().product::<usize>(), 0);
        let mut crc = u32::MAX;
        for &byte in &entry {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = crc >> 1 ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
            }
        }
        let mut local = [0u8; 30];
        local[..4].copy_from_slice(b"PK\x03\x04");
        local[4] = 20;
        local[14..18].copy_from_slice(&(!crc).to_le_bytes());
        for offset in [18, 22] {
            local[offset..offset + 4].copy_from_slice(&(entry.len() as u32).to_le_bytes());
        }
        local[26..28].copy_from_slice(&(key.len() as u16).to_le_bytes());
        let mut central = [0u8; 46];
        central[..4].copy_from_slice(b"PK\x01\x02");
        central[4] = 20;
        central[6..32].copy_from_slice(&local[4..]);
        central[42..46].copy_from_slice(&(data.len() as u32).to_le_bytes());
        directory.extend(central);
        directory.extend(key.bytes());
        data.extend(local);
        data.extend(key.bytes());
        data.extend(entry);
        count += 1;
    };
    add(
        "enc_embed_positions",
        &[if live { 100 } else { 1500 }, 64],
        4,
    );
    add("dec_embed_positions", &[64, 64], 4);
    if live {
        add("mode_embedding", &[2, 64], 4);
        add("prefix_sink", &[4, 64], 4);
        for key in [
            "enc_k_cache",
            "enc_v_cache",
            "cross_k_cache",
            "cross_v_cache",
        ] {
            add(key, &[1, 1, 4, 64], 2);
        }
    }
    let mut footer = [0u8; 22];
    footer[..4].copy_from_slice(b"PK\x05\x06");
    footer[8..10].copy_from_slice(&count.to_le_bytes());
    footer[10..12].copy_from_slice(&count.to_le_bytes());
    footer[12..16].copy_from_slice(&(directory.len() as u32).to_le_bytes());
    footer[16..20].copy_from_slice(&(data.len() as u32).to_le_bytes());
    data.extend(directory);
    data.extend(footer);
    data
}

pub fn speech(live: bool) -> Pack {
    let dir = Pack::new();
    let mut root = layout::speech_manifest(live, true, false);
    let mut tokenizer = json!({"prefix_tokens":[5],"suppress_tokens":[],"begin_suppress_tokens":[],
        "eos_id":4,"tokenizer":{"decoder":{"type":"ByteLevel"},"model":{"vocab":{"Ġyes":0,"Ġno":1,",":2,".":3}}}});
    let (manifest, weights, archive) = if live {
        tokenizer["wait_id"] = json!(7);
        (
            "bundle_manifest.json",
            "metal_weights.bin",
            "sink_states.npz",
        )
    } else {
        root["adapter_day"] = json!(8);
        (
            "fettuccine_manifest.json",
            "fettuccine_weights.bin",
            "fettuccine_sidecars.npz",
        )
    };
    let spec = if live { &mut root["metal"] } else { &mut root };
    let bytes = vec![0; spec["weight_bytes"].as_u64().unwrap() as usize];
    spec["weight_sha256"] = dir.put(weights, &bytes).into();
    spec["sidecar_sha256"] = json!({
        "tokenizer_meta.json":dir.put("tokenizer_meta.json",tokenizer.to_string().as_bytes()),
        "day_affines.bin":dir.put("day_affines.bin",&vec![0;2 * CHANNELS * 129 * 4]),
        archive:dir.put(archive,&sidecars(live)),
    });
    dir.put(manifest, root.to_string().as_bytes());
    dir
}

pub fn qwen() -> Pack {
    let dir = Pack::new();
    let mut tensors = json!({});
    let mut end = 0usize;
    let mut add = |key: &str, rows: usize, cols: usize, raw: bool| {
        let offset = end.next_multiple_of(256);
        let bytes = rows * cols * if raw { 4 } else { 2 };
        tensors[key] = json!({"offset":offset,"bytes":bytes,"rows":rows,"cols":cols,
            "raw":raw,"group":0,"bits":if raw {0} else {16}});
        end = offset + bytes;
    };
    add("vocab", 320, 64, false);
    add("norm", 1, 64, true);
    for layer in 0..2 {
        for (key, rows, cols, raw) in [
            ("pre", 1, 64, true),
            ("post", 1, 64, true),
            ("in", if layer == 0 { 8192 } else { 5120 }, 64, false),
            ("out", 64, 2048, false),
            ("ff", 256, 64, false),
            ("down", 64, 128, false),
        ] {
            add(&format!("{layer}.{key}"), rows, cols, raw);
        }
    }
    add("0.ab", 32, 64, true);
    add("0.conv", 4, 6144, true);
    add("0.gate", 1, 160, true);
    add("1.qk", 1, 512, true);
    let weights = vec![0; end.next_multiple_of(16384)];
    let tokenizer = json!({"schema":1,"bos":300,"added":{"<|endoftext|>":300},
        "byteIDs":(0..256).collect::<Vec<_>>(),"merges":"",
        "regex":r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"});
    let root: Value = json!({"schema":2,"layout":"linear","split":"val","val_index_sha256":sha256(b"validation"),
        "modelName":"tiny-validation","revision":"synthetic","hidden":64,"intermediate":128,"vocabulary":320,"groupSize":32,
        "layerTypes":["linear_attention","full_attention"],"tensors":tensors,"weightBytes":weights.len(),
        "weightSHA256":dir.put("qwen35_weights.bin",&weights),
        "tokenizerSHA256":dir.put("qwen35_tokenizer.json",tokenizer.to_string().as_bytes()),"refine":0});
    dir.put("qwen35_manifest.json", root.to_string().as_bytes());
    dir
}
