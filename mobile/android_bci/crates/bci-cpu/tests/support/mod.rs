//! Deterministic validation packs. These exercise the public loader and model
//! interfaces with real tensor layouts, without downloading any checkpoints.
mod archive;
mod qwen;
mod speech;
pub use qwen::qwen_pack;
pub use speech::{speech_pack, C, D, EOS, PREFIX, WAIT};

use bci_cpu::PackSource;
use half::f16;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

pub struct Pack(pub PathBuf);

impl Pack {
    fn new() -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let name = format!(
            ".pack-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        );
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join(name);
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    pub fn source(&self) -> PackSource {
        PackSource::from_dir(&self.0)
    }
    pub fn put(&self, name: &str, data: &[u8]) -> String {
        fs::write(self.0.join(name), data).unwrap();
        hash(data)
    }
    pub fn read(&self, name: &str) -> Vec<u8> {
        fs::read(self.0.join(name)).unwrap()
    }
    pub fn json(&self, name: &str) -> Value {
        serde_json::from_slice(&self.read(name)).unwrap()
    }
    pub fn put_json(&self, name: &str, v: &Value) -> String {
        self.put(name, &serde_json::to_vec(v).unwrap())
    }
}

impl Drop for Pack {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub fn hash(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn fp16(v: f32) -> [u8; 2] {
    f16::from_f32(v).to_le_bytes()
}

fn fp(values: impl IntoIterator<Item = f32>, fp32: bool) -> Vec<u8> {
    let mut bytes = Vec::new();
    for v in values {
        if fp32 {
            bytes.extend(v.to_le_bytes());
        } else {
            bytes.extend(fp16(v));
        }
    }
    bytes
}

// A seeded sequence with positive and negative values. Every call is
// independently reproducible, including across the two packing layouts.
fn samples(n: usize, seed: usize) -> impl Iterator<Item = i32> {
    let mut state = seed as u32;
    (0..n).map(move |_| {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 24) as i32 - 128
    })
}

pub fn signal(n: usize) -> Vec<f32> {
    samples(n, 27).map(|v| v as f32 / 53.0).collect()
}

struct Weights {
    data: Vec<u8>,
    entries: Value,
}

impl Weights {
    fn new() -> Self {
        Self {
            data: Vec::new(),
            entries: json!({}),
        }
    }
    fn insert(
        &mut self,
        key: &str,
        shape: (usize, usize),
        bits: usize,
        group: usize,
        raw: bool,
        bytes: &[u8],
    ) {
        let offset = self.data.len().next_multiple_of(256);
        self.data.resize(offset, 0);
        self.entries[key] = json!({"offset":offset,"rows":shape.0,"cols":shape.1,"raw":raw,
            "group":group,"bits":bits,"bytes":bytes.len()});
        self.data.extend_from_slice(bytes);
    }
    fn save(&mut self, dir: &Pack, name: &str) -> String {
        self.data.resize(self.data.len().next_multiple_of(16384), 0);
        dir.put(name, &self.data)
    }
}
