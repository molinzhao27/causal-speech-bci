//! Deterministic validation-only miniature speech packs, generated in a
//! private temporary directory. No exported checkpoints or Python required.
use bci_types::PackSource;
use flate2::{write::DeflateEncoder, Compression, Crc};
use half::f16;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Write,
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

pub struct Pack(pub PathBuf);
impl Drop for Pack {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
impl Pack {
    pub fn new() -> Self {
        static INDEX: AtomicUsize = AtomicUsize::new(0);
        let name = format!(
            "bci-vk-validation-{}-{}",
            std::process::id(),
            INDEX.fetch_add(1, Ordering::Relaxed)
        );
        let dir = std::env::temp_dir().join(name);
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    pub fn source(&self) -> PackSource {
        PackSource::from_dir(&self.0)
    }
    pub fn write(&self, name: &str, bytes: &[u8]) -> String {
        fs::write(self.0.join(name), bytes).unwrap();
        format!("{:x}", Sha256::digest(bytes))
    }
}
fn raw(iter: impl Iterator<Item = f32>, fp32: bool) -> Vec<u8> {
    if fp32 {
        iter.flat_map(f32::to_le_bytes).collect()
    } else {
        iter.flat_map(|v| f16::from_f32(v).to_le_bytes()).collect()
    }
}
fn wave(i: usize) -> f32 {
    (((i * 173 + i / 19 * 11) % 61) as f32 - 30.) / 512.
}

#[derive(Default)]
struct Npz {
    data: Vec<u8>,
    directory: Vec<u8>,
    members: u16,
}
impl Npz {
    fn add(&mut self, key: &str, shape: &[usize], fp32: bool) {
        let dtype = if fp32 { "<f4" } else { "<f2" };
        let size = shape.iter().product::<usize>();
        let dims = shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let mut header =
            format!("{{'descr': '{dtype}', 'fortran_order': False, 'shape': ({dims},), }}");
        let len = (header.len() + 11).next_multiple_of(64) - 10;
        header.push_str(&" ".repeat(len - header.len() - 1));
        header.push('\n');
        let mut member = b"\x93NUMPY\x01\x00".to_vec();
        member.extend((len as u16).to_le_bytes());
        member.extend(header.bytes());
        member.extend(raw((0..size).map(wave), fp32));
        let mut crc = Crc::new();
        crc.update(&member);
        let mut encoder = DeflateEncoder::new(Vec::new(), Compression::fast());
        encoder.write_all(&member).unwrap();
        let compressed = encoder.finish().unwrap();
        let name = format!("{key}.npy");
        let mut local = [0u8; 30];
        local[..4].copy_from_slice(b"PK\x03\x04");
        local[4] = 20;
        local[8] = 8;
        local[14..18].copy_from_slice(&crc.sum().to_le_bytes());
        local[18..22].copy_from_slice(&(compressed.len() as u32).to_le_bytes());
        local[22..26].copy_from_slice(&(member.len() as u32).to_le_bytes());
        local[26..28].copy_from_slice(&(name.len() as u16).to_le_bytes());
        let mut entry = [0u8; 46];
        entry[..4].copy_from_slice(b"PK\x01\x02");
        entry[4] = 20;
        entry[6..32].copy_from_slice(&local[4..30]);
        entry[42..46].copy_from_slice(&(self.data.len() as u32).to_le_bytes());
        self.directory.extend(entry);
        self.directory.extend(name.bytes());
        self.data.extend(local);
        self.data.extend(name.bytes());
        self.data.extend(compressed);
        self.members += 1;
    }
    fn finish(mut self) -> Vec<u8> {
        let mut end = [0u8; 22];
        end[..4].copy_from_slice(b"PK\x05\x06");
        end[8..10].copy_from_slice(&self.members.to_le_bytes());
        end[10..12].copy_from_slice(&self.members.to_le_bytes());
        end[12..16].copy_from_slice(&(self.directory.len() as u32).to_le_bytes());
        end[16..20].copy_from_slice(&(self.data.len() as u32).to_le_bytes());
        self.data.extend(self.directory);
        self.data.extend(end);
        self.data
    }
}

pub struct Weights {
    pub directory: Value,
    pub bytes: Vec<u8>,
}
impl Weights {
    pub fn new() -> Self {
        Self {
            directory: json!({}),
            bytes: Vec::new(),
        }
    }
    pub fn add(
        &mut self,
        name: &str,
        rows: usize,
        cols: usize,
        bits: usize,
        is_raw: bool,
        bytes: Vec<u8>,
    ) {
        self.bytes.resize(self.bytes.len().next_multiple_of(256), 0);
        self.directory[name] = json!({"offset":self.bytes.len(),"bytes":bytes.len(),"bits":bits,"rows":rows,"cols":cols,"group":0,"raw":is_raw});
        self.bytes.extend(bytes);
    }
    fn speech(&mut self, name: &str, r: usize, c: usize, raw_bits: usize) {
        let data = if name == "smooth" {
            let taps = (0..c)
                .map(|k| (-0.5 * ((k as f32 - 6.) / 1.25).powi(2)).exp())
                .collect::<Vec<_>>();
            let norm = taps.iter().sum::<f32>();
            raw(taps.iter().map(|v| v / norm), raw_bits == 32)
        } else if raw_bits != 0 {
            raw(
                (0..r * c).map(|j| if j < c { 1. } else { 0. }),
                raw_bits == 32,
            )
        } else {
            let stride = c.next_multiple_of(32);
            let values = (0..r * stride).map(|i| if i % stride < c { wave(i) } else { 0. });
            let bias = (0..r).map(|j| {
                if name == "vocab" && j == 4 {
                    5.
                } else {
                    wave(j)
                }
            });
            raw(values.chain(bias), false)
        };
        self.add(
            name,
            r,
            c,
            if raw_bits == 0 { 16 } else { raw_bits },
            raw_bits != 0,
            data,
        );
    }
    pub fn pad(&mut self) {
        self.bytes
            .resize(self.bytes.len().next_multiple_of(16384), 0xa5);
    }
}

fn speech_weights(live: bool, fp32: bool) -> Weights {
    let mut w = Weights::new();
    let d = 64;
    w.speech("vocab", 32, d, 0);
    for stack in ["enc", "dec"] {
        for l in 0..3 {
            for (name, rows, cols, bits) in [
                ("self_ln", 2, d, 16),
                ("qkv", 3 * d, d, 0),
                ("out", d, d, 0),
                ("ff_ln", 2, d, 16),
                ("fc1", 128, d, 0),
                ("fc2", d, 128, 0),
                ("cross_ln", 2, d, 16),
                ("cross_q", d, d, 0),
                ("cross_out", d, d, 0),
            ] {
                if stack == "enc" && name.starts_with("cross") {
                    continue;
                }
                w.speech(&format!("{stack}.{l}.{name}"), rows, cols, bits);
            }
        }
        w.speech(&format!("{stack}.ln"), 2, d, 16);
    }
    w.speech("cross_kv", 6 * d, d, 0);
    let mut pairs = vec![("mid".to_string(), 8, 16)];
    for i in 0..4 {
        pairs.push((format!("down.{i}"), if i == 0 { 128 } else { 8 }, 8));
        pairs.push((format!("refine.{i}"), 16, 8));
        w.speech(
            &format!("up.{i}"),
            if live { 8 } else { 16 },
            if i == 0 { 16 } else { 8 },
            0,
        );
    }
    for (name, cols, rows) in pairs {
        for (i, in_width) in [cols, rows].into_iter().enumerate() {
            w.speech(&format!("{name}.{i}"), rows, in_width * 3, 0);
            w.speech(&format!("{name}.{i}.ln"), 2, rows, 16);
        }
    }
    w.speech("project", d, 8, 0);
    if live {
        w.speech("smooth", 1, 7, if fp32 { 32 } else { 16 });
        w.speech("ctc.ln", 2, d, 16);
        w.speech("ctc", 7, d, 0);
    } else {
        w.speech("smooth", 1, 13, 32);
    }
    w.pad();
    w
}

/// 0 is offline FETTUCCINE, 1 and 2 select the SIRLOIN Metal schema.
pub fn speech(version: u32) -> Pack {
    let live = version != 0;
    let fp32 = version != 1;
    let pack = Pack::new();
    let w = speech_weights(live, fp32);
    let weight_sha = pack.write(
        if live {
            "metal_weights.bin"
        } else {
            "fettuccine_weights.bin"
        },
        &w.bytes,
    );
    let mut sidecars = json!({});
    let alphabet = ('a'..='z')
        .enumerate()
        .map(|(i, c)| (c.to_string(), i))
        .collect::<std::collections::BTreeMap<_, _>>();
    let tok = json!({"prefix_tokens":[27,28],"eos_id":26,"wait_id":if live{29}else{-1},"suppress_tokens":[1,2],"begin_suppress_tokens":[0],
        "tokenizer":{"decoder":{"type":"ByteLevel"},"model":{"vocab":alphabet}}});
    sidecars["tokenizer_meta.json"] =
        json!(pack.write("tokenizer_meta.json", tok.to_string().as_bytes()));
    let order = (0..128).collect::<Vec<_>>();
    let days = json!({"day_ids":[8,3],"channel_order":order,"dtype":if fp32{"<f4"}else{"<f2"}});
    let data = raw(
        (0..2 * 129 * 128).map(|j| {
            let i = j % (129 * 128);
            if i < 128 * 128 {
                if i / 128 == i % 128 {
                    1.
                } else {
                    0.
                }
            } else if j < 129 * 128 {
                wave(i)
            } else {
                -wave(i)
            }
        }),
        fp32,
    );
    sidecars["day_affines.bin"] = json!(pack.write("day_affines.bin", &data));
    let mut a = Npz::default();
    a.add(
        "enc_embed_positions",
        &[if live { 96 } else { 1500 }, 64],
        true,
    );
    a.add("dec_embed_positions", &[160, 64], true);
    if live {
        a.add("mode_embedding", &[2, 64], true);
        if version == 2 {
            a.add("prefix_sink", &[4, 64], true);
        }
        for name in [
            "enc_k_cache",
            "enc_v_cache",
            "cross_k_cache",
            "cross_v_cache",
        ] {
            a.add(name, &[3, 1, 4, 64], false);
        }
    }
    let file = if live {
        "sink_states.npz"
    } else {
        "fettuccine_sidecars.npz"
    };
    sidecars[file] = json!(pack.write(file, &a.finish()));
    let mut root = json!({"schema_version":if live{3}else{1},"is_architecture_stub":true,"checkpoint_sha256":"a".repeat(64),
        "split":"val","val_index_sha256":"b".repeat(64),"in_channels":128,"n_heads":1,"d_model":64,"vocab_size":32,"day_affines":days});
    let mut model = json!({"n_enc_layers":3,"n_dec_layers":3,"quant_mode":"fp16","widths":[8,8,8,8],"tensors":w.directory,
        "weight_bytes":w.bytes.len(),"weight_sha256":weight_sha,"sidecar_sha256":sidecars});
    let merge = |dst: &mut Value, from: Value| {
        dst.as_object_mut()
            .unwrap()
            .extend(from.as_object().unwrap().clone())
    };
    if live {
        merge(
            &mut root,
            json!({"arch_variant":"metal","attn_impl":"flash","functions":[],"quant":"fp16","n_layers":3,
            "chunk_bins":16,"prefix_sink_bins":4,"max_source_positions":96,"neural_capacity":92,"pass2_max_bins":if version==2{92}else{0},
            "prefill_len":16,"cache_size":160}),
        );
        merge(
            &mut model,
            json!({"version":version,"encoder_quant":"fp16","ffn_dim":128,"decoder_ffn_dim":128,"ctc_tap":"encoder",
            "unet_causal_mode":if version==2{"frame_ln_stationary"}else{"frame_ln"},"ctc_classes":7,"blank_id":0,"center_tau":3.4,"lookahead_bins":0}),
        );
        if version == 2 {
            merge(
                &mut model,
                json!({"kv_cache":"q11_0","neural_entry_mode":"single_gelu","quant_overrides":{}}),
            );
        }
        root["metal"] = model;
    } else {
        merge(&mut root, model);
        merge(
            &mut root,
            json!({"condition":"zero_shot","adapter_day":8,"enc_ffn_dim":128,"dec_ffn_dim":128,"capacity_bins":1500,
            "max_target_positions":160,"eval_smooth_sd":1.25,"smooth_taps":13,"group_norm_eps":1e-5,"has_day_input":true,
            "has_latent_adapter":false,"pre_adapter_kind":0,"channel_order":order}),
        );
    }
    pack.write(
        if live {
            "bundle_manifest.json"
        } else {
            "fettuccine_manifest.json"
        },
        root.to_string().as_bytes(),
    );
    pack
}
pub fn spikes(n: usize) -> Vec<f32> {
    (0..128 * n)
        .map(|i| if i / 128 == 5 { -100. } else { wave(i) * 12. })
        .collect()
}
