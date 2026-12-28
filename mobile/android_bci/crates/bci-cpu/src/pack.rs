//! Checked pack directories and SAF sources. No dependence on the session
//! layer or on platform-specific model loaders.
use crate::npz::{floats, read_npz, Npy};
use crate::tokenizer::{QwenTokenizer, WhisperTokenizer};
use crate::{
    bad_pack, ensure_pack, CtcTapMode, DayAffinesSpec, FettuccineManifest,
    FettuccinePreAdapterKind as Kind, KvCacheMode, NeuralEntryMode, PackSource, QuantMode,
    Qwen35Manifest, Result, SirloinManifest, TensorEntry, UnetCausalMode,
};
use memmap2::{Mmap, MmapOptions};
use serde::de::{DeserializeOwned, DeserializeSeed, Error, MapAccess, SeqAccess, Visitor};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::os::fd::FromRawFd;
use std::os::unix::fs::FileExt;

const MIB: usize = 1 << 20;
type Entries = HashMap<String, TensorEntry>;
type Digests = HashMap<String, String>;

// Reject duplicate keys before building typed manifests. In particular, a
// checksum or tensor extent must never silently shadow an earlier definition.
struct Json(usize);
impl<'de> DeserializeSeed<'de> for Json {
    type Value = Value;
    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        d: D,
    ) -> std::result::Result<Value, D::Error> {
        if self.0 >= 96 {
            return Err(D::Error::custom("Too many JSON levels"));
        }
        d.deserialize_any(self)
    }
}
impl<'de> Visitor<'de> for Json {
    type Value = Value;
    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("JSON value")
    }
    fn visit_bool<E: Error>(self, x: bool) -> std::result::Result<Value, E> {
        Ok(x.into())
    }
    fn visit_u64<E: Error>(self, x: u64) -> std::result::Result<Value, E> {
        Ok(x.into())
    }
    fn visit_i64<E: Error>(self, x: i64) -> std::result::Result<Value, E> {
        Ok(x.into())
    }
    fn visit_f64<E: Error>(self, x: f64) -> std::result::Result<Value, E> {
        Ok(x.into())
    }
    fn visit_unit<E: Error>(self) -> std::result::Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_str<E: Error>(self, x: &str) -> std::result::Result<Value, E> {
        Ok(x.into())
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> std::result::Result<Value, A::Error> {
        let mut items = Vec::new();
        while let Some(v) = a.next_element_seed(Json(self.0 + 1))? {
            items.push(v);
        }
        Ok(Value::Array(items))
    }
    fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> std::result::Result<Value, A::Error> {
        let mut items = serde_json::Map::new();
        while let Some(key) = a.next_key::<String>()? {
            if items.contains_key(&key) {
                return Err(A::Error::custom(format!("Duplicate JSON key {key}")));
            }
            items.insert(key, a.next_value_seed(Json(self.0 + 1))?);
        }
        Ok(Value::Object(items))
    }
}

pub(crate) fn parse(bytes: &[u8]) -> Result<Value> {
    let mut de = serde_json::Deserializer::from_slice(bytes);
    Json(0)
        .deserialize(&mut de)
        .and_then(|v| de.end().map(|_| v))
        .map_err(|e| bad_pack(format!("Invalid JSON: {e}")))
}

pub(crate) fn field<T: DeserializeOwned>(object: &Value, key: &str) -> Result<T> {
    let v = object
        .get(key)
        .ok_or_else(|| bad_pack(format!("Missing {key}")))?;
    T::deserialize(v).map_err(|e| bad_pack(format!("Invalid {key}: {e}")))
}

fn is_sha(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

pub(crate) fn sha(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

struct Files<'a>(&'a PackSource);

impl Drop for Files<'_> {
    fn drop(&mut self) {
        if self.0.owns_fds {
            let mut closed = HashSet::new();
            for &fd in self.0.file_fds.values() {
                if fd >= 0 && closed.insert(fd) {
                    // SAFETY: The caller transferred these detached descriptors.
                    // Close each even on malformed input, never retry close().
                    unsafe {
                        libc::close(fd);
                    }
                }
            }
        }
    }
}

impl Files<'_> {
    fn open(&self, name: &str) -> Result<(File, usize)> {
        // All file names originate in this module, never in the manifest.
        let file = if let Some(dir) = &self.0.directory_path {
            ensure_pack(
                !dir.as_os_str().is_empty() && self.0.file_fds.is_empty(),
                "Provide either a pack path or descriptors",
            )?;
            File::open(dir.join(name))?
        } else {
            let &fd = self
                .0
                .file_fds
                .get(name)
                .filter(|&&v| v >= 0)
                .ok_or_else(|| bad_pack(format!("Missing descriptor for {name}")))?;
            // SAFETY: fcntl validates the raw number. File takes ownership of
            // the fresh duplicate only, leaving ownership of the original alone.
            let duplicate = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
            if duplicate < 0 {
                return Err(std::io::Error::last_os_error().into());
            }
            // SAFETY: fcntl returned a newly allocated descriptor above.
            unsafe { File::from_raw_fd(duplicate) }
        };
        let metadata = file.metadata()?;
        ensure_pack(
            !metadata.is_dir() && metadata.len() > 0 && metadata.len() <= isize::MAX as u64,
            "Expected a nonempty seekable pack file",
        )?;
        Ok((file, metadata.len() as usize))
    }

    fn read(&self, name: &str, limit: usize, digest: Option<&str>) -> Result<Vec<u8>> {
        let (file, size) = self.open(name)?;
        ensure_pack(size <= limit, "Oversized pack sidecar")?;
        let mut output = vec![0; size];
        file.read_exact_at(&mut output, 0)?;
        if digest.is_some_and(|d| d != sha(&output)) {
            return Err(bad_pack(format!("SHA-256 mismatch for {name}")));
        }
        Ok(output)
    }

    fn manifest(&self, name: &str) -> Result<Value> {
        parse(&self.read(name, 16 * MIB, None)?)
    }

    fn weights(
        &self,
        name: &str,
        length: u64,
        digest: &str,
        swizzled: Option<&Entries>,
    ) -> Result<WeightBytes> {
        let (file, len) = self.open(name)?;
        ensure_pack(len as u64 == length, "Incorrect packed weight file size")?;
        // Descriptor sources can disappear on card ejection. A failed pread
        // returns an I/O error, whereas touching a lost mapping can SIGBUS.
        if swizzled.is_none() && self.0.directory_path.is_some() && file.metadata()?.is_file() {
            // SAFETY: Files are opened for immutable pack access. The embedding
            // contract keeps the backing file unchanged for the handle lifetime.
            if let Ok(map) = unsafe { MmapOptions::new().len(len).map_copy_read_only(&file) } {
                ensure_pack(
                    sha(&map) == digest,
                    "Packed weights failed SHA-256 verification",
                )?;
                return Ok(WeightBytes::Mapped(map));
            }
        }
        let mut data = Vec::new();
        data.try_reserve_exact(len)
            .map_err(|_| bad_pack("Packed weights do not fit in memory"))?;
        data.resize(len, 0);
        let mut hash = Sha256::new();
        let mut pos = 0;
        let mut read = |mut dst: &mut [u8]| -> Result<()> {
            while !dst.is_empty() {
                let n = dst.len().min(4 * MIB);
                file.read_exact_at(&mut dst[..n], pos)?;
                hash.update(&dst[..n]);
                pos += n as u64;
                dst = &mut dst[n..];
            }
            Ok(())
        };
        // Hash every original byte, including raw tensors and alignment holes.
        // Legacy tiles are scattered directly into a single linear allocation.
        let mut cursor = 0;
        if let Some(entries) = swizzled {
            let mut panel = Vec::new();
            for t in sorted(entries).into_iter().filter(|t| !t.raw) {
                let at = t.offset as usize;
                read(&mut data[cursor..at])?;
                cursor = at + t.bytes as usize;
                let stride = t.bytes as usize / t.rows as usize;
                for start in (0..t.rows as usize).step_by(128) {
                    panel.resize(stride * (t.rows as usize - start).min(128), 0);
                    read(&mut panel)?;
                    unswizzle(&panel, t, start, &mut data[at..cursor]);
                }
            }
        }
        read(&mut data[cursor..])?;
        ensure_pack(
            format!("{:x}", hash.finalize()) == digest,
            "Packed weights failed SHA-256 verification",
        )?;
        Ok(WeightBytes::Linear(data))
    }
}

pub(crate) enum WeightBytes {
    Mapped(Mmap),
    Linear(Vec<u8>),
}
impl std::ops::Deref for WeightBytes {
    type Target = [u8];
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Mapped(m) => m,
            Self::Linear(v) => v,
        }
    }
}

fn sorted(entries: &Entries) -> Vec<&TensorEntry> {
    let mut list: Vec<_> = entries.values().collect();
    list.sort_unstable_by_key(|t| t.offset);
    list
}

fn tile_size(bits: u32) -> Result<usize> {
    match bits {
        4 => Ok(160),
        6 => Ok(224),
        8 => Ok(272),
        16 => Ok(512),
        _ => Err(bad_pack("Unsupported Qwen3.5 matrix precision")),
    }
}

// Inverse of Apple's 8x32 SIMD permutation. W6 stores a nibble plane
// followed by a two-bit plane. Linear W6 has one packed six-bit stream.
fn unswizzle(panel: &[u8], t: &TensorEntry, start: usize, dest: &mut [u8]) {
    const fn lanes() -> [[usize; 32]; 8] {
        let mut indices = [[0; 32]; 8];
        let mut r = 0;
        while r < 8 {
            let mut k = 0;
            while k < 32 {
                indices[r][k] = ((k & 4) << 5)
                    | ((r & 4) << 4)
                    | ((k & 3) << 4)
                    | ((r & 2) << 2)
                    | ((k >> 3) << 1)
                    | (r & 1);
                k += 1;
            }
            r += 1;
        }
        indices
    }
    const LANES: [[usize; 32]; 8] = lanes();
    let groups = t.cols as usize / 32;
    let bits = t.bits as usize;
    let codes = 4 * bits;
    let params = if bits == 8 { 1 } else { 2 };
    let (plane, meta) = dest.split_at_mut(t.rows as usize * groups * codes);
    for (i, tile) in panel.chunks_exact(tile_size(t.bits).unwrap()).enumerate() {
        for (r, lanes) in LANES.iter().enumerate() {
            let group = (start + (i / groups) * 8 + r) * groups + i % groups;
            let row = &mut plane[group * codes..(group + 1) * codes];
            if bits != 16 {
                for j in 0..params {
                    let dst = 2 * (group * params + j);
                    let src = 32 * bits + 2 * ((r / 2 * params + j) * 2 + r % 2);
                    meta[dst..dst + 2].copy_from_slice(&tile[src..src + 2]);
                }
            }
            for (k, &lane) in lanes.iter().enumerate() {
                match bits {
                    16 => row[2 * k..2 * k + 2].copy_from_slice(&tile[2 * lane..2 * lane + 2]),
                    8 => row[k] = tile[lane],
                    _ => {
                        let mut code = (tile[lane / 2] >> (4 * (lane % 2))) & 15;
                        if bits == 6 {
                            code |= ((tile[128 + lane / 4] >> (2 * (lane % 4))) & 3) << 4;
                        }
                        let (byte, shift) = (k * bits / 8, k * bits % 8);
                        row[byte] |= code << shift;
                        if shift + bits > 8 {
                            row[byte + 1] |= code >> (8 - shift);
                        }
                    }
                }
            }
        }
    }
}

fn tensors(root: &Value, size: u64, qwen: bool) -> Result<Entries> {
    let map = root["tensors"]
        .as_object()
        .ok_or_else(|| bad_pack("Missing tensor directory"))?;
    // Large Qwen packs exceed 4 GiB even in W4. Keep the speech limit
    // and bound the largest supported language pack (9B, FP16, untied).
    let limit = if qwen {
        24_u64 << 30
    } else {
        u64::from(u32::MAX)
    };
    ensure_pack(
        !map.is_empty() && map.len() < 4096 && (1..=limit.min(isize::MAX as u64)).contains(&size),
        "Invalid tensor directory or weight size",
    )?;
    let mut entries = HashMap::with_capacity(map.len());
    for (name, e) in map {
        let bits = field(e, "bits")?;
        let t = TensorEntry {
            offset: field(e, "offset")?,
            bytes: field(e, "bytes")?,
            rows: field(e, "rows")?,
            cols: field(e, "cols")?,
            bits,
            raw: if qwen { bits == 0 } else { field(e, "raw")? },
            group: if qwen {
                if matches!(bits, 0 | 16) {
                    0
                } else {
                    32
                }
            } else {
                field(e, "group")?
            },
        };
        ensure_pack(
            (1..=1048576).contains(&t.rows)
                && (1..=65536).contains(&t.cols)
                && t.offset < size
                && t.bytes > 0
                && t.bytes <= size - t.offset
                && t.offset % 256 == 0,
            "Tensor out of range",
        )?;
        let (rows, cols) = (u64::from(t.rows), u64::from(t.cols));
        let bytes = if t.raw {
            ensure_pack(
                t.group == 0 && (qwen || matches!(bits, 16 | 32)),
                "Invalid raw tensor",
            )?;
            rows * cols * if bits == 16 { 2 } else { 4 }
        } else if qwen {
            ensure_pack(rows % 8 == 0 && cols % 32 == 0, "Invalid Qwen tile extent")?;
            rows / 8 * (cols / 32) * tile_size(bits)? as u64
        } else {
            let stride = cols.next_multiple_of(32);
            let group = match bits {
                4 | 6 => 32,
                8 => stride,
                16 => 0,
                _ => return Err(bad_pack("Invalid matrix precision")),
            };
            ensure_pack(t.group as u64 == group, "Invalid quantization group")?;
            rows * (stride * bits as u64 / 8 + (4 * stride).checked_div(group).unwrap_or(0) + 2)
        };
        if t.bytes != bytes {
            return Err(bad_pack(format!("Invalid tensor bytes for {name}")));
        }
        entries.insert(name.clone(), t);
    }
    let mut end = 0u64;
    for t in sorted(&entries) {
        ensure_pack(
            t.offset == end.next_multiple_of(256),
            "Unexpected tensor alignment or overlap",
        )?;
        end = t.offset + t.bytes;
    }
    ensure_pack(
        size == end.next_multiple_of(16384),
        "Invalid packed weight page padding",
    )?;
    Ok(entries)
}

fn physical_order(c: u32) -> Vec<u32> {
    let mut order = Vec::with_capacity(c as usize);
    for start in (0..c / 2).step_by(64) {
        for side in [0, c / 2] {
            for i in start..start + 64 {
                let electrode = match (c, i) {
                    (256, 0..=63) => i + 32,
                    (256, 64..=95) => i - 64,
                    _ => i,
                };
                order.push(side + electrode);
            }
        }
    }
    order
}

fn day_spec(obj: &Value, channels: u32) -> Result<DayAffinesSpec> {
    let days = DayAffinesSpec {
        day_ids: field(obj, "day_ids")?,
        channel_order: field(obj, "channel_order")?,
        fp32: obj["dtype"] == "<f4",
    };
    ensure_pack(
        !days.day_ids.is_empty()
            && days.day_ids.len() <= 4096
            && days.day_ids.iter().all(|&v| v >= 0)
            && days.day_ids.iter().collect::<HashSet<_>>().len() == days.day_ids.len()
            && days.channel_order == physical_order(channels)
            && (days.fp32 || obj["dtype"] == "<f2"),
        "Invalid physical array order, recording days or affine dtype",
    )?;
    Ok(days)
}

pub(crate) struct SpeechPack<M> {
    pub manifest: M,
    pub tables: SpeechTables,
    pub weights: WeightBytes,
}

pub(crate) struct SpeechTables {
    pub enc_pos: Vec<f32>,
    pub dec_pos: Vec<f32>,
    pub days: Vec<f32>,
    pub tokens: WhisperTokenizer,
    pub live: Option<LiveTables>,
}

pub(crate) struct LiveTables {
    pub modes: Vec<f32>,
    pub prefix: Vec<f32>,
    // Cache seeds are stored once in [layer, time, K/V, head, channel] order.
    pub encoder_seed: Vec<f32>,
    pub cross_seed: Vec<f32>,
}

struct Speech {
    schema: u32,
    checkpoint: String,
    index: String,
    stub: bool,
    d: u32,
    heads: u32,
    enc: u32,
    dec: u32,
    enc_ff: u32,
    dec_ff: u32,
    channels: u32,
    vocab: u32,
    widths: Vec<u32>,
    quant: QuantMode,
    entries: Entries,
    size: u64,
    hash: String,
    digests: Digests,
}

enum Profile<'a> {
    Live {
        overrides: &'a HashMap<String, u32>,
        classes: u32,
        fp32: bool,
    },
    Offline {
        pre: Kind,
        latent: bool,
    },
}

impl Speech {
    fn parse(root: &Value, spec: &Value, live: bool) -> Result<Self> {
        let size = field(spec, "weight_bytes")?;
        let s = Self {
            schema: field(root, "schema_version")?,
            index: field(root, "val_index_sha256")?,
            checkpoint: field(root, "checkpoint_sha256")?,
            stub: field(root, "is_architecture_stub")?,
            d: field(root, "d_model")?,
            heads: field(root, "n_heads")?,
            enc: field(spec, "n_enc_layers")?,
            dec: field(spec, "n_dec_layers")?,
            enc_ff: field(spec, if live { "ffn_dim" } else { "enc_ffn_dim" })?,
            dec_ff: field(
                spec,
                if live {
                    "decoder_ffn_dim"
                } else {
                    "dec_ffn_dim"
                },
            )?,
            channels: field(root, "in_channels")?,
            vocab: field(root, "vocab_size")?,
            widths: field(spec, "widths")?,
            quant: QuantMode::from_str_name(spec["quant_mode"].as_str().unwrap_or(""))?,
            entries: tensors(spec, size, false)?,
            size,
            hash: field(spec, "weight_sha256")?,
            digests: field(spec, "sidecar_sha256")?,
        };
        ensure_pack(
            root["split"] == "val" && is_sha(&s.index),
            "Expected split=val with a valid val_index_sha256",
        )?;
        ensure_pack(
            s.schema == if live { 3 } else { 1 }
                && is_sha(&s.hash)
                && !s.checkpoint.is_empty()
                && (2..=2048).contains(&s.d)
                && s.d % 2 == 0
                && s.d.checked_rem(s.heads) == Some(0)
                && s.d / s.heads <= 256
                && (1..=32).contains(&s.enc)
                && (1..=64).contains(&s.dec)
                && (1..=16384).contains(&s.enc_ff)
                && (1..=16384).contains(&s.dec_ff)
                && matches!(s.channels, 128 | 256 | 512)
                && (4..=131072).contains(&s.vocab)
                && (1..=4).contains(&s.widths.len())
                && s.widths.iter().all(|w| (1..=4096).contains(w))
                && s.digests.values().all(|v| is_sha(v)),
            "Invalid speech geometry, digest or schema",
        )?;
        Ok(s)
    }

    fn verify(&self, profile: Profile<'_>) -> Result<()> {
        let mut checked = 0;
        let d = self.d;
        let mut tensor = |key: &str, rows: u32, cols: u32, raw: u32| -> Result<()> {
            let t = self
                .entries
                .get(key)
                .ok_or_else(|| bad_pack(format!("Missing tensor {key}")))?;
            let default_bits = if self.quant == QuantMode::MixedW4W6 {
                if key.ends_with(".fc1") || key.ends_with(".fc2") {
                    4
                } else {
                    6
                }
            } else {
                self.quant as u32
            };
            let bits = if raw != 0 {
                raw
            } else if key == "ctc" {
                16
            } else if let Profile::Live { overrides, .. } = profile {
                overrides.get(key).copied().unwrap_or(default_bits)
            } else {
                default_bits
            };
            if (t.rows, t.cols, t.raw, t.bits) != (rows, cols, raw != 0, bits) {
                return Err(bad_pack(format!("Bad shape or precision for {key}")));
            }
            checked += 1;
            Ok(())
        };
        tensor("vocab", self.vocab, d, 0)?;
        for (kind, layers, ff) in [
            ("dec", self.dec, self.dec_ff),
            ("enc", self.enc, self.enc_ff),
        ] {
            for i in 0..layers {
                let p = format!("{kind}.{i}.");
                tensor(&format!("{p}self_ln"), 2, d, 16)?;
                tensor(&format!("{p}qkv"), 3 * d, d, 0)?;
                tensor(&format!("{p}out"), d, d, 0)?;
                if kind == "dec" {
                    tensor(&format!("{p}cross_ln"), 2, d, 16)?;
                    tensor(&format!("{p}cross_q"), d, d, 0)?;
                    tensor(&format!("{p}cross_out"), d, d, 0)?;
                }
                tensor(&format!("{p}ff_ln"), 2, d, 16)?;
                tensor(&format!("{p}fc1"), ff, d, 0)?;
                tensor(&format!("{p}fc2"), d, ff, 0)?;
            }
            tensor(&format!("{kind}.ln"), 2, d, 16)?;
        }
        tensor("cross_kv", 2 * d * self.dec, d, 0)?;
        let mut ch = self.channels;
        let mut blocks = Vec::new();
        for (i, &w) in self.widths.iter().enumerate() {
            blocks.push((format!("down.{i}"), ch, w));
            ch = w;
        }
        blocks.push(("mid".into(), ch, 2 * ch));
        ch *= 2;
        for (i, &w) in self.widths.iter().rev().enumerate() {
            let up = if matches!(profile, Profile::Live { .. }) {
                w
            } else {
                2 * w
            };
            tensor(&format!("up.{i}"), up, ch, 0)?;
            blocks.push((format!("refine.{i}"), 2 * w, w));
            ch = w;
        }
        for (p, c, w) in blocks {
            for (i, input) in [c, w].into_iter().enumerate() {
                tensor(&format!("{p}.{i}"), w, 3 * input, 0)?;
                tensor(&format!("{p}.{i}.ln"), 2, w, 16)?;
            }
        }
        tensor("project", d, ch, 0)?;
        match profile {
            Profile::Live { classes, fp32, .. } => {
                tensor("smooth", 1, 7, if fp32 { 32 } else { 16 })?;
                tensor("ctc.ln", 2, d, 16)?;
                tensor("ctc", classes, d, 0)?;
            }
            Profile::Offline { pre, latent } => {
                tensor("smooth", 1, 13, 32)?;
                for (name, kind, c) in [
                    ("pre_adapter", pre, self.channels),
                    (
                        "latent_adapter",
                        if latent { Kind::Dense } else { Kind::None },
                        d,
                    ),
                ] {
                    if kind == Kind::None {
                        continue;
                    }
                    tensor(
                        &format!("{name}.weight"),
                        c,
                        if kind == Kind::Dense { c } else { 128 },
                        32,
                    )?;
                    for suffix in ["gain", "bias"] {
                        let key = format!("{name}.{suffix}");
                        if self.entries.contains_key(&key) {
                            tensor(&key, 1, c, 32)?;
                        }
                    }
                }
            }
        }
        ensure_pack(
            checked == self.entries.len(),
            "Extraneous speech pack tensors",
        )
    }

    fn tables(
        &self,
        files: &Files<'_>,
        days: &DayAffinesSpec,
        source: u32,
        target: u32,
        sink: u32,
        pass2: bool,
    ) -> Result<SpeechTables> {
        let live = sink != 0;
        let read = |name: &str, limit| {
            let digest = self
                .digests
                .get(name)
                .ok_or_else(|| bad_pack(format!("Missing checksum for {name}")))?;
            files.read(name, limit, Some(digest))
        };
        let affine = if days.day_ids.is_empty() {
            Vec::new()
        } else {
            let expected =
                days.day_ids.len() * 129 * self.channels as usize * if days.fp32 { 4 } else { 2 };
            let bytes = read("day_affines.bin", expected.min(512 * MIB))?;
            ensure_pack(bytes.len() == expected, "Wrong day_affines.bin extent")?;
            floats(&bytes, days.fp32)?
        };
        ensure_pack(
            self.digests.len() == 2 + usize::from(!affine.is_empty()),
            "Unexpected speech sidecar list",
        )?;
        let name = if live {
            "sink_states.npz"
        } else {
            "fettuccine_sidecars.npz"
        };
        let arrays = read_npz(&read(name, 512 * MIB)?)?;
        let get = |key: &str| -> Result<&Npy> {
            arrays
                .get(key)
                .ok_or_else(|| bad_pack(format!("Missing sidecar array {key}")))
        };
        let d = self.d as usize;
        let table = |key: &str, rows: u32| -> Result<Vec<f32>> {
            let a = get(key)?;
            ensure_pack(
                a.dtype == "<f4"
                    && a.shape.len() == 2
                    && a.shape[0] >= rows as usize
                    && a.shape[1] == d,
                "Invalid position table",
            )?;
            a.floats()
        };
        let meta = read("tokenizer_meta.json", 64 * MIB)?;
        let decoder = if let Some(t) = arrays.get("byte_decoder") {
            ensure_pack(
                t.dtype == "|u1" && t.shape.len() == 1,
                "Invalid byte_decoder dtype",
            )?;
            &t.bytes[..]
        } else {
            &[]
        };
        let tokens = WhisperTokenizer::load(&meta, decoder, self.vocab, live)?;
        ensure_pack(
            tokens.prefix.len() < target as usize,
            "No room for lexical tokens",
        )?;
        let live = if live {
            let heads = self.heads as usize;
            let width = d / heads;
            let n = sink as usize;
            let seed = |kind: &str, layers: usize| -> Result<Vec<f32>> {
                let mut result = Vec::new();
                for (index, kv) in ["k", "v"].iter().enumerate() {
                    let a = get(&format!("{kind}_{kv}_cache"))?;
                    ensure_pack(
                        a.dtype == "<f2" && a.shape == [layers, heads, n, width],
                        "Invalid pinned KV seed",
                    )?;
                    let values = a.floats()?;
                    result.resize(values.len() * 2, 0.0);
                    for (src, chunk) in values.chunks_exact(width).enumerate() {
                        let layer = src / (n * heads);
                        let h = src / n % heads;
                        let dst = ((layer * n + src % n) * 2 + index) * d + h * width;
                        result[dst..dst + width].copy_from_slice(chunk);
                    }
                }
                Ok(result)
            };
            let prefix = if pass2 {
                let a = get("prefix_sink")?;
                ensure_pack(
                    a.dtype == "<f4" && a.shape == [n, d],
                    "Invalid revision prefix",
                )?;
                a.floats()?
            } else {
                Vec::new()
            };
            Some(LiveTables {
                modes: table("mode_embedding", 2)?,
                prefix,
                encoder_seed: seed("enc", self.enc as usize)?,
                cross_seed: seed("cross", self.dec as usize)?,
            })
        } else {
            None
        };
        Ok(SpeechTables {
            enc_pos: table("enc_embed_positions", source)?,
            dec_pos: table("dec_embed_positions", target)?,
            days: affine,
            tokens,
            live,
        })
    }
}

pub(crate) fn sirloin(source: &PackSource) -> Result<SpeechPack<SirloinManifest>> {
    let files = Files(source);
    let root = files.manifest("bundle_manifest.json")?;
    let spec = &root["metal"];
    let s = Speech::parse(&root, spec, true)?;
    let version: u32 = field(spec, "version")?;
    let chunk: u32 = field(&root, "chunk_bins")?;
    let sink: u32 = field(&root, "prefix_sink_bins")?;
    let capacity: u32 = field(&root, "max_source_positions")?;
    let neural: u32 = field(&root, "neural_capacity")?;
    let pass2: u32 = field(&root, "pass2_max_bins")?;
    let prefill: u32 = field(&root, "prefill_len")?;
    let cache: u32 = field(&root, "cache_size")?;
    let classes: u32 = field(spec, "ctc_classes")?;
    let blank: u32 = field(spec, "blank_id")?;
    let tau: f32 = field(spec, "center_tau")?;
    let days = day_spec(&root["day_affines"], s.channels)?;
    ensure_pack(
        root["arch_variant"] == "metal"
            && root["attn_impl"] == "flash"
            && (root["functions"].as_object().is_some_and(|o| o.is_empty())
                || root["functions"].as_array().is_some_and(|a| a.is_empty()))
            && spec["quant_mode"] == root["quant"]
            && spec["encoder_quant"] == root["quant"]
            && s.enc == field::<u32>(&root, "n_layers")?
            && field::<u32>(spec, "lookahead_bins")? == 0
            && (root.get("lookahead_bins").is_none()
                || field::<u32>(&root, "lookahead_bins")? == 0)
            && chunk == 16
            && (1..=16).contains(&sink)
            && (sink + 16..=32768).contains(&capacity)
            && neural == capacity - sink
            && (pass2 == 0 || (version == 2 && pass2 == neural))
            && prefill > 0
            && prefill <= cache
            && cache <= 2048
            && classes <= 4096
            && blank < classes
            && tau.is_finite()
            && tau >= 0.0
            && 2 * capacity as u64 * s.d as u64 * s.enc.max(s.dec) as u64 <= (1u64 << 32),
        "Invalid standalone SIRLOIN geometry or noncausal pack",
    )?;
    let unet = match spec["unet_causal_mode"].as_str() {
        Some("frame_ln_stationary") => UnetCausalMode::FrameLnStationary,
        Some("frame_ln") => UnetCausalMode::FrameLn,
        _ => return Err(bad_pack("Unsupported causal U-Net")),
    };
    let entry = match spec.get("neural_entry_mode") {
        None => NeuralEntryMode::DoubleGelu,
        Some(v) if v == "double_gelu" => NeuralEntryMode::DoubleGelu,
        Some(v) if v == "single_gelu" => NeuralEntryMode::SingleGelu,
        _ => return Err(bad_pack("Unsupported neural entry")),
    };
    let tap = match spec["ctc_tap"].as_str() {
        Some("adapter") => CtcTapMode::Adapter,
        Some("encoder") => CtcTapMode::Encoder,
        _ => return Err(bad_pack("Unsupported CTC tap")),
    };
    let (kv, overrides) = if version == 1 {
        ensure_pack(
            spec.get("kv_cache").is_none()
                && spec.get("quant_overrides").is_none()
                && s.quant != QuantMode::MixedW4W6
                && !days.fp32,
            "Invalid Metal v1 profile",
        )?;
        (KvCacheMode::Fp16, HashMap::new())
    } else {
        ensure_pack(version == 2, "Unsupported Metal version")?;
        let kv = KvCacheMode::from_str_name(spec["kv_cache"].as_str().unwrap_or(""))?;
        ensure_pack(
            !matches!(kv, KvCacheMode::Q11_0 | KvCacheMode::Q8CrossBlocks) || s.d / s.heads == 64,
            "Q11 and grouped cross KV require 64-wide heads",
        )?;
        let overrides: HashMap<String, u32> = field(spec, "quant_overrides")?;
        for (key, bits) in &overrides {
            ensure_pack(
                key != "ctc"
                    && s.entries.get(key).is_some_and(|t| !t.raw)
                    && matches!(bits, 4 | 6 | 8 | 16),
                "Invalid quantization override",
            )?;
        }
        (kv, overrides)
    };
    if let Some(size) = root["calibration"].get("packed_bytes") {
        ensure_pack(
            size.as_u64() == Some(s.size),
            "Calibration packed_bytes does not match weight size",
        )?;
    }
    s.verify(Profile::Live {
        overrides: &overrides,
        classes,
        fp32: days.fp32,
    })?;
    let tables = s.tables(&files, &days, capacity, cache, sink, pass2 > 0)?;
    let weights = files.weights("metal_weights.bin", s.size, &s.hash, None)?;
    let manifest = SirloinManifest {
        schema_version: s.schema,
        metal_version: version,
        split: "val".into(),
        checkpoint_sha256: s.checkpoint,
        val_index_sha256: s.index,
        is_architecture_stub: s.stub,
        d_model: s.d,
        n_enc_layers: s.enc,
        n_dec_layers: s.dec,
        n_heads: s.heads,
        enc_ffn_dim: s.enc_ff,
        dec_ffn_dim: s.dec_ff,
        in_channels: s.channels,
        chunk_bins: chunk,
        prefix_sink_bins: sink,
        max_source_positions: capacity,
        neural_capacity: neural,
        pass2_max_bins: pass2,
        prefill_len: prefill,
        cache_size: cache,
        vocab_size: s.vocab,
        quant_mode: s.quant,
        kv_cache: kv,
        unet_causal_mode: unet,
        neural_entry_mode: entry,
        ctc_tap: tap,
        ctc_classes: classes,
        blank_id: blank,
        center_tau: tau,
        lookahead_bins: 0,
        widths: s.widths,
        fp32_preprocess: days.fp32,
        day_affines: days,
        quant_overrides: overrides,
        tensors: s.entries,
        weight_bytes: s.size,
        weight_sha256: s.hash,
        sidecar_sha256: s.digests,
    };
    Ok(SpeechPack {
        manifest,
        weights,
        tables,
    })
}

pub(crate) fn fettuccine(source: &PackSource) -> Result<SpeechPack<FettuccineManifest>> {
    let files = Files(source);
    let root = files.manifest("fettuccine_manifest.json")?;
    let s = Speech::parse(&root, &root, false)?;
    let capacity: u32 = field(&root, "capacity_bins")?;
    let target: u32 = field(&root, "max_target_positions")?;
    let condition = field(&root, "condition")?;
    let sd: f32 = field(&root, "eval_smooth_sd")?;
    let taps: u32 = field(&root, "smooth_taps")?;
    let eps: f32 = field(&root, "group_norm_eps")?;
    let has_day = field(&root, "has_day_input")?;
    let latent = field(&root, "has_latent_adapter")?;
    let order: Vec<u32> = field(&root, "channel_order")?;
    let pre = match field::<u32>(&root, "pre_adapter_kind")? {
        0 => Kind::None,
        1 => Kind::BlockDiagonal128,
        2 => Kind::Dense,
        _ => return Err(bad_pack("Unsupported FETTUCCINE pre-adapter kind")),
    };
    let adapter_day = root
        .get("adapter_day")
        .map(|_| field::<i32>(&root, "adapter_day"))
        .transpose()?;
    ensure_pack(
        capacity == 1500
            && (1..=4096).contains(&target)
            && taps == 13
            && sd == 1.25
            && eps == 1e-5
            && s.widths.len() == 4
            && order == physical_order(s.channels)
            && !adapter_day.is_some_and(|v| v < 0),
        "Invalid offline FETTUCCINE pack",
    )?;
    let days = if has_day {
        day_spec(&root["day_affines"], s.channels)?
    } else {
        DayAffinesSpec::default()
    };
    s.verify(Profile::Offline { pre, latent })?;
    let tables = s.tables(&files, &days, capacity, target, 0, false)?;
    let weights = files.weights("fettuccine_weights.bin", s.size, &s.hash, None)?;
    let manifest = FettuccineManifest {
        schema_version: s.schema,
        split: "val".into(),
        checkpoint_sha256: s.checkpoint,
        val_index_sha256: s.index,
        condition,
        is_architecture_stub: s.stub,
        adapter_day,
        d_model: s.d,
        n_enc_layers: s.enc,
        n_dec_layers: s.dec,
        n_heads: s.heads,
        enc_ffn_dim: s.enc_ff,
        dec_ffn_dim: s.dec_ff,
        in_channels: s.channels,
        capacity_bins: capacity,
        max_target_positions: target,
        vocab_size: s.vocab,
        eval_smooth_sd: sd,
        smooth_taps: taps,
        group_norm_eps: eps,
        widths: s.widths,
        quant_mode: s.quant,
        has_day_input: has_day,
        has_latent_adapter: latent,
        pre_adapter_kind: pre,
        channel_order: order,
        day_affines: days,
        tensors: s.entries,
        weight_bytes: s.size,
        weight_sha256: s.hash,
        sidecar_sha256: s.digests,
    };
    Ok(SpeechPack {
        manifest,
        weights,
        tables,
    })
}

pub(crate) struct QwenPack {
    pub manifest: Qwen35Manifest,
    pub weights: WeightBytes,
    pub tokens: QwenTokenizer,
}

fn check_qwen(m: &Qwen35Manifest) -> Result<()> {
    let tiny = !m.is_olmo2()
        && (m.hidden, m.intermediate, m.vocabulary, m.num_layers) == (64, 128, 320, 2);
    let full = matches!(
        (
            m.model_name.as_str(),
            m.hidden,
            m.intermediate,
            m.num_layers
        ),
        ("Qwen/Qwen3.5-0.8B-Base", 1024, 3584, 24)
            | ("Qwen/Qwen3.5-2B-Base", 2048, 6144, 24)
            | ("Qwen/Qwen3.5-4B-Base", 2560, 9216, 32)
            | ("Qwen/Qwen3.5-9B-Base", 4096, 12288, 32)
    ) && m.vocabulary == 248320;
    ensure_pack(
        (tiny || full)
            && m.group_size == 32
            && !m.revision.is_empty()
            && is_sha(&m.weight_sha256)
            && is_sha(&m.tokenizer_sha256),
        "Unsupported Qwen geometry or digest",
    )?;
    let mut count = 0;
    let mut check = |key: &str, rows: u32, cols: u32, raw: bool| -> Result<()> {
        if !m
            .tensors
            .get(key)
            .is_some_and(|t| (t.rows, t.cols, t.raw) == (rows, cols, raw))
        {
            return Err(bad_pack(format!("Wrong Qwen shape for {key}")));
        }
        count += 1;
        Ok(())
    };
    check("vocab", m.vocabulary, m.hidden, false)?;
    if m.hidden == 4096 {
        check("lm_head", m.vocabulary, m.hidden, false)?;
    }
    check("norm", 1, m.hidden, true)?;
    for (i, kind) in m.layer_types.iter().enumerate() {
        let delta = if tiny { i == 0 } else { i % 4 != 3 };
        ensure_pack(
            kind == if delta {
                "linear_attention"
            } else {
                "full_attention"
            },
            "Invalid Qwen layer order",
        )?;
        check(&format!("{i}.pre"), 1, m.hidden, true)?;
        check(&format!("{i}.post"), 1, m.hidden, true)?;
        check(
            &format!("{i}.in"),
            if delta {
                m.linear_in_dim()
            } else {
                m.gqa_in_dim()
            },
            m.hidden,
            false,
        )?;
        check(&format!("{i}.out"), m.hidden, m.attn_out_dim(), false)?;
        if delta {
            check(&format!("{i}.ab"), m.linear_ab_rows(), m.hidden, true)?;
            check(&format!("{i}.conv"), 4, m.linear_qkv_dim(), true)?;
            check(&format!("{i}.gate"), 1, m.linear_gate_len(), true)?;
        } else {
            check(&format!("{i}.qk"), 1, 2 * m.head_dim(), true)?;
        }
        check(&format!("{i}.ff"), 2 * m.intermediate, m.hidden, false)?;
        check(&format!("{i}.down"), m.hidden, m.intermediate, false)?;
    }
    ensure_pack(count == m.tensors.len(), "Extraneous Qwen weights")
}

pub(crate) fn qwen(source: &PackSource) -> Result<QwenPack> {
    let files = Files(source);
    if bci_core::olmo2::detected(source) {
        let manifest = bci_core::olmo2::manifest(&files.manifest(bci_core::olmo2::MANIFEST)?)?;
        let meta = files.read(
            "olmo2_tokenizer.json",
            4 * MIB,
            Some(&manifest.tokenizer_sha256),
        )?;
        let tokens = QwenTokenizer::load(&meta, manifest.vocabulary)?;
        let weights = files.weights(
            "olmo2_weights.bin",
            manifest.weight_bytes,
            &manifest.weight_sha256,
            None,
        )?;
        return Ok(QwenPack {
            manifest,
            weights,
            tokens,
        });
    }
    let root = files.manifest("qwen35_manifest.json")?;
    let schema: u32 = field(&root, "schema")?;
    ensure_pack(
        (schema == 1 && (root.get("layout").is_none() || root["layout"] == "metal_simd"))
            || (schema == 2 && root["layout"] == "linear"),
        "Invalid Qwen3.5 schema or layout",
    )?;
    let split = schema == 2 || root.get("split").is_some();
    ensure_pack(
        !split || root["split"] == "val",
        "Expected a validation Qwen3.5 pack",
    )?;
    let index = if split || root.get("val_index_sha256").is_some() {
        let index: String = field(&root, "val_index_sha256")?;
        ensure_pack(is_sha(&index), "Invalid Qwen validation digest")?;
        Some(index)
    } else {
        None
    };
    let layer_types: Vec<String> = field(&root, "layerTypes")?;
    let weight_bytes = field(&root, "weightBytes")?;
    let manifest = Qwen35Manifest {
        schema,
        model_name: field(&root, "modelName")?,
        revision: field(&root, "revision")?,
        hidden: field(&root, "hidden")?,
        intermediate: field(&root, "intermediate")?,
        vocabulary: field(&root, "vocabulary")?,
        group_size: field(&root, "groupSize")?,
        num_layers: layer_types.len() as u32,
        layer_types,
        tensors: tensors(&root, weight_bytes, true)?,
        weight_bytes,
        weight_sha256: field(&root, "weightSHA256")?,
        tokenizer_sha256: field(&root, "tokenizerSHA256")?,
        val_index_sha256: index,
        refine: field(&root, "refine")?,
    };
    // Older packs omit the head counts. If supplied, they must agree
    // with the model and tensor layout, including grouped DeltaNet heads.
    for (field, expected) in [
        ("headDim", manifest.head_dim()),
        ("linearKeyHeadDim", 128),
        ("linearValueHeadDim", 128),
        ("linearNumKeyHeads", manifest.linear_num_key_heads()),
        ("linearNumValueHeads", manifest.linear_num_value_heads()),
        ("numAttentionHeads", manifest.num_attention_heads()),
        ("numKeyValueHeads", manifest.num_key_value_heads()),
    ] {
        ensure_pack(
            root.get(field).is_none_or(|value| value == expected),
            "Qwen head count mismatch",
        )?;
    }
    ensure_pack(
        root.get("tieWordEmbeddings")
            .is_none_or(|value| value == (manifest.hidden != 4096)),
        "Qwen embedding tying mismatch",
    )?;
    check_qwen(&manifest)?;
    let meta = files.read(
        "qwen35_tokenizer.json",
        64 * MIB,
        Some(&manifest.tokenizer_sha256),
    )?;
    let tokens = QwenTokenizer::load(&meta, manifest.vocabulary)?;
    let weights = files.weights(
        "qwen35_weights.bin",
        weight_bytes,
        &manifest.weight_sha256,
        (schema == 1).then_some(&manifest.tensors),
    )?;
    Ok(QwenPack {
        manifest,
        weights,
        tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Seek, SeekFrom};
    use std::os::fd::AsRawFd;

    #[test]
    fn strict_json_and_physical_order() {
        assert!(parse(br#"{"a":{"x":3,"x":4}}"#).is_err());
        assert!(parse(br#"{"split":"val"}{}"#).is_err());
        assert!(parse(&[b'['; 100]).is_err());
        let order = physical_order(256);
        assert_eq!(&order[..64], &(32..96).collect::<Vec<_>>());
        assert_eq!(&order[64..128], &(160..224).collect::<Vec<_>>());
        assert_eq!(&order[128..160], &(0..32).collect::<Vec<_>>());
        assert_eq!(&order[160..192], &(96..128).collect::<Vec<_>>());
        for c in [128, 256, 512] {
            let mut perm = physical_order(c);
            perm.sort_unstable();
            assert_eq!(perm, (0..c).collect::<Vec<_>>());
        }
    }

    #[test]
    fn regular_file_descriptors_load_owned_weights() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
        let file = File::open(path).unwrap();
        let data = std::fs::read(path).unwrap();
        let mut source = PackSource::default();
        source.file_fds.insert("weights".into(), file.as_raw_fd());
        let weights = Files(&source)
            .weights("weights", data.len() as u64, &sha(&data), None)
            .unwrap();
        assert!(matches!(weights, WeightBytes::Linear(_)));
        assert_eq!(&*weights, data);
    }

    #[test]
    fn borrowed_and_transferred_fds_on_failure() {
        let mut f = File::open(concat!(env!("CARGO_MANIFEST_DIR"), "/src/pack.rs")).unwrap();
        f.seek(SeekFrom::Start(7)).unwrap();
        let mut src = PackSource::default();
        src.file_fds
            .insert("bundle_manifest.json".into(), f.as_raw_fd());
        assert!(sirloin(&src).is_err());
        assert_eq!(f.stream_position().unwrap(), 7);
        // Avoid racing other parallel tests opening new low-numbered files.
        // SAFETY: Duplicate this live file into the transferred descriptor set.
        let fd = unsafe { libc::fcntl(f.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 128) };
        assert!(fd >= 128);
        src.file_fds.insert("bundle_manifest.json".into(), fd);
        src.file_fds.insert("duplicate".into(), fd);
        src.owns_fds = true;
        assert!(sirloin(&src).is_err());
        // SAFETY: F_GETFD checks the raw number without assuming ownership.
        assert_eq!(unsafe { libc::fcntl(fd, libc::F_GETFD) }, -1);
    }

    #[test]
    fn reject_overlapping_or_misclassified_tensor_data() {
        let mut spec = serde_json::json!({"tensors":{
            "w":{"offset":0,"rows":1,"cols":31,"raw":false,"bits":8,"group":32,"bytes":38},
            "b":{"offset":256,"rows":2,"cols":1,"raw":true,"bits":16,"group":0,"bytes":4}
        }});
        assert!(tensors(&spec, 16384, false).is_ok());
        assert!(tensors(&spec, 16385, false).is_err());
        spec["tensors"]["b"]["offset"] = 0.into();
        assert!(tensors(&spec, 16384, false).is_err());
        spec["tensors"]["b"]["offset"] = 256.into();
        spec["tensors"]["w"]["raw"] = true.into();
        assert!(tensors(&spec, 16384, false).is_err());
    }
}
