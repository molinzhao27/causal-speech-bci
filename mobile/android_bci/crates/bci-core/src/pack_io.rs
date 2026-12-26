//! Immutable, hash-checked Android SAF and POSIX model packs.
//!
//! Pass a borrowed PackSource or a PackReader. Detached handles are adopted
//! once via PackReader::from_owned_fds (or from_raw_source at the JNI boundary).
//! As with other file mappings, publish updates by replacing the pack. Never
//! modify or truncate a mapped weight file during the lifetime of the model.
#![forbid(unsafe_code)]

use crate::json::{field, optional, parse};
use crate::npz::{decode_floats, read_npz, NpzArchive};
use crate::{invalid, mmap, pack_error, require, sha256, Qwen35Tokenizer, WhisperTokenizer};
use bci_types::*;
use memmap2::Mmap;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::ops::Deref;
use std::os::fd::{AsRawFd, OwnedFd};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::PathBuf;
use std::sync::Arc;

mod manifest;
pub use manifest::{parse_fettuccine_manifest, parse_qwen35_manifest, parse_sirloin_manifest};

const MIB: usize = 1024 * 1024;
type Tensors = HashMap<String, TensorEntry>;
type Digests = HashMap<String, String>;

#[derive(Clone, Debug)]
pub struct PackReader {
    directory: Option<PathBuf>,
    files: HashMap<String, Arc<File>>,
    allow_mapping: bool,
}

impl PackReader {
    /// Duplicate borrowed SAF descriptors so callers can close their copy.
    /// A cloneable raw integer cannot soundly transfer ownership in safe Rust.
    pub fn new(source: &PackSource) -> Result<Self> {
        if source.owns_fds && !source.file_fds.is_empty() {
            return Err(invalid(
                "adopt detached FDs once with PackReader::from_raw_source or from_owned_fds",
            ));
        }
        let files = source
            .file_fds
            .iter()
            .map(|(name, &fd)| {
                let file = File::from(mmap::duplicate(fd)?);
                Ok((name.clone(), Arc::new(file)))
            })
            .collect::<Result<_>>()?;
        Self::from_files(source.directory_path.clone(), files)
    }

    pub fn from_owned_fds(files: HashMap<String, OwnedFd>) -> Result<Self> {
        Self::from_files(
            None,
            files
                .into_iter()
                .map(|(name, fd)| (name, Arc::new(File::from(fd))))
                .collect(),
        )
    }

    /// Lend the same file set to one or more synchronous backend factories.
    /// The descriptors are borrowed only for the duration of the callback.
    /// A factory that needs to retain a handle must duplicate it.
    pub fn with_source<T>(&self, open: impl FnOnce(&PackSource) -> Result<T>) -> Result<T> {
        open(&PackSource {
            directory_path: self.directory.clone(),
            file_fds: self
                .files
                .iter()
                .map(|(name, file)| (name.clone(), file.as_raw_fd()))
                .collect(),
            owns_fds: false,
        })
    }

    pub(crate) fn from_files(
        directory: Option<PathBuf>,
        files: HashMap<String, Arc<File>>,
    ) -> Result<Self> {
        if directory.is_some() != files.is_empty()
            || directory.as_ref().is_some_and(|p| p.as_os_str().is_empty())
        {
            return Err(invalid("provide one pack directory or named descriptors"));
        }
        if files
            .keys()
            .any(|key| matches!(key.as_str(), "" | "." | "..") || key.contains(['/', '\\', '\0']))
        {
            return Err(invalid("expected base names for SAF descriptors"));
        }
        Ok(Self {
            directory,
            files,
            allow_mapping: true,
        })
    }

    /// Request a hash-verified owned snapshot when the provider cannot
    /// guarantee immutable files. This requires one weight-sized allocation.
    /// Regular, immutable files use a read-only mapping by default.
    pub fn pread_only(mut self) -> Self {
        self.allow_mapping = false;
        self
    }

    fn open(&self, name: &str) -> Result<(Arc<File>, usize, bool)> {
        let file = if let Some(dir) = &self.directory {
            // All names come from constants in the loader, never the manifest.
            Arc::new(
                File::options()
                    .read(true)
                    .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
                    .open(dir.join(name))?,
            )
        } else {
            self.files
                .get(name)
                .cloned()
                .ok_or_else(|| pack_error(format!("missing descriptor for {name}")))?
        };
        let metadata = file.metadata()?;
        let size = usize::try_from(metadata.len()).map_err(|_| pack_error("file too large"))?;
        require(
            size > 0 && size <= isize::MAX as usize && !metadata.is_dir(),
            "expected a nonempty seekable pack file",
        )?;
        Ok((file, size, metadata.is_file()))
    }

    fn read(&self, name: &str, limit: usize, digest: Option<&str>) -> Result<Vec<u8>> {
        let (file, n, _) = self.open(name)?;
        require(n <= limit, "pack sidecar exceeds size limit")?;
        let mut data = buffer(n)?;
        file.read_exact_at(&mut data, 0)?;
        if digest.is_some_and(|d| sha256(&data) != d) {
            return Err(pack_error(format!("SHA-256 mismatch for {name}")));
        }
        Ok(data)
    }

    fn sidecar(&self, digests: &Digests, name: &str, limit: usize) -> Result<Vec<u8>> {
        let expected = digests
            .get(name)
            .ok_or_else(|| pack_error(format!("missing digest for {name}")))?;
        self.read(name, limit, Some(expected))
    }

    fn weights(
        &self,
        name: &str,
        length: u64,
        digest: &str,
        swizzled: Option<&Tensors>,
    ) -> Result<WeightBytes> {
        let (file, size, regular) = self.open(name)?;
        require(size as u64 == length, "incorrect packed weight file size")?;
        if self.allow_mapping && regular && swizzled.is_none() {
            if let Ok(map) = mmap::read_only(&file, size) {
                verify_weight_digest(&sha256(&map), digest)?;
                return Ok(WeightBytes(Arc::new(Storage::Mapped(map))));
            }
        }
        // Non-mappable SAF providers and swizzled Apple packs use one full
        // destination. Hash the source stream, including all alignment gaps.
        let mut data = buffer(size)?;
        let mut hash = Sha256::new();
        let mut pos = 0;
        let mut read = |out: &mut [u8]| -> Result<()> {
            for chunk in out.chunks_mut(4 * MIB) {
                file.read_exact_at(chunk, pos)?;
                hash.update(&*chunk);
                pos += chunk.len() as u64;
            }
            Ok(())
        };
        let mut start = 0;
        if let Some(entries) = swizzled {
            let mut panel = Vec::new();
            for t in sorted_tensors(entries).into_iter().filter(|t| !t.raw) {
                let at = t.offset as usize;
                read(&mut data[start..at])?;
                start = at + t.bytes as usize;
                let stride = t.bytes as usize / t.rows as usize;
                for row in (0..t.rows).step_by(128) {
                    panel.resize(stride * (t.rows - row).min(128) as usize, 0);
                    read(&mut panel)?;
                    unswizzle_qwen35_rows(&panel, t, row, &mut data[at..start])?;
                }
            }
        }
        read(&mut data[start..])?;
        verify_weight_digest(&format!("{:x}", hash.finalize()), digest)?;
        Ok(WeightBytes(Arc::new(Storage::Linear(data))))
    }
}

fn buffer(len: usize) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|_| pack_error("pack does not fit in memory"))?;
    data.resize(len, 0);
    Ok(data)
}
fn verify_weight_digest(actual: &str, expected: &str) -> Result<()> {
    require(
        actual == expected,
        "packed weights failed SHA-256 verification",
    )
}

pub trait PackInput {
    fn reader(&self) -> Result<PackReader>;
}
impl PackInput for PackReader {
    fn reader(&self) -> Result<PackReader> {
        Ok(self.clone())
    }
}
impl PackInput for PackSource {
    fn reader(&self) -> Result<PackReader> {
        PackReader::new(self)
    }
}

enum Storage {
    Mapped(Mmap),
    Linear(Vec<u8>),
}

/// Clone shares the immutable mapping or the single linearized allocation.
#[derive(Clone)]
pub struct WeightBytes(Arc<Storage>);
impl WeightBytes {
    pub fn mapped(&self) -> bool {
        matches!(self.0.as_ref(), Storage::Mapped(_))
    }
}
impl Deref for WeightBytes {
    type Target = [u8];
    fn deref(&self) -> &Self::Target {
        match self.0.as_ref() {
            Storage::Mapped(m) => m,
            Storage::Linear(v) => v,
        }
    }
}
impl AsRef<[u8]> for WeightBytes {
    fn as_ref(&self) -> &[u8] {
        self
    }
}
impl std::fmt::Debug for WeightBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WeightBytes")
            .field("len", &self.len())
            .field("mapped", &self.mapped())
            .finish()
    }
}

#[derive(Debug)]
pub struct SirloinPackData {
    pub manifest: SirloinManifest,
    pub weights: WeightBytes,
    pub tokenizer: WhisperTokenizer,
    pub sidecars: NpzArchive,
    pub day_affines: Vec<f32>,
}
#[derive(Debug)]
pub struct FettuccinePackData {
    pub manifest: FettuccineManifest,
    pub weights: WeightBytes,
    pub tokenizer: WhisperTokenizer,
    pub sidecars: NpzArchive,
    pub day_affines: Vec<f32>,
}
#[derive(Debug)]
pub struct Qwen35PackData {
    /// Schema and hash describe the source. Weights are always linear here.
    pub manifest: Qwen35Manifest,
    pub weights: WeightBytes,
    pub tokenizer: Qwen35Tokenizer,
}

pub fn is_sha256(hash: &str) -> bool {
    hash.len() == 64 && hash.bytes().all(|b| matches!(b,b'0'..=b'9'|b'a'..=b'f'))
}

pub fn require_val(split: &str, hash: &str, expected: Option<&str>) -> Result<()> {
    require(
        split == "val" && is_sha256(hash),
        "only split=val with a valid val_index_sha256 is accepted",
    )?;
    require(
        expected.unwrap_or(hash) == hash,
        "validation index SHA-256 mismatch",
    )
}

pub fn physical_order(channels: u32) -> Result<Vec<u32>> {
    require(
        matches!(channels, 128 | 256 | 512),
        "expected 128, 256 or 512 channels",
    )?;
    let mut order = Vec::with_capacity(channels as usize);
    for start in (0..channels / 2).step_by(64) {
        for side in [0, channels / 2] {
            for i in start..start + 64 {
                let electrode = match (channels, i) {
                    (256, 0..=63) => i + 32,
                    (256, 64..=95) => i - 64,
                    _ => i,
                };
                order.push(side + electrode);
            }
        }
    }
    Ok(order)
}

fn sorted_tensors(tensors: &Tensors) -> Vec<&TensorEntry> {
    let mut sorted: Vec<_> = tensors.values().collect();
    sorted.sort_unstable_by_key(|t| t.offset);
    sorted
}

fn tile_bytes(bits: u32) -> Result<usize> {
    match bits {
        4 => Ok(160),
        6 => Ok(224),
        8 => Ok(272),
        16 => Ok(512),
        _ => Err(pack_error("unsupported Qwen3.5 matrix precision")),
    }
}

/// Convert a strip of complete 8-row SIMD tiles into the code and parameter
/// planes of one full tensor. Parameters remain bit-identical (including -0).
pub fn unswizzle_qwen35_rows(
    tiles: &[u8],
    t: &TensorEntry,
    start: u32,
    dest: &mut [u8],
) -> Result<()> {
    let tile_size = tile_bytes(t.bits)?;
    let groups = t.cols as usize / 32;
    let strip = groups
        .checked_mul(tile_size)
        .ok_or_else(|| pack_error("Qwen strip size overflow"))?;
    require(
        t.cols > 0
            && t.cols % 32 == 0
            && t.rows > 0
            && t.rows % 8 == 0
            && start <= t.rows
            && start % 8 == 0
            && (t.rows as usize / 8)
                .checked_mul(strip)
                .is_some_and(|n| n as u64 == t.bytes && n <= dest.len())
            && tiles.len().checked_rem(strip) == Some(0)
            && tiles.len() / strip <= (t.rows - start) as usize / 8,
        "invalid Qwen SIMD tile strip",
    )?;
    let bits = t.bits as usize;
    let code_bytes = 4 * bits;
    let params = if bits == 8 { 1 } else { 2 };
    let (codes, meta) = dest.split_at_mut(t.rows as usize * groups * code_bytes);
    for (i, tile) in tiles.chunks_exact(tile_size).enumerate() {
        for r in 0..8 {
            let g = (start as usize + (i / groups) * 8 + r) * groups + i % groups;
            let row = &mut codes[g * code_bytes..(g + 1) * code_bytes];
            if bits != 16 {
                for j in 0..params {
                    let src = 32 * bits + 2 * ((r / 2 * params + j) * 2 + r % 2);
                    let dst = 2 * (g * params + j);
                    meta[dst..dst + 2].copy_from_slice(&tile[src..src + 2]);
                }
            }
            if bits < 8 {
                row.fill(0);
            }
            for k in 0..32 {
                let lane = ((k & 4) << 5)
                    | ((r & 4) << 4)
                    | ((k & 3) << 4)
                    | ((r & 2) << 2)
                    | ((k >> 3) << 1)
                    | (r & 1);
                match bits {
                    16 => row[2 * k..2 * k + 2].copy_from_slice(&tile[2 * lane..2 * lane + 2]),
                    8 => row[k] = tile[lane],
                    _ => {
                        let mut code = (tile[lane / 2] >> (4 * (lane % 2))) & 15;
                        if bits == 6 {
                            code |= ((tile[128 + lane / 4] >> (2 * (lane % 4))) & 3) << 4;
                        }
                        let bit = k * bits;
                        row[bit / 8] |= code << (bit % 8);
                        if bit % 8 + bits > 8 {
                            row[bit / 8 + 1] |= code >> (8 - bit % 8);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn day_values(reader: &PackReader, days: &DayAffinesSpec, hashes: &Digests) -> Result<Vec<f32>> {
    if days.day_ids.is_empty() {
        return Ok(Vec::new());
    }
    let n = days.day_ids.len() * 129 * days.channel_order.len() * if days.fp32 { 4 } else { 2 };
    let data = reader.sidecar(hashes, "day_affines.bin", n.min(512 * MIB))?;
    require(data.len() == n, "invalid day_affines.bin extent")?;
    decode_floats(&data, days.fp32)
}

struct Sidecars<'a> {
    name: &'static str,
    hashes: &'a Digests,
    days: &'a DayAffinesSpec,
    source: u32,
    target: u32,
    width: u32,
    vocabulary: u32,
    live: Option<&'a SirloinManifest>,
}

impl Sidecars<'_> {
    fn load(self, reader: &PackReader) -> Result<(NpzArchive, WhisperTokenizer, Vec<f32>)> {
        let days = day_values(reader, self.days, self.hashes)?;
        require(
            self.hashes.len() == 2 + usize::from(!days.is_empty()),
            "unexpected pack sidecar list",
        )?;
        let arrays = read_npz(&reader.sidecar(self.hashes, self.name, 512 * MIB)?)?;
        let table = |key: &str, minimum: u32| -> Result<()> {
            if !arrays.get(key).is_some_and(|t| {
                t.dtype == "<f4"
                    && t.shape.len() == 2
                    && t.shape[0] >= minimum as usize
                    && t.shape[1] == self.width as usize
            }) {
                return Err(pack_error(format!("invalid position table {key}")));
            }
            Ok(())
        };
        table("enc_embed_positions", self.source)?;
        table("dec_embed_positions", self.target)?;
        if let Some(m) = self.live {
            table("mode_embedding", 2)?;
            for key in [
                "enc_k_cache",
                "enc_v_cache",
                "cross_k_cache",
                "cross_v_cache",
            ] {
                let count = if key.starts_with("enc") {
                    m.n_enc_layers
                } else {
                    m.n_dec_layers
                };
                let shape = [count, m.n_heads, m.prefix_sink_bins, m.d_model / m.n_heads]
                    .map(|n| n as usize);
                if !arrays
                    .get(key)
                    .is_some_and(|t| t.dtype == "<f2" && t.shape == shape)
                {
                    return Err(pack_error(format!("invalid pinned KV seed {key}")));
                }
            }
            if m.pass2_max_bins > 0 || arrays.contains_key("prefix_sink") {
                require(
                    arrays.get("prefix_sink").is_some_and(|t| {
                        t.dtype == "<f4"
                            && t.shape == [m.prefix_sink_bins as usize, m.d_model as usize]
                    }),
                    "invalid revision prefix",
                )?;
            }
        }
        let metadata = reader.sidecar(self.hashes, "tokenizer_meta.json", 64 * MIB)?;
        let decoder = if let Some(t) = arrays.get("byte_decoder") {
            require(
                t.dtype == "|u1" && t.shape.len() == 1,
                "invalid byte decoder dtype",
            )?;
            t.bytes.as_slice()
        } else {
            &[]
        };
        let tokenizer =
            WhisperTokenizer::load(&metadata, decoder, self.vocabulary, self.live.is_some())?;
        require(
            tokenizer.prefix_tokens.len() < self.target as usize,
            "no room for lexical tokens",
        )?;
        Ok((arrays, tokenizer, days))
    }
}

pub fn load_sirloin_pack(source: &impl PackInput) -> Result<SirloinPackData> {
    let reader = source.reader()?;
    let manifest = parse_sirloin_manifest(&reader.read("bundle_manifest.json", 16 * MIB, None)?)?;
    let (sidecars, tokenizer, day_affines) = Sidecars {
        name: "sink_states.npz",
        hashes: &manifest.sidecar_sha256,
        days: &manifest.day_affines,
        source: manifest.max_source_positions,
        target: manifest.cache_size,
        width: manifest.d_model,
        vocabulary: manifest.vocab_size,
        live: Some(&manifest),
    }
    .load(&reader)?;
    let weights = reader.weights(
        "metal_weights.bin",
        manifest.weight_bytes,
        &manifest.weight_sha256,
        None,
    )?;
    Ok(SirloinPackData {
        manifest,
        weights,
        sidecars,
        tokenizer,
        day_affines,
    })
}

pub fn load_fettuccine_pack(source: &impl PackInput) -> Result<FettuccinePackData> {
    let reader = source.reader()?;
    let manifest =
        parse_fettuccine_manifest(&reader.read("fettuccine_manifest.json", 16 * MIB, None)?)?;
    let (sidecars, tokenizer, day_affines) = Sidecars {
        name: "fettuccine_sidecars.npz",
        hashes: &manifest.sidecar_sha256,
        days: &manifest.day_affines,
        source: manifest.capacity_bins,
        target: manifest.max_target_positions,
        width: manifest.d_model,
        vocabulary: manifest.vocab_size,
        live: None,
    }
    .load(&reader)?;
    let weights = reader.weights(
        "fettuccine_weights.bin",
        manifest.weight_bytes,
        &manifest.weight_sha256,
        None,
    )?;
    Ok(FettuccinePackData {
        manifest,
        weights,
        sidecars,
        tokenizer,
        day_affines,
    })
}

pub fn load_qwen35_pack(source: &impl PackInput) -> Result<Qwen35PackData> {
    let reader = source.reader()?;
    let manifest = parse_qwen35_manifest(&reader.read("qwen35_manifest.json", 16 * MIB, None)?)?;
    let metadata = reader.read(
        "qwen35_tokenizer.json",
        64 * MIB,
        Some(&manifest.tokenizer_sha256),
    )?;
    let tokenizer = Qwen35Tokenizer::new(&metadata, manifest.vocabulary)?;
    let weights = reader.weights(
        "qwen35_weights.bin",
        manifest.weight_bytes,
        &manifest.weight_sha256,
        (manifest.schema == 1).then_some(&manifest.tensors),
    )?;
    Ok(Qwen35PackData {
        manifest,
        weights,
        tokenizer,
    })
}
