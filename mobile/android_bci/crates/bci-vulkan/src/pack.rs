//! The frozen traits expose raw pack sources, so validate every shader-facing
//! dimension here before creating a model or indexing a named tensor.
use crate::{
    context::VkContext,
    npz,
    tokenizer::{QwenTokenizer, WhisperTokenizer},
    weights::{Layout, Weights},
    *,
};
use serde::{
    de::{self, MapAccess, SeqAccess, Visitor},
    Deserialize, Deserializer,
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs::File,
    os::{fd::FromRawFd, unix::fs::FileExt},
};

const MIB: usize = 1 << 20;
type Entries = HashMap<String, TensorEntry>;
type Digests = HashMap<String, String>;

pub(crate) fn ensure(ok: bool, why: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(pack_error(why))
    }
}
pub(crate) fn get<'a, T: Deserialize<'a>>(obj: &'a Value, key: &str) -> Result<T> {
    let v = obj
        .get(key)
        .ok_or_else(|| pack_error(format!("Missing pack field {key}")))?;
    T::deserialize(v).map_err(|e| pack_error(format!("Malformed {key}: {e}")))
}
pub(crate) fn digest(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}
fn hash(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

// serde_json::Value otherwise silently replaces duplicate keys. A second
// value for a tensor or a split must never change the interpretation.
struct Json(Value);
impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct Parse;
        impl<'de> Visitor<'de> for Parse {
            type Value = Json;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a JSON pack object")
            }
            fn visit_bool<E: de::Error>(self, v: bool) -> std::result::Result<Json, E> {
                Ok(Json(v.into()))
            }
            fn visit_i64<E: de::Error>(self, v: i64) -> std::result::Result<Json, E> {
                Ok(Json(v.into()))
            }
            fn visit_u64<E: de::Error>(self, v: u64) -> std::result::Result<Json, E> {
                Ok(Json(v.into()))
            }
            fn visit_f64<E: de::Error>(self, v: f64) -> std::result::Result<Json, E> {
                Ok(Json(v.into()))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Json, E> {
                Ok(Json(v.into()))
            }
            fn visit_unit<E: de::Error>(self) -> std::result::Result<Json, E> {
                Ok(Json(Value::Null))
            }
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Json, A::Error> {
                let mut items = Vec::new();
                while let Some(Json(v)) = seq.next_element()? {
                    items.push(v);
                }
                Ok(Json(Value::Array(items)))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut m: A) -> std::result::Result<Json, A::Error> {
                let mut obj = serde_json::Map::new();
                while let Some((key, Json(v))) = m.next_entry::<String, Json>()? {
                    if obj.insert(key, v).is_some() {
                        return Err(de::Error::custom("Duplicate JSON key"));
                    }
                }
                Ok(Json(Value::Object(obj)))
            }
        }
        d.deserialize_any(Parse)
    }
}
pub(crate) fn json(data: &[u8]) -> Result<Value> {
    serde_json::from_slice::<Json>(data)
        .map(|j| j.0)
        .map_err(|e| pack_error(format!("Malformed pack JSON: {e}")))
}

/// Guard all transferred SAF descriptors, including unused aliases and early
/// failures. Each read uses a private duplicate and a positional offset.
pub(crate) struct Files<'a>(pub &'a PackSource);
impl Drop for Files<'_> {
    fn drop(&mut self) {
        if self.0.owns_fds {
            let mut seen = HashSet::new();
            for &fd in self.0.file_fds.values() {
                if fd >= 0 && seen.insert(fd) {
                    unsafe {
                        libc::close(fd);
                    }
                }
            }
        }
    }
}
impl Files<'_> {
    fn open(&self, name: &str) -> Result<File> {
        if self.0.directory_path.is_some() != self.0.file_fds.is_empty() {
            return Err(invalid(
                "Provide either a pack directory or named file descriptors",
            ));
        }
        if let Some(path) = &self.0.directory_path {
            if path.as_os_str().is_empty() {
                return Err(invalid("Empty pack path"));
            }
            return Ok(File::open(path.join(name))?);
        }
        let fd = *self
            .0
            .file_fds
            .get(name)
            .ok_or_else(|| pack_error(format!("Missing descriptor for {name}")))?;
        // fcntl checks the fd without constructing a Rust borrow from an
        // unchecked integer. Only the returned duplicate belongs to File.
        let dup = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
        if dup < 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok(unsafe { File::from_raw_fd(dup) })
    }
    fn read(&self, name: &str, limit: usize, expected: Option<&str>) -> Result<Vec<u8>> {
        let file = self.open(name)?;
        let len = file.metadata()?.len();
        if len == 0 || len > limit as u64 {
            return Err(pack_error(format!("Invalid file size for {name}")));
        }
        let mut bytes = vec![0; len as usize];
        file.read_exact_at(&mut bytes, 0)?;
        if expected.is_some_and(|s| digest(&bytes) != s) {
            return Err(pack_error(format!("SHA-256 mismatch for {name}")));
        }
        Ok(bytes)
    }
    fn manifest(&self, name: &str) -> Result<Value> {
        json(&self.read(name, 16 * MIB, None)?)
    }
}

fn physical_order(channels: u32) -> Result<Vec<u32>> {
    ensure(
        matches!(channels, 128 | 256 | 512),
        "Invalid input channels",
    )?;
    let mut order = Vec::new();
    for first in (0..channels / 2).step_by(64) {
        for side in [0, channels / 2] {
            for i in first..first + 64 {
                let e = match (channels, i) {
                    (256, 0..=63) => i + 32,
                    (256, 64..=95) => i - 64,
                    _ => i,
                };
                order.push(e + side);
            }
        }
    }
    Ok(order)
}
fn days(obj: &Value, c: u32) -> Result<DayAffinesSpec> {
    let day_ids: Vec<i32> = get(obj, "day_ids")?;
    let channel_order: Vec<u32> = get(obj, "channel_order")?;
    let dtype: &str = get(obj, "dtype")?;
    ensure(
        !day_ids.is_empty()
            && day_ids.len() <= 4096
            && day_ids.iter().all(|id| *id >= 0)
            && day_ids.iter().collect::<HashSet<_>>().len() == day_ids.len()
            && channel_order == physical_order(c)?
            && matches!(dtype, "<f4" | "<f2"),
        "Invalid day affine order, days or dtype",
    )?;
    Ok(DayAffinesSpec {
        day_ids,
        channel_order,
        fp32: dtype == "<f4",
    })
}

pub(crate) struct SpeechPack<M> {
    pub manifest: M,
    pub arrays: npz::Archive,
    pub days: Vec<f32>,
    pub tokenizer: WhisperTokenizer,
    pub weights: Weights,
}

struct Speech<'a> {
    d: u32,
    heads: u32,
    enc: u32,
    dec: u32,
    enc_ff: u32,
    dec_ff: u32,
    channels: u32,
    vocab: u32,
    widths: &'a [u32],
    quant: QuantMode,
    entries: &'a Entries,
    sha: &'a str,
    sidecars: &'a Digests,
    day: &'a DayAffinesSpec,
    source: u32,
    target: u32,
    bytes: u64,
}
enum Variant<'a> {
    Live(&'a SirloinManifest),
    Offline(&'a FettuccineManifest),
}

impl Speech<'_> {
    fn check(&self, variant: &Variant<'_>) -> Result<()> {
        let d = self.d;
        ensure(
            hash(self.sha)
                && (2..=2048).contains(&d)
                && d % 2 == 0
                && self.heads > 0
                && d.checked_rem(self.heads) == Some(0)
                && d / self.heads <= 256
                && (1..=32).contains(&self.enc)
                && (1..=64).contains(&self.dec)
                && (1..=16384).contains(&self.enc_ff)
                && (1..=16384).contains(&self.dec_ff)
                && matches!(self.channels, 128 | 256 | 512)
                && (4..=131072).contains(&self.vocab)
                && (1..=4).contains(&self.widths.len())
                && self.widths.iter().all(|w| (1..=4096).contains(w))
                && self.sidecars.values().all(|s| hash(s)),
            "Invalid speech geometry or digest",
        )?;
        let mut checked = 0;
        let mut tensor = |name: &str, rows: u32, cols: u32, raw: u32| -> Result<()> {
            let t = self
                .entries
                .get(name)
                .ok_or_else(|| pack_error(format!("Missing tensor {name}")))?;
            let mut bits = match self.quant {
                QuantMode::MixedW4W6 if name.ends_with(".fc1") || name.ends_with(".fc2") => 4,
                QuantMode::MixedW4W6 => 6,
                q => q as u32,
            };
            if let Variant::Live(m) = variant {
                bits = m.quant_overrides.get(name).copied().unwrap_or(bits);
            }
            if raw != 0 {
                bits = raw;
            }
            if name == "ctc" {
                bits = 16;
            }
            if (t.rows, t.cols, t.bits, t.raw) != (rows, cols, bits, raw != 0) {
                return Err(pack_error(format!(
                    "Wrong tensor geometry or precision for {name}"
                )));
            }
            checked += 1;
            Ok(())
        };
        tensor("vocab", self.vocab, d, 0)?;
        for (prefix, n, ff) in [
            ("enc", self.enc, self.enc_ff),
            ("dec", self.dec, self.dec_ff),
        ] {
            for l in 0..n {
                let p = format!("{prefix}.{l}");
                for (key, r, c, raw) in [
                    ("self_ln", 2, d, 16),
                    ("qkv", 3 * d, d, 0),
                    ("out", d, d, 0),
                    ("ff_ln", 2, d, 16),
                    ("fc1", ff, d, 0),
                    ("fc2", d, ff, 0),
                ] {
                    tensor(&format!("{p}.{key}"), r, c, raw)?;
                }
                if prefix == "dec" {
                    tensor(&format!("{p}.cross_ln"), 2, d, 16)?;
                    tensor(&format!("{p}.cross_q"), d, d, 0)?;
                    tensor(&format!("{p}.cross_out"), d, d, 0)?;
                }
            }
            tensor(&format!("{prefix}.ln"), 2, d, 16)?;
        }
        tensor("cross_kv", 2 * d * self.dec, d, 0)?;
        let mut ch = self.channels;
        let mut pairs = vec![];
        for (i, &w) in self.widths.iter().enumerate() {
            pairs.push((format!("down.{i}"), ch, w));
            ch = w;
        }
        pairs.push(("mid".to_owned(), ch, 2 * ch));
        ch *= 2;
        for (i, &w) in self.widths.iter().rev().enumerate() {
            tensor(
                &format!("up.{i}"),
                if matches!(variant, Variant::Live(_)) {
                    w
                } else {
                    2 * w
                },
                ch,
                0,
            )?;
            pairs.push((format!("refine.{i}"), 2 * w, w));
            ch = w;
        }
        for (key, c, w) in pairs {
            for (l, input) in [c, w].into_iter().enumerate() {
                tensor(&format!("{key}.{l}"), w, 3 * input, 0)?;
                tensor(&format!("{key}.{l}.ln"), 2, w, 16)?;
            }
        }
        tensor("project", d, ch, 0)?;
        match variant {
            Variant::Live(m) => {
                tensor("smooth", 1, 7, if m.fp32_preprocess { 32 } else { 16 })?;
                tensor("ctc.ln", 2, d, 16)?;
                tensor("ctc", m.ctc_classes, d, 0)?;
            }
            Variant::Offline(m) => {
                tensor("smooth", 1, 13, 32)?;
                let mut adapter = |name: &str, c, cols| -> Result<()> {
                    tensor(&format!("{name}.weight"), c, cols, 32)?;
                    for suffix in ["gain", "bias"] {
                        let key = format!("{name}.{suffix}");
                        if self.entries.contains_key(&key) {
                            tensor(&key, 1, c, 32)?;
                        }
                    }
                    Ok(())
                };
                if m.pre_adapter_kind != FettuccinePreAdapterKind::None {
                    adapter(
                        "pre_adapter",
                        self.channels,
                        if m.pre_adapter_kind == FettuccinePreAdapterKind::Dense {
                            self.channels
                        } else {
                            128
                        },
                    )?;
                }
                if m.has_latent_adapter {
                    adapter("latent_adapter", d, d)?;
                }
            }
        }
        ensure(checked == self.entries.len(), "Extraneous speech tensors")
    }
    fn sidecars(
        &self,
        files: &Files<'_>,
        variant: Variant<'_>,
    ) -> Result<(npz::Archive, Vec<f32>, WhisperTokenizer)> {
        self.check(&variant)?;
        let file = |name: &str, limit: usize| {
            let expected = self
                .sidecars
                .get(name)
                .ok_or_else(|| pack_error(format!("Missing hash for {name}")))?;
            files.read(name, limit, Some(expected))
        };
        let live = matches!(variant, Variant::Live(_));
        let mut days = Vec::new();
        if !self.day.day_ids.is_empty() {
            let n = self.day.day_ids.len()
                * 129
                * self.channels as usize
                * if self.day.fp32 { 4 } else { 2 };
            let bytes = file("day_affines.bin", n.min(512 * MIB))?;
            ensure(bytes.len() == n, "Invalid day affine length")?;
            days = npz::floats(&bytes, self.day.fp32)?;
        }
        ensure(
            self.sidecars.len() == 2 + usize::from(!days.is_empty()),
            "Unexpected speech sidecar list",
        )?;
        let archive = if live {
            "sink_states.npz"
        } else {
            "fettuccine_sidecars.npz"
        };
        let arrays = npz::read(&file(archive, 512 * MIB)?)?;
        let array = |name: &str| {
            arrays
                .get(name)
                .ok_or_else(|| pack_error(format!("Missing array {name}")))
        };
        let table = |name: &str, n: u32| -> Result<()> {
            let a = array(name)?;
            ensure(
                a.dtype == "<f4"
                    && a.shape.len() == 2
                    && a.shape[0] >= n as usize
                    && a.shape[1] == self.d as usize,
                "Invalid position table",
            )
        };
        table("enc_embed_positions", self.source)?;
        table("dec_embed_positions", self.target)?;
        if let Variant::Live(m) = variant {
            table("mode_embedding", 2)?;
            for key in [
                "enc_k_cache",
                "enc_v_cache",
                "cross_k_cache",
                "cross_v_cache",
            ] {
                let a = array(key)?;
                let layers = if key.starts_with("enc") {
                    self.enc
                } else {
                    self.dec
                };
                ensure(
                    a.dtype == "<f2"
                        && a.shape
                            == [layers, self.heads, m.prefix_sink_bins, self.d / self.heads]
                                .map(|v| v as usize),
                    "Invalid pinned KV seed",
                )?;
            }
            if m.pass2_max_bins > 0 {
                let p = array("prefix_sink")?;
                ensure(
                    p.dtype == "<f4" && p.shape == [m.prefix_sink_bins as usize, self.d as usize],
                    "Invalid revision prefix",
                )?;
            }
        }
        let decoder = if let Some(t) = arrays.get("byte_decoder") {
            ensure(
                t.dtype == "|u1" && t.shape.len() == 1,
                "Invalid byte decoder",
            )?;
            Some(t.data.as_slice())
        } else {
            None
        };
        let tokenizer = WhisperTokenizer::parse(
            &file("tokenizer_meta.json", 64 * MIB)?,
            decoder,
            self.vocab,
            live,
        )?;
        ensure(
            tokenizer.prefix.len() < self.target as usize,
            "No space for Whisper lexical tokens",
        )?;
        Ok((arrays, days, tokenizer))
    }
    fn weights(&self, ctx: &mut VkContext, files: &Files<'_>, name: &str) -> Result<Weights> {
        Weights::load(
            ctx,
            files.open(name)?,
            self.entries,
            self.bytes,
            self.sha,
            Layout::Speech,
        )
    }
}

pub(crate) fn sirloin(
    ctx: &mut VkContext,
    files: &Files<'_>,
) -> Result<SpeechPack<SirloinManifest>> {
    let r = files.manifest("bundle_manifest.json")?;
    let s = &r["metal"];
    let metal_version = get(s, "version")?;
    let in_channels = get(&r, "in_channels")?;
    let day_affines = days(&r["day_affines"], in_channels)?;
    let (kv_cache, quant_overrides) = match metal_version {
        1 => {
            ensure(
                s.get("kv_cache").is_none()
                    && s.get("quant_overrides").is_none()
                    && s["quant_mode"] != "mixed_w4_w6"
                    && !day_affines.fp32,
                "Invalid SIRLOIN v1 profile",
            )?;
            (KvCacheMode::Fp16, HashMap::new())
        }
        2 => (
            KvCacheMode::from_str_name(get(s, "kv_cache")?)?,
            get(s, "quant_overrides")?,
        ),
        _ => return Err(pack_error("Unsupported Metal profile")),
    };
    let m = SirloinManifest {
        schema_version: get(&r, "schema_version")?,
        metal_version,
        split: get(&r, "split")?,
        checkpoint_sha256: get(&r, "checkpoint_sha256")?,
        val_index_sha256: get(&r, "val_index_sha256")?,
        is_architecture_stub: get(&r, "is_architecture_stub")?,
        d_model: get(&r, "d_model")?,
        n_enc_layers: get(s, "n_enc_layers")?,
        n_dec_layers: get(s, "n_dec_layers")?,
        n_heads: get(&r, "n_heads")?,
        enc_ffn_dim: get(s, "ffn_dim")?,
        dec_ffn_dim: get(s, "decoder_ffn_dim")?,
        in_channels,
        chunk_bins: get(&r, "chunk_bins")?,
        prefix_sink_bins: get(&r, "prefix_sink_bins")?,
        max_source_positions: get(&r, "max_source_positions")?,
        neural_capacity: get(&r, "neural_capacity")?,
        pass2_max_bins: get(&r, "pass2_max_bins")?,
        prefill_len: get(&r, "prefill_len")?,
        cache_size: get(&r, "cache_size")?,
        vocab_size: get(&r, "vocab_size")?,
        quant_mode: QuantMode::from_str_name(get(s, "quant_mode")?)?,
        kv_cache,
        unet_causal_mode: match get::<&str>(s, "unet_causal_mode")? {
            "frame_ln_stationary" => UnetCausalMode::FrameLnStationary,
            "frame_ln" => UnetCausalMode::FrameLn,
            _ => return Err(pack_error("Unknown causal U-Net mode")),
        },
        neural_entry_mode: match s.get("neural_entry_mode").map(Value::as_str) {
            None | Some(Some("double_gelu")) => NeuralEntryMode::DoubleGelu,
            Some(Some("single_gelu")) => NeuralEntryMode::SingleGelu,
            _ => return Err(pack_error("Unknown neural entry mode")),
        },
        ctc_tap: match get::<&str>(s, "ctc_tap")? {
            "encoder" => CtcTapMode::Encoder,
            "adapter" => CtcTapMode::Adapter,
            _ => return Err(pack_error("Invalid CTC tap")),
        },
        ctc_classes: get(s, "ctc_classes")?,
        blank_id: get(s, "blank_id")?,
        center_tau: get(s, "center_tau")?,
        lookahead_bins: get(s, "lookahead_bins")?,
        widths: get(s, "widths")?,
        fp32_preprocess: day_affines.fp32,
        day_affines,
        quant_overrides,
        tensors: get(s, "tensors")?,
        weight_bytes: get(s, "weight_bytes")?,
        weight_sha256: get(s, "weight_sha256")?,
        sidecar_sha256: get(s, "sidecar_sha256")?,
    };
    ensure(
        m.schema_version == 3
            && m.split == "val"
            && hash(&m.val_index_sha256)
            && !m.checkpoint_sha256.is_empty()
            && r["arch_variant"] == "metal"
            && r["attn_impl"] == "flash"
            && (r["functions"].as_object().is_some_and(|v| v.is_empty())
                || r["functions"].as_array().is_some_and(|v| v.is_empty()))
            && s["quant_mode"] == r["quant"]
            && s["encoder_quant"] == r["quant"]
            && r["n_layers"] == m.n_enc_layers
            && m.lookahead_bins == 0
            && !r.get("lookahead_bins").is_some_and(|v| v != 0)
            && m.chunk_bins == 16
            && (1..=16).contains(&m.prefix_sink_bins)
            && (m.prefix_sink_bins + 16..=32768).contains(&m.max_source_positions)
            && m.neural_capacity == m.max_source_positions - m.prefix_sink_bins
            && (m.pass2_max_bins == 0
                || (metal_version == 2 && m.pass2_max_bins == m.neural_capacity))
            && m.prefill_len > 0
            && m.prefill_len <= m.cache_size
            && m.cache_size <= 2048
            && m.ctc_classes <= 4096
            && m.blank_id < m.ctc_classes
            && m.center_tau.is_finite()
            && m.center_tau >= 0.
            && m.n_heads > 0
            && (!matches!(m.kv_cache, KvCacheMode::Q11_0 | KvCacheMode::Q8CrossBlocks)
                || m.d_model / m.n_heads == 64)
            && !r["calibration"]
                .get("packed_bytes")
                .is_some_and(|v| v != m.weight_bytes),
        "Invalid validation-only causal SIRLOIN pack",
    )?;
    for (name, bits) in &m.quant_overrides {
        ensure(
            name != "ctc"
                && m.tensors.get(name).is_some_and(|t| !t.raw)
                && matches!(bits, 4 | 6 | 8 | 16),
            "Invalid quantization override",
        )?;
    }
    let spec = Speech {
        d: m.d_model,
        heads: m.n_heads,
        enc: m.n_enc_layers,
        dec: m.n_dec_layers,
        enc_ff: m.enc_ffn_dim,
        dec_ff: m.dec_ffn_dim,
        channels: m.in_channels,
        vocab: m.vocab_size,
        widths: &m.widths,
        quant: m.quant_mode,
        entries: &m.tensors,
        sha: &m.weight_sha256,
        sidecars: &m.sidecar_sha256,
        day: &m.day_affines,
        source: m.max_source_positions,
        target: m.cache_size,
        bytes: m.weight_bytes,
    };
    let (arrays, days, tokenizer) = spec.sidecars(files, Variant::Live(&m))?;
    let weights = spec.weights(ctx, files, "metal_weights.bin")?;
    Ok(SpeechPack {
        manifest: m,
        arrays,
        days,
        tokenizer,
        weights,
    })
}

pub(crate) fn fettuccine(
    ctx: &mut VkContext,
    files: &Files<'_>,
) -> Result<SpeechPack<FettuccineManifest>> {
    let r = files.manifest("fettuccine_manifest.json")?;
    let has_day_input = get(&r, "has_day_input")?;
    let in_channels = get(&r, "in_channels")?;
    let m = FettuccineManifest {
        schema_version: get(&r, "schema_version")?,
        split: get(&r, "split")?,
        checkpoint_sha256: get(&r, "checkpoint_sha256")?,
        val_index_sha256: get(&r, "val_index_sha256")?,
        condition: get(&r, "condition")?,
        is_architecture_stub: get(&r, "is_architecture_stub")?,
        adapter_day: r
            .get("adapter_day")
            .map(|_| get(&r, "adapter_day"))
            .transpose()?,
        d_model: get(&r, "d_model")?,
        n_enc_layers: get(&r, "n_enc_layers")?,
        n_dec_layers: get(&r, "n_dec_layers")?,
        n_heads: get(&r, "n_heads")?,
        enc_ffn_dim: get(&r, "enc_ffn_dim")?,
        dec_ffn_dim: get(&r, "dec_ffn_dim")?,
        in_channels,
        capacity_bins: get(&r, "capacity_bins")?,
        max_target_positions: get(&r, "max_target_positions")?,
        vocab_size: get(&r, "vocab_size")?,
        eval_smooth_sd: get(&r, "eval_smooth_sd")?,
        smooth_taps: get(&r, "smooth_taps")?,
        group_norm_eps: get(&r, "group_norm_eps")?,
        widths: get(&r, "widths")?,
        quant_mode: QuantMode::from_str_name(get(&r, "quant_mode")?)?,
        has_day_input,
        has_latent_adapter: get(&r, "has_latent_adapter")?,
        pre_adapter_kind: match get::<u32>(&r, "pre_adapter_kind")? {
            0 => FettuccinePreAdapterKind::None,
            1 => FettuccinePreAdapterKind::BlockDiagonal128,
            2 => FettuccinePreAdapterKind::Dense,
            _ => return Err(pack_error("Unknown pre-adapter kind")),
        },
        channel_order: get(&r, "channel_order")?,
        day_affines: if has_day_input {
            days(&r["day_affines"], in_channels)?
        } else {
            DayAffinesSpec::default()
        },
        tensors: get(&r, "tensors")?,
        weight_bytes: get(&r, "weight_bytes")?,
        weight_sha256: get(&r, "weight_sha256")?,
        sidecar_sha256: get(&r, "sidecar_sha256")?,
    };
    ensure(
        m.schema_version == 1
            && m.split == "val"
            && hash(&m.val_index_sha256)
            && !m.checkpoint_sha256.is_empty()
            && m.capacity_bins == 1500
            && (1..=4096).contains(&m.max_target_positions)
            && m.eval_smooth_sd == 1.25
            && m.smooth_taps == 13
            && m.group_norm_eps == 1e-5
            && m.widths.len() == 4
            && m.channel_order == physical_order(in_channels)?
            && !m.adapter_day.is_some_and(|day| day < 0),
        "Invalid validation-only FETTUCCINE pack",
    )?;
    let spec = Speech {
        d: m.d_model,
        heads: m.n_heads,
        enc: m.n_enc_layers,
        dec: m.n_dec_layers,
        enc_ff: m.enc_ffn_dim,
        dec_ff: m.dec_ffn_dim,
        channels: m.in_channels,
        vocab: m.vocab_size,
        widths: &m.widths,
        quant: m.quant_mode,
        entries: &m.tensors,
        sha: &m.weight_sha256,
        sidecars: &m.sidecar_sha256,
        day: &m.day_affines,
        source: m.capacity_bins,
        target: m.max_target_positions,
        bytes: m.weight_bytes,
    };
    let (arrays, days, tokenizer) = spec.sidecars(files, Variant::Offline(&m))?;
    let weights = spec.weights(ctx, files, "fettuccine_weights.bin")?;
    Ok(SpeechPack {
        manifest: m,
        arrays,
        days,
        tokenizer,
        weights,
    })
}

pub(crate) fn qwen(
    ctx: &mut VkContext,
    files: &Files<'_>,
) -> Result<(Qwen35Manifest, QwenTokenizer, Weights)> {
    if bci_core::olmo2::detected(files.0) {
        let m = bci_core::olmo2::manifest(&files.manifest(bci_core::olmo2::MANIFEST)?)?;
        let meta = files.read("olmo2_tokenizer.json", 4 * MIB, Some(&m.tokenizer_sha256))?;
        let tokens = QwenTokenizer::parse(&meta, m.vocabulary)?;
        let weights = Weights::load(
            ctx,
            files.open("olmo2_weights.bin")?,
            &m.tensors,
            m.weight_bytes,
            &m.weight_sha256,
            Layout::Linear,
        )?;
        return Ok((m, tokens, weights));
    }
    let r = files.manifest("qwen35_manifest.json")?;
    let schema = get(&r, "schema")?;
    let layout = match schema {
        1 if !r.get("layout").is_some_and(|s| s != "metal_simd") => Layout::MetalSimd,
        2 if r["layout"] == "linear" => Layout::Linear,
        _ => return Err(pack_error("Inconsistent Qwen schema and layout")),
    };
    let val_index_sha256 =
        if schema == 2 || r.get("split").is_some() || r.get("val_index_sha256").is_some() {
            let index: String = get(&r, "val_index_sha256")?;
            ensure(
                hash(&index) && (r["split"] == "val" || (schema == 1 && r.get("split").is_none())),
                "Invalid Qwen validation index or split",
            )?;
            Some(index)
        } else {
            None
        };
    let layer_types: Vec<String> = get(&r, "layerTypes")?;
    let mut tensors = Entries::new();
    let entries = r["tensors"]
        .as_object()
        .ok_or_else(|| pack_error("Missing Qwen tensors"))?;
    for (key, t) in entries {
        let bits = get(t, "bits")?;
        tensors.insert(
            key.clone(),
            TensorEntry {
                bits,
                raw: bits == 0,
                group: if matches!(bits, 0 | 16) { 0 } else { 32 },
                offset: get(t, "offset")?,
                bytes: get(t, "bytes")?,
                rows: get(t, "rows")?,
                cols: get(t, "cols")?,
            },
        );
    }
    let m = Qwen35Manifest {
        schema,
        model_name: get(&r, "modelName")?,
        revision: get(&r, "revision")?,
        hidden: get(&r, "hidden")?,
        intermediate: get(&r, "intermediate")?,
        vocabulary: get(&r, "vocabulary")?,
        group_size: get(&r, "groupSize")?,
        num_layers: layer_types.len() as u32,
        layer_types,
        tensors,
        weight_bytes: get(&r, "weightBytes")?,
        weight_sha256: get(&r, "weightSHA256")?,
        tokenizer_sha256: get(&r, "tokenizerSHA256")?,
        val_index_sha256,
        refine: get(&r, "refine")?,
    };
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
    );
    ensure(
        (tiny || (full && m.vocabulary == 248320))
            && m.has_separate_lm_head() == (m.hidden == 4096)
            && m.group_size == 32
            && !m.revision.is_empty()
            && hash(&m.weight_sha256)
            && hash(&m.tokenizer_sha256),
        "Unsupported Qwen3.5 architecture or digest",
    )?;
    // Legacy packs omit the explicit fields. A supplied value must agree
    // with the geometry used for every descriptor, push and dispatch.
    for (key, expected) in [
        ("linearNumKeyHeads", m.linear_num_key_heads()),
        ("linearNumValueHeads", m.linear_num_value_heads()),
        ("linearKeyHeadDim", 128),
        ("linearValueHeadDim", 128),
        ("numAttentionHeads", m.num_attention_heads()),
        ("numKeyValueHeads", m.num_key_value_heads()),
        ("headDim", m.head_dim()),
    ] {
        ensure(
            r.get(key).is_none_or(|v| *v == expected),
            "Inconsistent Qwen attention geometry",
        )?;
    }
    ensure(
        r.get("tieWordEmbeddings")
            .is_none_or(|v| *v == !m.has_separate_lm_head()),
        "Inconsistent Qwen output head",
    )?;
    let mut n = 0;
    let mut check = |key: &str, rows, cols, raw| -> Result<()> {
        let t = m
            .tensors
            .get(key)
            .ok_or_else(|| pack_error(format!("Missing Qwen tensor {key}")))?;
        if (t.rows, t.cols, t.raw) != (rows, cols, raw) {
            return Err(pack_error(format!("Bad tensor geometry for {key}")));
        }
        n += 1;
        Ok(())
    };
    check("vocab", m.vocabulary, m.hidden, false)?;
    if m.has_separate_lm_head() {
        check("lm_head", m.vocabulary, m.hidden, false)?;
    }
    check("norm", 1, m.hidden, true)?;
    for (i, kind) in m.layer_types.iter().enumerate() {
        let delta = if tiny { i == 0 } else { i % 4 != 3 };
        ensure(
            kind == if delta {
                "linear_attention"
            } else {
                "full_attention"
            },
            "Invalid Qwen layer order",
        )?;
        for (key, r, c, raw) in [
            ("pre", 1, m.hidden, true),
            ("post", 1, m.hidden, true),
            (
                "in",
                if delta {
                    m.linear_in_dim()
                } else {
                    m.gqa_in_dim()
                },
                m.hidden,
                false,
            ),
            ("out", m.hidden, m.attn_out_dim(), false),
            ("ff", 2 * m.intermediate, m.hidden, false),
            ("down", m.hidden, m.intermediate, false),
        ] {
            check(&format!("{i}.{key}"), r, c, raw)?;
        }
        if delta {
            check(&format!("{i}.ab"), m.linear_ab_rows(), m.hidden, true)?;
            check(&format!("{i}.conv"), 4, m.linear_qkv_dim(), true)?;
            check(&format!("{i}.gate"), 1, m.linear_gate_len(), true)?;
        } else {
            check(&format!("{i}.qk"), 1, 2 * m.head_dim(), true)?;
        }
    }
    ensure(n == m.tensors.len(), "Unexpected Qwen tensors")?;
    let tokenizer = QwenTokenizer::parse(
        &files.read("qwen35_tokenizer.json", 64 * MIB, Some(&m.tokenizer_sha256))?,
        m.vocabulary,
    )?;
    let weights = Weights::load(
        ctx,
        files.open("qwen35_weights.bin")?,
        &m.tensors,
        m.weight_bytes,
        &m.weight_sha256,
        layout,
    )?;
    Ok((m, tokenizer, weights))
}
