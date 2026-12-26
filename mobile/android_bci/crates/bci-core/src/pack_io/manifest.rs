//! Decode untrusted wire manifests into the validated backend contract.
#![forbid(unsafe_code)]
use super::*;

fn tensor_directory(obj: &Value, size: u64, qwen: bool) -> Result<Tensors> {
    let entries = obj
        .as_object()
        .ok_or_else(|| pack_error("missing tensor directory"))?;
    // Large Qwen packs exceed 4 GiB even in W4. Keep the speech limit
    // and bound the largest supported language pack (9B, FP16, untied).
    let limit = if qwen {
        24_u64 << 30
    } else {
        u64::from(u32::MAX)
    };
    require(
        (1..4096).contains(&entries.len()) && (1..=limit.min(isize::MAX as u64)).contains(&size),
        "invalid tensor directory or size",
    )?;
    let mut tensors = HashMap::with_capacity(entries.len());
    for (name, t) in entries {
        let offset: u64 = field(t, "offset")?;
        let bytes: u64 = field(t, "bytes")?;
        let rows: u32 = field(t, "rows")?;
        let cols: u32 = field(t, "cols")?;
        let bits: u32 = field(t, "bits")?;
        require(
            (1..=1048576).contains(&rows)
                && (1..=65536).contains(&cols)
                && offset < size
                && bytes > 0
                && bytes <= size - offset
                && offset % 256 == 0,
            "tensor out of range",
        )?;
        let (raw, group, expected) = if qwen {
            if bits == 0 {
                (true, 0, u64::from(rows) * u64::from(cols) * 4)
            } else {
                require(rows % 8 == 0 && cols % 32 == 0, "invalid Qwen tile extent")?;
                (
                    false,
                    if bits == 16 { 0 } else { 32 },
                    u64::from(rows / 8) * u64::from(cols / 32) * tile_bytes(bits)? as u64,
                )
            }
        } else {
            let group: u32 = field(t, "group")?;
            let raw: bool = field(t, "raw")?;
            let stride = cols.next_multiple_of(32);
            let row_bytes = if raw {
                require(
                    group == 0 && matches!(bits, 16 | 32),
                    "invalid raw tensor storage",
                )?;
                cols * (bits / 8)
            } else {
                require(
                    matches!(bits, 4 | 6 | 8 | 16)
                        && group
                            == match bits {
                                16 => 0,
                                8 => stride,
                                _ => 32,
                            },
                    "invalid precision or group",
                )?;
                stride * bits / 8 + (4 * stride).checked_div(group).unwrap_or(0) + 2
            };
            (raw, group, u64::from(rows) * u64::from(row_bytes))
        };
        if bytes != expected {
            return Err(pack_error(format!("incorrect byte count for {name}")));
        }
        tensors.insert(
            name.clone(),
            TensorEntry {
                offset,
                bytes,
                rows,
                cols,
                bits,
                group,
                raw,
            },
        );
    }
    let mut end = 0u64;
    for t in sorted_tensors(&tensors) {
        require(
            t.offset == end.next_multiple_of(256),
            "unexpected tensor gap or overlap",
        )?;
        end = t.offset + t.bytes;
    }
    require(
        size == end.next_multiple_of(16384),
        "incorrect packed weight page padding",
    )?;
    Ok(tensors)
}

fn day_spec(obj: &Value, channels: u32) -> Result<DayAffinesSpec> {
    let day_ids: Vec<i32> = field(obj, "day_ids")?;
    let channel_order: Vec<u32> = field(obj, "channel_order")?;
    require(
        (1..=4096).contains(&day_ids.len())
            && day_ids.iter().all(|&d| d >= 0)
            && day_ids.iter().collect::<HashSet<_>>().len() == day_ids.len()
            && channel_order == physical_order(channels)?
            && (obj["dtype"] == "<f4" || obj["dtype"] == "<f2"),
        "invalid day IDs, physical channel order or affine dtype",
    )?;
    Ok(DayAffinesSpec {
        day_ids,
        channel_order,
        fp32: obj["dtype"] == "<f4",
    })
}

struct Speech {
    schema_version: u32,
    split: String,
    checkpoint_sha256: String,
    val_index_sha256: String,
    is_architecture_stub: bool,
    d_model: u32,
    n_heads: u32,
    in_channels: u32,
    vocab_size: u32,
    n_enc_layers: u32,
    n_dec_layers: u32,
    enc_ffn_dim: u32,
    dec_ffn_dim: u32,
    widths: Vec<u32>,
    quant_mode: QuantMode,
    weight_bytes: u64,
    weight_sha256: String,
    sidecar_sha256: Digests,
    tensors: Tensors,
}

impl Speech {
    fn parse(root: &Value, live: bool) -> Result<Self> {
        let spec = if live { &root["metal"] } else { root };
        let split: String = field(root, "split")?;
        let val_index_sha256: String = field(root, "val_index_sha256")?;
        require_val(&split, &val_index_sha256, None)?;
        let schema_version: u32 = field(root, "schema_version")?;
        let checkpoint_sha256: String = field(root, "checkpoint_sha256")?;
        let is_architecture_stub = field(root, "is_architecture_stub")?;
        let d_model: u32 = field(root, "d_model")?;
        let n_heads: u32 = field(root, "n_heads")?;
        let in_channels: u32 = field(root, "in_channels")?;
        let vocab_size: u32 = field(root, "vocab_size")?;
        let n_enc_layers: u32 = field(spec, "n_enc_layers")?;
        let n_dec_layers: u32 = field(spec, "n_dec_layers")?;
        let enc_ffn_dim: u32 = field(spec, if live { "ffn_dim" } else { "enc_ffn_dim" })?;
        let dec_ffn_dim: u32 = field(
            spec,
            if live {
                "decoder_ffn_dim"
            } else {
                "dec_ffn_dim"
            },
        )?;
        let widths: Vec<u32> = field(spec, "widths")?;
        let quant_mode = QuantMode::from_str_name(&field::<String>(spec, "quant_mode")?)?;
        let weight_bytes = field(spec, "weight_bytes")?;
        let weight_sha256: String = field(spec, "weight_sha256")?;
        let sidecar_sha256: Digests = field(spec, "sidecar_sha256")?;
        require(
            schema_version == if live { 3 } else { 1 }
                && is_sha256(&weight_sha256)
                && !checkpoint_sha256.is_empty()
                && (2..=2048).contains(&d_model)
                && d_model % 2 == 0
                && d_model.checked_rem(n_heads) == Some(0)
                && d_model / n_heads <= 256
                && (1..=32).contains(&n_enc_layers)
                && (1..=64).contains(&n_dec_layers)
                && (1..=16384).contains(&enc_ffn_dim)
                && (1..=16384).contains(&dec_ffn_dim)
                && matches!(in_channels, 128 | 256 | 512)
                && (4..=131072).contains(&vocab_size)
                && (1..=4).contains(&widths.len())
                && widths.iter().all(|w| (1..=4096).contains(w)),
            "unsupported speech pack geometry, digest or schema",
        )?;
        require(
            sidecar_sha256.values().all(|s| is_sha256(s)),
            "invalid sidecar digest",
        )?;
        let tensors = tensor_directory(&spec["tensors"], weight_bytes, false)?;
        Ok(Self {
            schema_version,
            split,
            checkpoint_sha256,
            val_index_sha256,
            is_architecture_stub,
            d_model,
            n_heads,
            in_channels,
            vocab_size,
            n_enc_layers,
            n_dec_layers,
            enc_ffn_dim,
            dec_ffn_dim,
            widths,
            quant_mode,
            weight_bytes,
            weight_sha256,
            sidecar_sha256,
            tensors,
        })
    }

    fn check_tensors(&self, profile: Profile<'_>) -> Result<()> {
        let d = self.d_model;
        let mut checked = 0;
        let mut tensor = |key: &str, rows, cols, raw_bits| -> Result<()> {
            let t = self
                .tensors
                .get(key)
                .ok_or_else(|| pack_error(format!("missing tensor {key}")))?;
            let default = match self.quant_mode {
                QuantMode::MixedW4W6 if key.ends_with(".fc1") || key.ends_with(".fc2") => 4,
                QuantMode::MixedW4W6 => 6,
                q => q as u32,
            };
            let bits = match profile {
                _ if raw_bits != 0 => raw_bits,
                _ if key == "ctc" => 16,
                Profile::Live { overrides, .. } => overrides.get(key).copied().unwrap_or(default),
                Profile::Offline { .. } => default,
            };
            if t.rows != rows || t.cols != cols || t.raw != (raw_bits != 0) || t.bits != bits {
                return Err(pack_error(format!("bad shape or precision for {key}")));
            }
            checked += 1;
            Ok(())
        };
        tensor("vocab", self.vocab_size, d, 0)?;
        for (key, count, ff) in [
            ("dec", self.n_dec_layers, self.dec_ffn_dim),
            ("enc", self.n_enc_layers, self.enc_ffn_dim),
        ] {
            for i in 0..count {
                let p = format!("{key}.{i}");
                tensor(&format!("{p}.self_ln"), 2, d, 16)?;
                tensor(&format!("{p}.qkv"), 3 * d, d, 0)?;
                tensor(&format!("{p}.out"), d, d, 0)?;
                if key == "dec" {
                    tensor(&format!("{p}.cross_ln"), 2, d, 16)?;
                    tensor(&format!("{p}.cross_q"), d, d, 0)?;
                    tensor(&format!("{p}.cross_out"), d, d, 0)?;
                }
                tensor(&format!("{p}.ff_ln"), 2, d, 16)?;
                tensor(&format!("{p}.fc1"), ff, d, 0)?;
                tensor(&format!("{p}.fc2"), d, ff, 0)?;
            }
            tensor(&format!("{key}.ln"), 2, d, 16)?;
        }
        tensor("cross_kv", 2 * d * self.n_dec_layers, d, 0)?;
        let mut ch = self.in_channels;
        let down = self
            .widths
            .iter()
            .enumerate()
            .map(|(i, &w)| (format!("down.{i}"), w));
        let mid = std::iter::once(("mid".to_owned(), 2 * self.widths[self.widths.len() - 1]));
        let up = self
            .widths
            .iter()
            .rev()
            .enumerate()
            .map(|(i, &w)| (format!("refine.{i}"), w));
        for (index, (key, w)) in down.chain(mid).chain(up).enumerate() {
            if index > self.widths.len() {
                let i = index - self.widths.len() - 1;
                tensor(
                    &format!("up.{i}"),
                    if matches!(profile, Profile::Live { .. }) {
                        w
                    } else {
                        2 * w
                    },
                    ch,
                    0,
                )?;
                ch = 2 * w;
            }
            tensor(&format!("{key}.0"), w, 3 * ch, 0)?;
            tensor(&format!("{key}.0.ln"), 2, w, 16)?;
            tensor(&format!("{key}.1"), w, 3 * w, 0)?;
            tensor(&format!("{key}.1.ln"), 2, w, 16)?;
            ch = w;
        }
        tensor("project", d, ch, 0)?;
        match profile {
            Profile::Live {
                fp32, ctc_classes, ..
            } => {
                tensor("smooth", 1, 7, if fp32 { 32 } else { 16 })?;
                tensor("ctc.ln", 2, d, 16)?;
                tensor("ctc", ctc_classes, d, 0)?;
            }
            Profile::Offline { adapter, latent } => {
                tensor("smooth", 1, 13, 32)?;
                let mut check = |name: &str, c, cols| -> Result<()> {
                    tensor(&format!("{name}.weight"), c, cols, 32)?;
                    for suffix in ["gain", "bias"] {
                        let key = format!("{name}.{suffix}");
                        if self.tensors.contains_key(&key) {
                            tensor(&key, 1, c, 32)?;
                        }
                    }
                    Ok(())
                };
                if adapter != FettuccinePreAdapterKind::None {
                    check(
                        "pre_adapter",
                        self.in_channels,
                        if adapter == FettuccinePreAdapterKind::Dense {
                            self.in_channels
                        } else {
                            128
                        },
                    )?;
                }
                if latent {
                    check("latent_adapter", d, d)?;
                }
            }
        }
        require(
            checked == self.tensors.len(),
            "extraneous speech pack tensors",
        )
    }
}

enum Profile<'a> {
    Live {
        overrides: &'a HashMap<String, u32>,
        fp32: bool,
        ctc_classes: u32,
    },
    Offline {
        adapter: FettuccinePreAdapterKind,
        latent: bool,
    },
}

pub fn parse_sirloin_manifest(bytes: &[u8]) -> Result<SirloinManifest> {
    let root = parse(bytes)?;
    let spec = &root["metal"];
    require(
        root["arch_variant"] == "metal"
            && root["attn_impl"] == "flash"
            && (root["functions"].as_object().is_some_and(|o| o.is_empty())
                || root["functions"].as_array().is_some_and(|a| a.is_empty())),
        "expected standalone Metal SIRLOIN, hybrid CoreML packs are unsupported",
    )?;
    let s = Speech::parse(&root, true)?;
    let metal_version: u32 = field(spec, "version")?;
    let chunk_bins: u32 = field(&root, "chunk_bins")?;
    let prefix_sink_bins: u32 = field(&root, "prefix_sink_bins")?;
    let max_source_positions: u32 = field(&root, "max_source_positions")?;
    let neural_capacity: u32 = field(&root, "neural_capacity")?;
    let pass2_max_bins: u32 = field(&root, "pass2_max_bins")?;
    let prefill_len: u32 = field(&root, "prefill_len")?;
    let cache_size: u32 = field(&root, "cache_size")?;
    let ctc_classes: u32 = field(spec, "ctc_classes")?;
    let blank_id: u32 = field(spec, "blank_id")?;
    let center_tau: f32 = field(spec, "center_tau")?;
    let lookahead_bins: u32 = field(spec, "lookahead_bins")?;
    let day_affines = day_spec(&root["day_affines"], s.in_channels)?;
    let fp32_preprocess = day_affines.fp32;
    require(
        spec["quant_mode"] == root["quant"]
            && spec["encoder_quant"] == root["quant"]
            && field::<u32>(&root, "n_layers")? == s.n_enc_layers
            && lookahead_bins == 0
            && optional::<u32>(&root, "lookahead_bins")?.unwrap_or(0) == 0
            && chunk_bins == 16
            && (1..=16).contains(&prefix_sink_bins)
            && (prefix_sink_bins + 16..=32768).contains(&max_source_positions)
            && neural_capacity == max_source_positions - prefix_sink_bins
            && (pass2_max_bins == 0 || (metal_version == 2 && pass2_max_bins == neural_capacity))
            && prefill_len > 0
            && prefill_len <= cache_size
            && cache_size <= 2048
            && ctc_classes <= 4096
            && blank_id < ctc_classes
            && center_tau.is_finite()
            && center_tau >= 0.
            && 2 * u64::from(max_source_positions)
                * u64::from(s.d_model)
                * u64::from(s.n_enc_layers.max(s.n_dec_layers))
                <= 1 << 32,
        "invalid standalone SIRLOIN geometry or noncausal pack",
    )?;
    let unet_causal_mode = match spec["unet_causal_mode"].as_str() {
        Some("frame_ln_stationary") => UnetCausalMode::FrameLnStationary,
        Some("frame_ln") => UnetCausalMode::FrameLn,
        _ => return Err(pack_error("unsupported SIRLOIN U-Net mode")),
    };
    let neural_entry_mode = match optional::<String>(spec, "neural_entry_mode")?.as_deref() {
        None | Some("double_gelu") => NeuralEntryMode::DoubleGelu,
        Some("single_gelu") => NeuralEntryMode::SingleGelu,
        _ => return Err(pack_error("unsupported SIRLOIN neural entry mode")),
    };
    let ctc_tap = match spec["ctc_tap"].as_str() {
        Some("adapter") => CtcTapMode::Adapter,
        Some("encoder") => CtcTapMode::Encoder,
        _ => return Err(pack_error("unsupported SIRLOIN CTC tap")),
    };
    let (kv_cache, quant_overrides) = match metal_version {
        1 => {
            require(
                spec.get("kv_cache").is_none()
                    && spec.get("quant_overrides").is_none()
                    && s.quant_mode != QuantMode::MixedW4W6
                    && !fp32_preprocess,
                "invalid Metal v1 profile",
            )?;
            (KvCacheMode::Fp16, HashMap::new())
        }
        2 => {
            let kv = KvCacheMode::from_str_name(&field::<String>(spec, "kv_cache")?)?;
            if matches!(kv, KvCacheMode::Q11_0 | KvCacheMode::Q8CrossBlocks) {
                require(
                    s.d_model / s.n_heads == 64,
                    "Q11 and grouped cross KV require 64-wide heads",
                )?;
            }
            let overrides: HashMap<String, u32> = field(spec, "quant_overrides")?;
            for (key, bits) in &overrides {
                require(
                    key != "ctc"
                        && s.tensors.get(key).is_some_and(|t| !t.raw)
                        && matches!(bits, 4 | 6 | 8 | 16),
                    "invalid or protected quantization override",
                )?;
            }
            (kv, overrides)
        }
        _ => return Err(pack_error("unsupported Metal version")),
    };
    if let Some(packed) = optional::<u64>(&root["calibration"], "packed_bytes")? {
        require(
            packed == s.weight_bytes,
            "calibration.packed_bytes mismatch",
        )?;
    }
    s.check_tensors(Profile::Live {
        overrides: &quant_overrides,
        fp32: fp32_preprocess,
        ctc_classes,
    })?;
    Ok(SirloinManifest {
        schema_version: s.schema_version,
        split: s.split,
        checkpoint_sha256: s.checkpoint_sha256,
        val_index_sha256: s.val_index_sha256,
        is_architecture_stub: s.is_architecture_stub,
        d_model: s.d_model,
        n_heads: s.n_heads,
        n_enc_layers: s.n_enc_layers,
        n_dec_layers: s.n_dec_layers,
        enc_ffn_dim: s.enc_ffn_dim,
        dec_ffn_dim: s.dec_ffn_dim,
        in_channels: s.in_channels,
        vocab_size: s.vocab_size,
        widths: s.widths,
        quant_mode: s.quant_mode,
        tensors: s.tensors,
        weight_bytes: s.weight_bytes,
        weight_sha256: s.weight_sha256,
        sidecar_sha256: s.sidecar_sha256,
        metal_version,
        chunk_bins,
        prefix_sink_bins,
        max_source_positions,
        neural_capacity,
        pass2_max_bins,
        prefill_len,
        cache_size,
        ctc_classes,
        blank_id,
        center_tau,
        lookahead_bins,
        day_affines,
        fp32_preprocess,
        unet_causal_mode,
        neural_entry_mode,
        ctc_tap,
        kv_cache,
        quant_overrides,
    })
}

pub fn parse_fettuccine_manifest(bytes: &[u8]) -> Result<FettuccineManifest> {
    let root = parse(bytes)?;
    let s = Speech::parse(&root, false)?;
    let capacity_bins: u32 = field(&root, "capacity_bins")?;
    let max_target_positions: u32 = field(&root, "max_target_positions")?;
    let condition = field(&root, "condition")?;
    let eval_smooth_sd: f32 = field(&root, "eval_smooth_sd")?;
    let smooth_taps = field(&root, "smooth_taps")?;
    let group_norm_eps: f32 = field(&root, "group_norm_eps")?;
    let has_day_input = field(&root, "has_day_input")?;
    let has_latent_adapter = field(&root, "has_latent_adapter")?;
    let channel_order: Vec<u32> = field(&root, "channel_order")?;
    let pre_adapter_kind = match field::<u32>(&root, "pre_adapter_kind")? {
        0 => FettuccinePreAdapterKind::None,
        1 => FettuccinePreAdapterKind::BlockDiagonal128,
        2 => FettuccinePreAdapterKind::Dense,
        _ => return Err(pack_error("invalid FETTUCCINE pre-adapter")),
    };
    let adapter_day: Option<i32> = optional(&root, "adapter_day")?;
    require(
        adapter_day.unwrap_or(0) >= 0,
        "FETTUCCINE adapter_day must be nonnegative",
    )?;
    require(
        capacity_bins == 1500
            && (1..=4096).contains(&max_target_positions)
            && smooth_taps == 13
            && eval_smooth_sd == 1.25
            && group_norm_eps == 1e-5
            && s.widths.len() == 4
            && channel_order == physical_order(s.in_channels)?,
        "invalid offline FETTUCCINE geometry",
    )?;
    let day_affines = if has_day_input {
        day_spec(&root["day_affines"], s.in_channels)?
    } else {
        DayAffinesSpec::default()
    };
    s.check_tensors(Profile::Offline {
        adapter: pre_adapter_kind,
        latent: has_latent_adapter,
    })?;
    Ok(FettuccineManifest {
        schema_version: s.schema_version,
        split: s.split,
        checkpoint_sha256: s.checkpoint_sha256,
        val_index_sha256: s.val_index_sha256,
        is_architecture_stub: s.is_architecture_stub,
        d_model: s.d_model,
        n_heads: s.n_heads,
        n_enc_layers: s.n_enc_layers,
        n_dec_layers: s.n_dec_layers,
        enc_ffn_dim: s.enc_ffn_dim,
        dec_ffn_dim: s.dec_ffn_dim,
        in_channels: s.in_channels,
        vocab_size: s.vocab_size,
        widths: s.widths,
        quant_mode: s.quant_mode,
        tensors: s.tensors,
        weight_bytes: s.weight_bytes,
        weight_sha256: s.weight_sha256,
        sidecar_sha256: s.sidecar_sha256,
        condition,
        adapter_day,
        capacity_bins,
        max_target_positions,
        eval_smooth_sd,
        smooth_taps,
        group_norm_eps,
        has_day_input,
        has_latent_adapter,
        pre_adapter_kind,
        channel_order,
        day_affines,
    })
}

pub fn parse_qwen35_manifest(bytes: &[u8]) -> Result<Qwen35Manifest> {
    let root = parse(bytes)?;
    let schema: u32 = field(&root, "schema")?;
    let layout = optional::<String>(&root, "layout")?;
    require(
        matches!(
            (schema, layout.as_deref()),
            (1, None | Some("metal_simd")) | (2, Some("linear"))
        ),
        "invalid Qwen3.5 schema or layout",
    )?;
    // Some Apple language-only packs predate validation index binding.
    if schema == 2 || root.get("split").is_some() {
        require(root["split"] == "val", "expected a validation Qwen3.5 pack")?;
    }
    let val_index_sha256: Option<String> = optional(&root, "val_index_sha256")?;
    if schema == 2 || root.get("split").is_some() || val_index_sha256.is_some() {
        require_val("val", val_index_sha256.as_deref().unwrap_or_default(), None)?;
    }
    let layer_types: Vec<String> = field(&root, "layerTypes")?;
    let weight_bytes = field(&root, "weightBytes")?;
    let m = Qwen35Manifest {
        schema,
        model_name: field(&root, "modelName")?,
        revision: field(&root, "revision")?,
        hidden: field(&root, "hidden")?,
        intermediate: field(&root, "intermediate")?,
        vocabulary: field(&root, "vocabulary")?,
        group_size: field(&root, "groupSize")?,
        num_layers: layer_types.len() as u32,
        layer_types,
        weight_bytes,
        tensors: tensor_directory(&root["tensors"], weight_bytes, true)?,
        weight_sha256: field(&root, "weightSHA256")?,
        tokenizer_sha256: field(&root, "tokenizerSHA256")?,
        val_index_sha256,
        refine: field(&root, "refine")?,
    };
    // Older packs omit the head counts. If supplied, they must agree
    // with the model and tensor layout, including grouped DeltaNet heads.
    for (field, expected) in [
        ("headDim", m.head_dim()),
        ("linearKeyHeadDim", 128),
        ("linearValueHeadDim", 128),
        ("linearNumKeyHeads", m.linear_num_key_heads()),
        ("linearNumValueHeads", m.linear_num_value_heads()),
        ("numAttentionHeads", m.num_attention_heads()),
        ("numKeyValueHeads", m.num_key_value_heads()),
    ] {
        require(
            root.get(field).is_none_or(|value| value == expected),
            "Qwen head count mismatch",
        )?;
    }
    require(
        root.get("tieWordEmbeddings")
            .is_none_or(|value| value == (m.hidden != 4096)),
        "Qwen embedding tying mismatch",
    )?;
    let tiny = (m.hidden, m.intermediate, m.vocabulary, m.num_layers) == (64, 128, 320, 2);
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
    require(
        (tiny || (full && m.vocabulary == 248320))
            && m.group_size == 32
            && !m.revision.is_empty()
            && is_sha256(&m.weight_sha256)
            && is_sha256(&m.tokenizer_sha256),
        "unsupported Qwen3.5 model geometry or digest",
    )?;
    let mut n = 0;
    let mut check = |key: &str, rows, cols, packed: bool| -> Result<()> {
        let valid = m
            .tensors
            .get(key)
            .is_some_and(|t| t.rows == rows && t.cols == cols && t.raw != packed);
        if !valid {
            return Err(pack_error(format!(
                "missing or malformed Qwen tensor {key}"
            )));
        }
        n += 1;
        Ok(())
    };
    check("vocab", m.vocabulary, m.hidden, true)?;
    if m.hidden == 4096 {
        check("lm_head", m.vocabulary, m.hidden, true)?;
    }
    check("norm", 1, m.hidden, false)?;
    for (i, kind) in m.layer_types.iter().enumerate() {
        let delta = if tiny { i == 0 } else { i % 4 != 3 };
        require(
            kind == if delta {
                "linear_attention"
            } else {
                "full_attention"
            },
            "invalid Qwen layer order",
        )?;
        check(&format!("{i}.pre"), 1, m.hidden, false)?;
        check(&format!("{i}.post"), 1, m.hidden, false)?;
        check(
            &format!("{i}.in"),
            if delta {
                m.linear_in_dim()
            } else {
                m.gqa_in_dim()
            },
            m.hidden,
            true,
        )?;
        check(&format!("{i}.out"), m.hidden, m.attn_out_dim(), true)?;
        if delta {
            check(&format!("{i}.ab"), m.linear_ab_rows(), m.hidden, false)?;
            check(&format!("{i}.conv"), 4, m.linear_qkv_dim(), false)?;
            check(&format!("{i}.gate"), 1, m.linear_gate_len(), false)?;
        } else {
            check(&format!("{i}.qk"), 1, 2 * m.head_dim(), false)?;
        }
        check(&format!("{i}.ff"), 2 * m.intermediate, m.hidden, true)?;
        check(&format!("{i}.down"), m.hidden, m.intermediate, true)?;
    }
    require(n == m.tensors.len(), "extraneous Qwen weights")?;
    Ok(m)
}
