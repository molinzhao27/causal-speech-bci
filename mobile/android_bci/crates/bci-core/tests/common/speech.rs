#![forbid(unsafe_code)]
use bci_core::{pack_io::physical_order, sha256};
use serde_json::{json, Value};

// A complete tiny, zero-weight network. Keep the fixture's shape directory
// independent of the runtime validator, including quantization and padding.
pub fn speech_manifest(live: bool, fp32: bool, mixed: bool) -> Value {
    let mut tensors = json!({});
    let mut end = 0usize;
    let quant = if mixed { "mixed_w4_w6" } else { "w8" };
    let mut add = |key: &str, rows: usize, cols: usize, raw_bits: usize| {
        let raw = raw_bits != 0;
        let bits = if raw {
            raw_bits
        } else if key == "ctc" {
            16
        } else if mixed && key == "vocab" {
            8
        } else if mixed && (key.ends_with(".fc1") || key.ends_with(".fc2")) {
            4
        } else if mixed {
            6
        } else {
            8
        };
        let stride = cols.next_multiple_of(32);
        let group = if raw || bits == 16 {
            0
        } else if bits == 8 {
            stride
        } else {
            32
        };
        let bytes = if raw {
            rows * cols * bits / 8
        } else {
            rows * (stride * bits / 8
                + match bits {
                    8 => 4,
                    4 | 6 => stride / 8,
                    _ => 0,
                }
                + 2)
        };
        let offset = end.next_multiple_of(256);
        tensors[key] = json!({"rows":rows,"cols":cols,"bits":bits,"raw":raw,"group":group,"bytes":bytes,"offset":offset});
        end = offset + bytes;
    };
    add("vocab", 8, 64, 0);
    for side in ["enc", "dec"] {
        for (key, r, c, b) in [
            ("self_ln", 2, 64, 16),
            ("qkv", 192, 64, 0),
            ("out", 64, 64, 0),
            ("ff_ln", 2, 64, 16),
            ("fc1", 72, 64, 0),
            ("fc2", 64, 72, 0),
        ] {
            add(&format!("{side}.0.{key}"), r, c, b);
        }
        add(&format!("{side}.ln"), 2, 64, 16);
    }
    add("dec.0.cross_ln", 2, 64, 16);
    add("dec.0.cross_q", 64, 64, 0);
    add("dec.0.cross_out", 64, 64, 0);
    add("cross_kv", 128, 64, 0);
    for (key, c, w) in [
        ("down.0", 128, 2),
        ("down.1", 2, 2),
        ("down.2", 2, 2),
        ("down.3", 2, 2),
        ("mid", 2, 4),
        ("refine.0", 4, 2),
        ("refine.1", 4, 2),
        ("refine.2", 4, 2),
        ("refine.3", 4, 2),
    ] {
        add(&format!("{key}.0"), w, 3 * c, 0);
        add(&format!("{key}.0.ln"), 2, w, 16);
        add(&format!("{key}.1"), w, 3 * w, 0);
        add(&format!("{key}.1.ln"), 2, w, 16);
    }
    for i in 0..4 {
        add(
            &format!("up.{i}"),
            if live { 2 } else { 4 },
            if i == 0 { 4 } else { 2 },
            0,
        );
    }
    add("project", 64, 2, 0);
    if live {
        add("ctc", 3, 64, 0);
        add("ctc.ln", 2, 64, 16);
        add("smooth", 1, 7, if fp32 { 32 } else { 16 });
    } else {
        add("smooth", 1, 13, 32);
    }
    let len = end.next_multiple_of(16384);
    let mut root = json!({
        "schema_version":if live {3} else {1}, "split":"val", "val_index_sha256":sha256(b"validation"),
        "checkpoint_sha256":"synthetic","is_architecture_stub":true,
        "d_model":64,"n_heads":1,"in_channels":128,"vocab_size":8,
        "day_affines":{"day_ids":[8,3],"channel_order":physical_order(128).unwrap(),"dtype":if fp32 {"<f4"} else {"<f2"}}
    });
    let mut spec = json!({"n_enc_layers":1,"n_dec_layers":1,"widths":[2,2,2,2],
        "quant_mode":quant,"tensors":tensors,"weight_bytes":len,"weight_sha256":sha256(&vec![0;len]),
        "sidecar_sha256":{}});
    if live {
        spec.as_object_mut().unwrap().append(
            json!({"version":2,"kv_cache":"fp16",
            "quant_overrides":if mixed {json!({"vocab":8})}else{json!({})},
            "ffn_dim":72,"decoder_ffn_dim":72,"encoder_quant":quant,"unet_causal_mode":"frame_ln",
            "ctc_tap":"encoder","ctc_classes":3,"blank_id":0,"center_tau":0,"lookahead_bins":0})
            .as_object_mut()
            .unwrap(),
        );
        root.as_object_mut().unwrap().append(
            json!({"arch_variant":"metal","attn_impl":"flash",
            "quant":quant,"functions":{},"n_layers":1,"chunk_bins":16,"prefix_sink_bins":4,
            "max_source_positions":100,"neural_capacity":96,"pass2_max_bins":96,"prefill_len":8,
            "cache_size":64,"metal":spec,"calibration":{"packed_bytes":len}})
            .as_object_mut()
            .unwrap(),
        );
    } else {
        root.as_object_mut()
            .unwrap()
            .append(spec.as_object_mut().unwrap());
        root.as_object_mut().unwrap().append(
            json!({"enc_ffn_dim":72,"dec_ffn_dim":72,"condition":"zero_shot",
            "capacity_bins":1500,"max_target_positions":64,"eval_smooth_sd":1.25,"smooth_taps":13,
            "group_norm_eps":1e-5,"has_day_input":true,"has_latent_adapter":false,
            "channel_order":physical_order(128).unwrap(),"pre_adapter_kind":0})
            .as_object_mut()
            .unwrap(),
        );
    }
    root
}
