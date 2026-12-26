use super::{archive::Archive, fp, fp16, hash, samples, Pack, Weights};
use serde_json::{json, Value};

pub const C: usize = 256;
pub const D: usize = 64;
pub const EOS: i32 = 24;
pub const WAIT: i32 = 25;
pub const PREFIX: &[i32] = &[26, 27];
const VOCAB: usize = 32;
const WIDTHS: [usize; 4] = [8, 8, 8, 8];
const SINK: usize = 4;
const CACHE: usize = 64;
const CAP: usize = 96;

impl Weights {
    fn linear(&mut self, key: &str, rows: usize, cols: usize) {
        let stride = cols.next_multiple_of(32);
        let values = samples(rows * stride, self.data.len() + cols);
        let mut payload = Vec::new();
        let (bits, group) = if key == "ctc" {
            payload.extend(fp(values.map(|v| v as f32 / 2048.0), false));
            (16, 0)
        } else {
            payload.extend(values.map(|v| v as u8));
            for j in 0..rows {
                payload.extend(fp16((1.0 + (j % 3) as f32 / 32.0) / 2048.0));
                payload.extend([0, 0]);
            }
            (8, stride)
        };
        for j in 0..rows {
            // Exercise the English vocabulary mask and two different
            // normalizers. Non-lexical IDs have deliberately large logits.
            let bias = if key == "vocab" && j > WAIT as usize {
                3.0
            } else {
                j as f32 * 0.0002
            };
            payload.extend(fp16(bias));
        }
        self.insert(key, (rows, cols), bits, group, false, &payload);
    }
    fn ln(&mut self, name: &str, width: usize) {
        let v = (0..width * 2).map(|i| if i < width { 1.0 } else { 0.0 });
        self.insert(name, (2, width), 16, 0, true, &fp(v, false));
    }
    fn pair(&mut self, key: &str, input: usize, width: usize) {
        for (layer, c) in [input, width].into_iter().enumerate() {
            self.linear(&format!("{key}.{layer}"), width, 3 * c);
            self.ln(&format!("{key}.{layer}.ln"), width);
        }
    }

    fn speech(&mut self, live: bool, fp32: bool) {
        self.linear("vocab", VOCAB, D);
        for kind in ["enc", "dec"] {
            let p = format!("{kind}.0.");
            self.ln(&format!("{p}self_ln"), D);
            self.linear(&format!("{p}qkv"), 3 * D, D);
            self.linear(&format!("{p}out"), D, D);
            if kind == "dec" {
                self.ln(&format!("{p}cross_ln"), D);
                self.linear(&format!("{p}cross_q"), D, D);
                self.linear(&format!("{p}cross_out"), D, D);
            }
            self.ln(&format!("{p}ff_ln"), D);
            self.linear(&format!("{p}fc1"), 96, D);
            self.linear(&format!("{p}fc2"), D, 96);
            self.ln(&format!("{kind}.ln"), D);
        }
        self.linear("cross_kv", 2 * D, D);
        let mut input = C;
        for (i, width) in WIDTHS.into_iter().enumerate() {
            self.pair(&format!("down.{i}"), input, width);
            input = width;
        }
        self.pair("mid", input, 2 * input);
        input *= 2;
        for (i, width) in WIDTHS.into_iter().rev().enumerate() {
            self.linear(
                &format!("up.{i}"),
                if live { width } else { 2 * width },
                input,
            );
            self.pair(&format!("refine.{i}"), 2 * width, width);
            input = width;
        }
        self.linear("project", D, input);
        if live {
            self.ln("ctc.ln", D);
            self.linear("ctc", 17, D);
        } else {
            let values = (0..D * D).map(|i| if i % (D + 1) == 0 { 0.98 } else { 0.0 });
            self.insert(
                "latent_adapter.weight",
                (D, D),
                32,
                0,
                true,
                &fp(values, true),
            );
            self.insert(
                "latent_adapter.bias",
                (1, D),
                32,
                0,
                true,
                &fp((0..D).map(|i| i as f32 * 0.005), true),
            );
        }
        let n = if live { 7 } else { 13 };
        let mut taps: Vec<_> = (0..n)
            .map(|i| (-0.5 * ((i as f32 - 6.0) / 1.25).powi(2)).exp())
            .collect();
        let sum: f32 = taps.iter().sum();
        for v in &mut taps {
            *v /= sum;
        }
        self.insert(
            "smooth",
            (1, n),
            if fp32 { 32 } else { 16 },
            0,
            true,
            &fp(taps, fp32),
        );
    }
}

fn sidecars(dir: &Pack, live: bool, fp32: bool) -> Value {
    let mut npz = Archive::default();
    let mut header = json!({"prefix_tokens":PREFIX,"eos_id":EOS,"suppress_tokens":[1,2],"begin_suppress_tokens":[0]});
    if live {
        header["wait_id"] = WAIT.into();
    }
    let meta = dir.put_json("tokenizer_meta.json", &header);
    header["tokenizer_sha256"] = meta.clone().into();
    let mut lexicon = serde_json::to_vec(&header).unwrap();
    lexicon.push(0);
    for i in 0..EOS {
        let piece = format!(" w{i}");
        lexicon.extend((piece.len() as u16).to_le_bytes());
        lexicon.extend(piece.as_bytes());
    }
    npz.add("byte_decoder", &[lexicon.len()], "|u1", &lexicon);
    let mut add = |name: &str, shape: &[usize], f32_data: bool| {
        let values = samples(shape.iter().product(), name.len()).map(|v| v as f32 / 1024.0);
        npz.add(
            name,
            shape,
            if f32_data { "<f4" } else { "<f2" },
            &fp(values, f32_data),
        );
    };
    add(
        "enc_embed_positions",
        &[if live { CAP + SINK } else { 1500 }, D],
        true,
    );
    add("dec_embed_positions", &[CACHE, D], true);
    if live {
        add("prefix_sink", &[SINK, D], true);
        add("mode_embedding", &[2, D], true);
        for key in [
            "enc_k_cache",
            "enc_v_cache",
            "cross_k_cache",
            "cross_v_cache",
        ] {
            add(key, &[1, 1, SINK, D], false);
        }
    }
    let npz_name = if live {
        "sink_states.npz"
    } else {
        "fettuccine_sidecars.npz"
    };
    let mut affines = Vec::new();
    for day in [8, 3] {
        // Deliberately place the minimum day second. The ILME background
        // should never use the first entry merely because it is convenient.
        for j in 0..C {
            for k in 0..128 {
                affines.push(if (j + day) % 128 == k { 1.0 } else { 0.0 });
            }
        }
        affines.extend((0..C).map(|j| (j as f32 - 100.5) * day as f32 / 1337.0));
    }
    json!({"day_affines.bin":dir.put("day_affines.bin",&fp(affines,fp32)),
        npz_name:dir.put(npz_name,&npz.finish()),"tokenizer_meta.json":meta})
}

/// Each live profile picks a different CTC tap, entry, precision, and U-Net.
pub fn speech_pack(live: bool, stationary: bool) -> Pack {
    let dir = Pack::new();
    let fp32 = !live || stationary;
    let mut w = Weights::new();
    w.speech(live, fp32);
    let weights = w.save(
        &dir,
        if live {
            "metal_weights.bin"
        } else {
            "fettuccine_weights.bin"
        },
    );
    let order: Vec<_> = (32..96)
        .chain(160..224)
        .chain(0..32)
        .chain(96..160)
        .chain(224..256)
        .collect();
    let mut root = json!({
        "split":"val","val_index_sha256":hash(b"validation"),"checkpoint_sha256":hash(b"fixture"),
        "is_architecture_stub":true,"d_model":D,"n_heads":1,"in_channels":C,"vocab_size":VOCAB,
        "day_affines":{"dtype":if fp32 {"<f4"} else {"<f2"},"channel_order":order,"day_ids":[8,3]}
    });
    let mut spec = json!({"widths":WIDTHS,"quant_mode":"w8","n_enc_layers":1,"n_dec_layers":1,
        "weight_bytes":w.data.len(),"weight_sha256":weights,"tensors":w.entries,
        "sidecar_sha256":sidecars(&dir,live,fp32)});
    if live {
        spec.as_object_mut().unwrap().extend(json!({
            "version":2,"lookahead_bins":0,"encoder_quant":"w8","ffn_dim":96,"decoder_ffn_dim":96,
            "ctc_classes":17,"blank_id":0,"center_tau":15.5,"kv_cache":"fp16","quant_overrides":{},
            "ctc_tap":if stationary {"adapter"} else {"encoder"},
            "unet_causal_mode":if stationary {"frame_ln_stationary"} else {"frame_ln"},
            "neural_entry_mode":if stationary {"double_gelu"} else {"single_gelu"}
        }).as_object().unwrap().clone());
        root.as_object_mut().unwrap().extend(json!({
            "schema_version":3,"arch_variant":"metal","quant":"w8","attn_impl":"flash","functions":[],
            "n_layers":1,"chunk_bins":16,"prefix_sink_bins":SINK,"max_source_positions":CAP+SINK,
            "neural_capacity":CAP,"pass2_max_bins":CAP,"prefill_len":16,"cache_size":CACHE,"metal":spec
        }).as_object().unwrap().clone());
        dir.put_json("bundle_manifest.json", &root);
    } else {
        root.as_object_mut()
            .unwrap()
            .extend(spec.as_object().unwrap().clone());
        root.as_object_mut().unwrap().extend(json!({
            "schema_version":1,"condition":"latent","enc_ffn_dim":96,"dec_ffn_dim":96,"adapter_day":8,
            "capacity_bins":1500,"max_target_positions":CACHE,"eval_smooth_sd":1.25,"smooth_taps":13,
            "group_norm_eps":1e-5,"has_day_input":true,"has_latent_adapter":true,
            "channel_order":order,"pre_adapter_kind":0
        }).as_object().unwrap().clone());
        dir.put_json("fettuccine_manifest.json", &root);
    }
    dir
}
