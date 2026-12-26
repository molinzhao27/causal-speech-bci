//! Whole-trial FETTUCCINE. Input masking is applied on both sides of the
//! acausal filter. The padded temporal axis participates in every GroupNorm.
use crate::{
    attention::{revision_op, KvCache, Shape, Source},
    context::*,
    pack::{self, Files, SpeechPack},
    unet::{validity, Calibration, Unet},
    weights::Weights,
    whisper::{Model, Search, Whisper},
    *,
};
use std::time::Instant;
use FettuccinePreAdapterKind as AdapterKind;

struct Adapter {
    kind: AdapterKind,
    weight: Buffer,
    bias: Option<Buffer>,
    gain: Option<Buffer>,
}
impl Adapter {
    fn packed(w: &Weights, name: &str, kind: AdapterKind) -> Option<Self> {
        (kind != AdapterKind::None).then(|| Self {
            kind,
            weight: w[&format!("{name}.weight")].single().clone(),
            bias: w.optional(&format!("{name}.bias")),
            gain: w.optional(&format!("{name}.gain")),
        })
    }
    fn apply(
        &self,
        b: &mut Batch<'_>,
        input: &Buffer,
        order: &Buffer,
        n: u32,
        c: u32,
        valid: Option<&Buffer>,
    ) -> Result<Buffer> {
        let out = b.gpu().floats(u64::from(n) * u64::from(c))?;
        b.dispatch(
            k("fettuccine_unet", 0),
            bind![
                input,
                &self.weight,
                self.bias.as_ref(),
                &out,
                self.gain.as_ref(),
                order,
                valid
            ],
            &[
                c,
                u32::from(self.kind == AdapterKind::BlockDiagonal128),
                u32::from(self.gain.is_some()),
                u32::from(self.bias.is_some()),
                u32::from(valid.is_none()),
            ],
            [c, n, 1],
        )?;
        Ok(out)
    }
}

pub struct VulkanFettuccineBackend {
    ctx: VkContext,
    manifest: FettuccineManifest,
    days: Vec<f32>,
    whisper: Whisper,
    unet: Unet,
    pre: Option<Adapter>,
    latent: Option<Adapter>,
    order: Buffer,
    position: Buffer,
    entry: Buffer,
    hidden: Buffer,
    pool: Buffer,
    source: Source,
}
impl VulkanFettuccineBackend {
    pub fn open(source: &PackSource, config: &RuntimeConfig) -> Result<Self> {
        let files = Files(source);
        let mut ctx = VkContext::new(config, "fettuccine")?;
        let SpeechPack {
            manifest: m,
            arrays,
            days,
            tokenizer,
            weights,
        } = pack::fettuccine(&mut ctx, &files)?;
        let model = Model {
            d: m.d_model,
            heads: m.n_heads,
            enc: m.n_enc_layers,
            dec: m.n_dec_layers,
            ff: m.enc_ffn_dim.max(m.dec_ffn_dim),
            cache: m.max_target_positions,
            bits: 32,
            offline: true,
        };
        let unet = Unet::new(
            &mut ctx,
            &weights,
            m.widths.len(),
            true,
            false,
            m.group_norm_eps,
        )?;
        let pre = Adapter::packed(&weights, "pre_adapter", m.pre_adapter_kind);
        let latent = if m.has_latent_adapter {
            Adapter::packed(&weights, "latent_adapter", AdapterKind::Dense)
        } else {
            None
        };
        let whisper = Whisper::new(
            &mut ctx,
            weights,
            tokenizer,
            &arrays,
            model,
            config.steps_per_submission,
        )?;
        for op in 0..=5 {
            ctx.prewarm(k("fettuccine_unet", op))?;
        }
        for op in [3, revision_op(m.d_model / m.n_heads)] {
            ctx.prewarm(k("sirloin_revision", op))?;
        }
        ctx.save_cache();
        let gpu = &ctx.gpu;
        let n = m.capacity_bins;
        let kv = KvCache::new(
            gpu,
            Shape {
                d: m.d_model,
                heads: m.n_heads,
                layers: m.n_dec_layers,
                capacity: n,
                slots: 1,
                sink: 0,
                bits: 32,
            },
        )?;
        Ok(Self {
            order: gpu.upload(&m.channel_order)?,
            position: gpu.upload(&arrays["enc_embed_positions"].floats()?)?,
            pool: gpu.floats(n * m.in_channels)?,
            entry: gpu.floats(n * m.d_model)?,
            hidden: gpu.host(n * m.d_model)?,
            source: Source {
                kv,
                visible: 0,
                reserved: 0,
            },
            ctx,
            manifest: m,
            days,
            whisper,
            unet,
            pre,
            latent,
        })
    }
    fn encode(&mut self, spikes: &[f32], bins: u32, day: i32) -> Result<f64> {
        let m = &self.manifest;
        if day < -1 || bins > 65535 || m.adapter_day.is_some_and(|id| id != day) {
            return Err(invalid(
                "Invalid FETTUCCINE trial extent or recording day for this adapter",
            ));
        }
        let (c, n, d) = (m.in_channels, m.capacity_bins, m.d_model);
        let gpu = &self.ctx.gpu;
        let flags = gpu.upload(&validity(spikes, bins, c, false)?)?;
        let mut input = gpu.upload(spikes)?;
        let mut b = self.ctx.record()?;
        if let Some(pre) = &self.pre {
            input = pre.apply(&mut b, &input, &self.order, bins, c, Some(&flags))?;
        }
        if m.has_day_input {
            if let Some(day) = Calibration::day(b.gpu(), &m.day_affines, &self.days, day, true)? {
                let transform = Adapter {
                    weight: day.weight,
                    bias: Some(day.bias),
                    gain: None,
                    kind: AdapterKind::BlockDiagonal128,
                };
                input = transform.apply(&mut b, &input, &self.order, bins, c, Some(&flags))?;
            }
        }
        let smoothed = b.gpu().floats(bins * c)?;
        let w = self.whisper.weights();
        b.dispatch(
            k("fettuccine_unet", 1),
            bind![
                &input,
                w["smooth"].single(),
                None,
                &smoothed,
                None,
                None,
                &flags
            ],
            &[c, bins],
            [c.div_ceil(32), bins, 1],
        )?;
        b.dispatch(
            k("fettuccine_unet", 2),
            bind![&smoothed, None, None, &self.pool],
            &[c, bins, n],
            [c.div_ceil(32), n, 1],
        )?;
        let mut features = self.unet.run(&mut b, w, self.pool.clone(), n, c, None)?;
        if let Some(latent) = &self.latent {
            features = latent.apply(&mut b, &features, &self.order, n, d, None)?;
        }
        b.dispatch(
            k("sirloin_revision", 3),
            bind![&features, None, &self.position, &self.entry],
            &[n * d, 0, 0, n * d],
            elements(n * d),
        )?;
        self.whisper
            .encode(&mut b, &self.entry, &self.hidden, n, None)?;
        self.whisper
            .project_cross(&mut b, &self.source.kv, &self.hidden, n, 0, true)?;
        let elapsed = b.submit()?;
        self.source.visible = n;
        self.source.reserved = n;
        Ok(elapsed)
    }
}
impl FettuccineBackend for VulkanFettuccineBackend {
    fn capabilities(&self) -> BackendCapabilities {
        self.ctx.caps()
    }
    fn manifest(&self) -> &FettuccineManifest {
        &self.manifest
    }
    fn set_pre_adapter(
        &mut self,
        kind: AdapterKind,
        weights: &[f32],
        bias: &[f32],
        gain: &[f32],
    ) -> Result<()> {
        if kind == AdapterKind::None {
            return self.clear_pre_adapter();
        }
        let c = self.manifest.in_channels as usize;
        let width = if kind == AdapterKind::Dense { c } else { 128 };
        if weights.len() != c * width
            || (!bias.is_empty() && bias.len() != c)
            || (!gain.is_empty() && gain.len() != c)
            || weights
                .iter()
                .chain(bias)
                .chain(gain)
                .any(|v| !v.is_finite())
        {
            return Err(invalid("Invalid adapter geometry or nonfinite coefficient"));
        }
        // Install only when all three allocations succeeded.
        let gpu = &self.ctx.gpu;
        self.pre = Some(Adapter {
            kind,
            weight: gpu.upload(weights)?,
            bias: (!bias.is_empty()).then(|| gpu.upload(bias)).transpose()?,
            gain: (!gain.is_empty()).then(|| gpu.upload(gain)).transpose()?,
        });
        Ok(())
    }
    fn clear_pre_adapter(&mut self) -> Result<()> {
        self.pre = None;
        Ok(())
    }
    fn decode_trial(
        &mut self,
        spikes: &[f32],
        num_bins: u32,
        day_id: i32,
        max_new_tokens: u32,
        beam: u32,
    ) -> Result<DecodeOutput> {
        let start = Instant::now();
        let gpu = self.encode(spikes, num_bins, day_id)?;
        let encoded = start.elapsed().as_secs_f64() * 1000.;
        let budget = if max_new_tokens == 0 {
            96
        } else {
            max_new_tokens
        };
        let prompt = self.whisper.prefix().to_vec();
        let mut out = self.whisper.search(
            &mut self.ctx,
            &self.source,
            Search {
                prompt: &prompt,
                beam,
                budget,
                final_arrival: true,
                draft: &[],
                capture: None,
            },
        )?;
        out.encode_ms = encoded;
        out.gpu_ms += gpu;
        Ok(out)
    }
    fn probe_trial(
        &mut self,
        spikes: &[f32],
        num_bins: u32,
        day_id: i32,
        ids: &[i32],
    ) -> Result<ForcedLogitsResult> {
        self.encode(spikes, num_bins, day_id)?;
        let logits = self.whisper.forced(&mut self.ctx, &self.source, ids)?;
        let encoder_hidden = self.hidden.read(
            (self.manifest.capacity_bins * self.manifest.d_model) as usize,
            0,
        )?;
        Ok(ForcedLogitsResult {
            logits,
            encoder_hidden,
        })
    }
}
