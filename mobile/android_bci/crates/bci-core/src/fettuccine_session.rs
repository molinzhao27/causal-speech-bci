//! Whole-recording inference with a pack-bound calibration day.
#![forbid(unsafe_code)]
use crate::{
    invalid, validate_spikes, BackendCapabilities, DecodeOutput, FettuccineBackend,
    FettuccineManifest, FettuccinePreAdapterKind as Kind, ForcedLogitsResult, Result,
};

pub fn require_adapter_day(manifest: &FettuccineManifest, day: i32) -> Result<()> {
    if let Some(adapter) = manifest.adapter_day {
        if adapter != day {
            return Err(invalid(format!(
                "FETTUCCINE trial day {day} does not match adapter_day {adapter}"
            )));
        }
    }
    Ok(())
}

pub struct FettuccineSession {
    backend: Box<dyn FettuccineBackend>,
}

impl FettuccineSession {
    pub fn new(backend: Box<dyn FettuccineBackend>) -> Self {
        Self { backend }
    }
    pub fn manifest(&self) -> &FettuccineManifest {
        self.backend.manifest()
    }
    pub fn capabilities(&self) -> BackendCapabilities {
        self.backend.capabilities()
    }

    pub fn set_pre_adapter(
        &mut self,
        kind: Kind,
        weights: &[f32],
        bias: &[f32],
        gain: &[f32],
    ) -> Result<()> {
        if kind == Kind::None {
            if !weights.is_empty() || !bias.is_empty() || !gain.is_empty() {
                return Err(invalid("unexpected identity adapter data"));
            }
            return self.clear_pre_adapter();
        }
        let c = self.manifest().in_channels as usize;
        let cols = if kind == Kind::Dense { c } else { 128 };
        if c.checked_mul(cols) != Some(weights.len())
            || (!bias.is_empty() && bias.len() != c)
            || (!gain.is_empty() && gain.len() != c)
            || weights
                .iter()
                .chain(bias)
                .chain(gain)
                .any(|v| !v.is_finite())
        {
            return Err(invalid("pre-adapter does not match the recording shape"));
        }
        self.backend.set_pre_adapter(kind, weights, bias, gain)
    }
    pub fn clear_pre_adapter(&mut self) -> Result<()> {
        self.backend.clear_pre_adapter()
    }

    fn check_trial(&self, spikes: &[f32], bins: u32, day: i32) -> Result<()> {
        require_adapter_day(self.manifest(), day)?;
        if day < -1
            || bins == 0
            || (bins as usize).checked_mul(self.manifest().in_channels as usize)
                != Some(spikes.len())
        {
            return Err(invalid("invalid whole-sentence input"));
        }
        validate_spikes(spikes)
    }
    pub fn decode(
        &mut self,
        spikes: &[f32],
        bins: u32,
        day: i32,
        max_tokens: u32,
        beam: u32,
    ) -> Result<DecodeOutput> {
        self.check_trial(spikes, bins, day)?;
        if !(1..=16).contains(&beam) {
            return Err(invalid("invalid whole-sentence beam"));
        }
        self.backend.decode_trial(
            spikes,
            bins,
            day,
            if max_tokens == 0 { 96 } else { max_tokens },
            beam,
        )
    }
    pub fn probe(
        &mut self,
        spikes: &[f32],
        bins: u32,
        day: i32,
        prompt: &[i32],
    ) -> Result<ForcedLogitsResult> {
        self.check_trial(spikes, bins, day)?;
        self.backend.probe_trial(spikes, bins, day, prompt)
    }
}
