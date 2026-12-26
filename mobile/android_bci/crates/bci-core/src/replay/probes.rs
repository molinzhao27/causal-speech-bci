#![forbid(unsafe_code)]
use super::{corpus::Trial, ReplayOptions};
use crate::json::field;
use crate::{require, EncoderChunkResult, ForcedLogitsResult, Result, StreamingSession};
use half::f16;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

pub(super) struct Writer<'a> {
    root: &'a Path,
    row: usize,
}

fn binary32(values: &[f32], mut emit: impl FnMut(&[u8]) -> Result<()>) -> Result<()> {
    let mut buffer = [0; 16 * 1024];
    for chunk in values.chunks(buffer.len() / 4) {
        for (output, &value) in buffer.chunks_mut(4).zip(chunk) {
            output.copy_from_slice(&value.to_le_bytes());
        }
        emit(&buffer[..chunk.len() * 4])?;
    }
    Ok(())
}

impl<'a> Writer<'a> {
    pub fn new(root: &'a Path, row: usize) -> Result<Self> {
        std::fs::create_dir_all(root)?;
        Ok(Self { root, row })
    }
    fn path(&self, key: &str) -> PathBuf {
        self.root.join(format!("trial_{}_{key}.bin", self.row))
    }
    fn write(&self, key: &str, values: &[f32]) -> Result<()> {
        let mut out = BufWriter::new(std::fs::File::create(self.path(key))?);
        binary32(values, |chunk| Ok(out.write_all(chunk)?))?;
        out.flush()?;
        Ok(())
    }
    pub fn forced(&self, result: &ForcedLogitsResult, pass2: bool) -> Result<()> {
        self.write(
            if pass2 { "pass2_logits" } else { "logits" },
            &result.logits,
        )?;
        self.write(
            if pass2 {
                "pass2_encoder_hidden"
            } else {
                "encoder_hidden"
            },
            &result.encoder_hidden,
        )
    }
}

#[derive(Default)]
pub(super) struct Trace {
    blank: Vec<f32>,
    nonblank: Vec<f32>,
    hidden: Vec<f32>,
    last_logits: Vec<f32>,
    winners: Vec<u8>,
    logit_digest: Vec<[u8; 32]>,
}
impl Trace {
    pub fn capture(
        &mut self,
        engine: &mut StreamingSession,
        was_closed: bool,
        chunk: &EncoderChunkResult,
        ids: &[i32],
        score: bool,
    ) -> Result<()> {
        let (winners, probe) = engine.probe_arrival(was_closed, ids, score)?;
        let n = chunk.ctc_blank_prob_fp16.len();
        let m = engine.manifest();
        require(
            n.checked_mul(m.d_model as usize) == Some(probe.encoder_hidden.len())
                && (!score
                    || ids.len().checked_mul(m.vocab_size as usize) == Some(probe.logits.len()))
                && winners.len() == n
                && winners.iter().all(|&v| v <= 1),
            "incomplete SIRLOIN probe",
        )?;
        require(
            probe.encoder_hidden.iter().all(|v| v.is_finite())
                && (!score || probe.logits.iter().all(|v| v.is_finite())),
            "nonfinite SIRLOIN probe",
        )?;
        self.blank.extend_from_slice(&chunk.ctc_blank_prob_fp16);
        self.nonblank
            .extend_from_slice(&chunk.ctc_nonblank_prob_fp32);
        self.winners.extend(winners);
        self.hidden.extend(probe.encoder_hidden);
        if score {
            self.last_logits = probe.logits;
            let mut hash = Sha256::new();
            binary32(&self.last_logits, |chunk| {
                hash.update(chunk);
                Ok(())
            })?;
            self.logit_digest.push(hash.finalize().into());
        }
        Ok(())
    }
    pub fn write(&self, writer: &Writer<'_>) -> Result<()> {
        writer.write("logits", &self.last_logits)?;
        writer.write("encoder_hidden", &self.hidden)?;
        writer.write("ctc_blank", &self.blank)?;
        writer.write("ctc_nonblank", &self.nonblank)?;
        std::fs::write(writer.path("ctc_blank_winner"), &self.winners)?;
        Ok(())
    }

    pub fn compare_future(
        &self,
        path: &Path,
        trial: &Trial<'_>,
        engine: &mut StreamingSession,
        raw: &[f32],
        options: &ReplayOptions,
        out: &mut Value,
    ) -> Result<()> {
        let c = engine.manifest().in_channels as usize;
        let d = engine.manifest().d_model as usize;
        let alternate = trial.recording(path, c, true)?;
        let cuts = field::<Vec<u32>>(trial.entry, "future_cuts")?;
        require(
            !cuts.is_empty() && !trial.ids.is_empty(),
            "future test needs cuts and forced decoder IDs",
        )?;
        let mut seen = HashSet::new();
        for cut in cuts {
            options.check_cancel()?;
            require(
                cut > 0 && cut < trial.bins && seen.insert(cut),
                "invalid or repeated future cut",
            )?;
            let cut = cut as usize;
            let start = cut * c;
            require(
                raw[start..]
                    .iter()
                    .zip(&alternate[start..])
                    .any(|(&a, &b)| f16::from_f32(a).to_bits() != f16::from_f32(b).to_bits()),
                "no change in the FP16 future suffix",
            )?;
            engine.reset_with_options(trial.day, false, false, true)?;
            let mut trace = Trace::default();
            // Only the quantum straddling a cut ever needs a mixed buffer.
            let mut mixed = Vec::new();
            let mut changed = false;
            for pos in (0..trial.bins as usize).step_by(16) {
                options.check_cancel()?;
                let end = (pos + 16).min(trial.bins as usize);
                let chunk = if end <= cut {
                    &raw[pos * c..end * c]
                } else if pos >= cut {
                    &alternate[pos * c..end * c]
                } else {
                    mixed.extend_from_slice(&raw[pos * c..start]);
                    mixed.extend_from_slice(&alternate[start..end * c]);
                    &mixed
                };
                let was_closed = engine.using_closed_backend();
                let result = engine.append(chunk, (end - pos) as u32, false)?;
                trace.capture(engine, was_closed, &result, &trial.ids, end <= cut)?;
                if end > cut && trace.hidden[cut * d..] != self.hidden[cut * d..end * d] {
                    changed = true;
                    break;
                }
            }
            let max_delta = |a: &[f32], b: &[f32], n: usize| -> Result<f32> {
                require(a.len() >= n && b.len() >= n, "incomplete future probe")?;
                let mut delta = 0f32;
                for (&l, &r) in a[..n].iter().zip(b) {
                    let diff = (l - r).abs();
                    require(diff.is_finite(), "nonfinite future perturbation")?;
                    delta = delta.max(diff);
                }
                Ok(delta)
            };
            let delta = max_delta(&self.hidden, &trace.hidden, cut * d)?
                .max(max_delta(&self.blank, &trace.blank, cut)?)
                .max(max_delta(&self.nonblank, &trace.nonblank, cut)?);
            require(
                delta == 0. && self.winners[..cut] == trace.winners[..cut],
                "future changed a prior encoder or CTC output (max_future_delta > 0)",
            )?;
            require(
                trace.logit_digest == self.logit_digest[..cut / 16],
                "future changed a prior decoder logit",
            )?;
            require(changed, "future perturbation had no effect on the encoder")?;
        }
        out["max_future_delta"] = json!(0.);
        out["future_boundaries"] = json!(seen.len());
        Ok(())
    }
}
