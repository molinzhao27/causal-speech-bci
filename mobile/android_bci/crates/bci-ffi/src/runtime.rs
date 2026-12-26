//! Both ABIs share serialized sessions. Cancellation is independent of the
//! decoder mutex, including during paced waits.
#![forbid(unsafe_code)]

use crate::streaming;
use bci_core::*;
use serde_json::{json, Value};
use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex, MutexGuard,
};

pub(crate) fn invalid(message: &str) -> BciError {
    BciError::InvalidArgument(message.into())
}

pub(crate) fn backend(value: u32) -> Result<BackendKind> {
    match value {
        0 => Ok(BackendKind::Cpu),
        1 => Ok(BackendKind::Vulkan),
        _ => Err(invalid("Unknown backend")),
    }
}

pub(crate) fn policy(value: u32) -> Result<DecodePolicy> {
    match value {
        0 => Ok(DecodePolicy::Unconstrained),
        1 => Ok(DecodePolicy::La3),
        2 => Ok(DecodePolicy::ConfLa3),
        _ => Err(invalid("Invalid Studio options")),
    }
}

fn encode(value: &impl serde::Serialize) -> Result<CString> {
    let bytes = serde_json::to_vec(value).map_err(|e| BciError::Backend(e.to_string()))?;
    CString::new(bytes).map_err(|_| BciError::Backend("NUL in JSON output".into()))
}

fn report(c: &BackendCapabilities) -> Value {
    json!({
        "device_name": c.device_name,
        "subgroup_size": c.subgroup_size,
        "min_storage_offset_alignment": c.min_storage_offset_alignment,
        "max_storage_buffer_range": c.max_storage_buffer_range,
        "has_fp16": c.has_fp16,
        "has_storage16": c.has_storage16,
        "has_rounding_rte": c.has_rounding_rte,
        "has_int8": c.has_int8,
        "has_coopmat": c.has_coopmat,
        "has_neon": c.has_neon,
        "has_i8mm": c.has_i8mm,
        "has_sme2": c.has_sme2,
    })
}

pub(crate) fn capabilities() -> Result<CString> {
    let mut cpu = report(&bci_cpu::probe_cpu_capabilities());
    #[cfg(target_arch = "aarch64")]
    let dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
    #[cfg(not(target_arch = "aarch64"))]
    let dotprod = false;
    cpu["has_dotprod"] = dotprod.into();
    let mut output = json!({"cpu": cpu, "vulkan": false, "vulkan_available": false});
    match bci_vulkan::probe_vulkan_capabilities() {
        Ok(gpu) if gpu.kind == Some(BackendKind::Vulkan) && !gpu.device_name.is_empty() => {
            output["vulkan"] = report(&gpu);
            output["vulkan_available"] = true.into();
        }
        Err(e) => output["vulkan_error"] = e.to_string().into(),
        Ok(_) => {}
    }
    encode(&output)
}

struct Rescore {
    scorer: TurnRescorer,
    model: Box<dyn Qwen35Backend>,
}

impl Rescore {
    fn context(&mut self) -> bci_core::studio_controller::RescoreContext<'_> {
        (&self.scorer, self.model.as_mut())
    }
}

/// Private Android options envelope. Decode all fields before mutating the
/// Studio handle. The LM format always follows the loaded model.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct QwenOptions {
    turn: TurnRescoreExtras,
    preserve_digits: bool,
    incremental: bool,
    live: bool,
    lambda: f64,
    hysteresis_delta: f64,
    word_boundary_only: bool,
    margin_threshold: f64,
    delay_terminal_collection: bool,
    escalation_beam: u32,
    escalation_margin: f64,
}

impl QwenOptions {
    fn parse(text: &str) -> Result<Self> {
        if text.len() > 2 * 1024 * 1024 {
            return Err(invalid("Studio Qwen options exceed 2 MiB"));
        }
        let options: Self =
            serde_json::from_str(text).map_err(|_| invalid("Invalid Studio Qwen options"))?;
        TurnRescorer::validate_extras(&options.turn)?;
        // Inactive sliders are still part of the atomic update. Validate
        // their values now, before a subsequent live toggle can use them.
        LiveIncrementalRescorer::validate_config(&options.live_config(Qwen35Format::SpokenPrompt))?;
        Ok(options)
    }

    fn live_config(&self, format: Qwen35Format) -> LiveRescoreConfig {
        LiveRescoreConfig {
            format,
            lambda: self.lambda,
            hysteresis_delta: self.hysteresis_delta,
            include_suffix: false,
            word_boundary_only: self.word_boundary_only,
            margin_threshold: self.margin_threshold,
            delay_terminal_collection: self.delay_terminal_collection,
            escalation_beam: self.escalation_beam,
            escalation_margin: self.escalation_margin,
            truecase_and_question: self.turn.truecase_and_question,
            cross_turn_context_turns: self.turn.cross_turn_context_turns,
        }
    }
}

struct Studio {
    controller: StudioController,
    policy: DecodePolicy,
    qwen_cache: Option<PathBuf>,
    rescore: Option<Rescore>,
}

/// Opaque to C. Check the immutable width before creating a native slice.
pub struct StudioHandle {
    pub(crate) channels: u32,
    state: Mutex<Studio>,
    cancel: Arc<AtomicBool>,
}

// Loading the RHS of an ordinary replacement assignment first would keep
// both multi-GB models resident and retain the stale model on failure.
fn replace<T>(slot: &mut Option<T>, load: impl FnOnce() -> Result<T>) -> Result<()> {
    *slot = None;
    *slot = Some(load()?);
    Ok(())
}

impl StudioHandle {
    pub(crate) fn open(
        source: &PackSource,
        config: RuntimeConfig,
        options: StudioOptions,
    ) -> Result<Self> {
        let engine = streaming::open(source, config)?;
        let channels = engine.manifest().in_channels;
        Ok(Self {
            channels,
            state: Mutex::new(Studio {
                policy: options.policy,
                controller: StudioController::new(engine, options)?,
                qwen_cache: None,
                rescore: None,
            }),
            cancel: Arc::new(AtomicBool::new(false)),
        })
    }

    fn lock(&self) -> MutexGuard<'_, Studio> {
        self.state.lock().unwrap_or_else(|poison| {
            // A caught panic may have advanced a backend. Require a
            // successful explicit reset before resuming the stream.
            let mut state = poison.into_inner();
            state.controller.poison();
            self.state.clear_poison();
            state
        })
    }

    pub(crate) fn set_qwen_cache(&self, path: Option<PathBuf>) {
        self.lock().qwen_cache = path;
    }

    pub(crate) fn set_fast_int8(&self, enabled: bool) -> Result<()> {
        self.lock().controller.engine_mut().set_fast_int8(enabled)
    }

    pub(crate) fn set_rescore(&self, source: Option<&PackSource>) -> Result<()> {
        let mut state = self.lock();
        let Studio {
            controller,
            qwen_cache,
            rescore,
            ..
        } = &mut *state;
        // Detach capture and the shared prefix state before replacing a
        // potentially multi-GB pack. A failed load leaves both modes off.
        controller.set_rescorer(None);
        let Some(source) = source else {
            *rescore = None;
            return Ok(());
        };
        replace(rescore, || {
            let mut config = controller.engine().config().clone();
            config.pipeline_cache_path.clone_from(qwen_cache);
            let model = match config.backend {
                BackendKind::Cpu => bci_cpu::open_qwen35(source, &config)?,
                BackendKind::Vulkan => bci_vulkan::open_qwen35(source, &config)?,
            };
            let scorer = TurnRescorer::new(
                controller.engine_mut().backend(),
                model.as_ref(),
                replay::default_turn_config(model.as_ref()),
            )?;
            Ok(Rescore { scorer, model })
        })?;
        controller.set_rescorer(rescore.as_ref().map(|r| &r.scorer));
        Ok(())
    }

    pub(crate) fn set_qwen_options(&self, text: &str) -> Result<()> {
        let options = QwenOptions::parse(text)?;
        let mut state = self.lock();
        let Studio {
            controller,
            rescore,
            ..
        } = &mut *state;
        let current = rescore
            .as_mut()
            .ok_or_else(|| invalid("Enable a Qwen model first"))?;
        let config = current.scorer.config().clone();
        let live = options.live.then(|| options.live_config(config.format));
        let next = TurnRescorer::new_with_extras(
            controller.engine_mut().backend(),
            current.model.as_ref(),
            config,
            options.turn,
        )?
        .with_preserve_digits(options.preserve_digits);
        controller.install_rescorer(&next, current.model.as_mut(), options.incremental, live)?;
        current.scorer = next;
        Ok(())
    }

    // JNI supplies an unsigned byte and C supplies an int. Check the raw
    // flags before converting them, including when disabling live scoring.
    pub(crate) fn set_incremental_qwen(&self, enabled: i32) -> Result<()> {
        if !matches!(enabled, 0 | 1) {
            return Err(invalid("Invalid Studio incremental Qwen setting"));
        }
        let mut state = self.lock();
        let Studio {
            controller,
            rescore,
            ..
        } = &mut *state;
        let model = rescore
            .as_mut()
            .map(|r| r.model.as_mut() as &mut dyn Qwen35Backend);
        controller.set_incremental_qwen(enabled != 0, model)
    }

    pub(crate) fn set_live_qwen_rescore(
        &self,
        enabled: i32,
        lambda: f64,
        hysteresis_delta: f64,
        word_boundary_only: i32,
    ) -> Result<()> {
        self.set_live_qwen_with_margin(enabled, lambda, hysteresis_delta, word_boundary_only, 0.)
    }

    pub(crate) fn set_live_qwen_with_margin(
        &self,
        enabled: i32,
        lambda: f64,
        hysteresis_delta: f64,
        word_boundary_only: i32,
        margin_threshold: f64,
    ) -> Result<()> {
        if !matches!(enabled, 0 | 1)
            || !matches!(word_boundary_only, 0 | 1)
            || !margin_threshold.is_finite()
            || margin_threshold < 0.
        {
            return Err(invalid("Invalid Studio live Qwen setting"));
        }
        let mut state = self.lock();
        let Studio {
            controller,
            rescore,
            ..
        } = &mut *state;
        if enabled == 0 {
            return controller.set_live_qwen_rescore(None, None);
        }
        let rescore = rescore
            .as_mut()
            .ok_or_else(|| invalid("Live Qwen requires an active Qwen model"))?;
        let config = LiveRescoreConfig {
            format: rescore.scorer.config().format,
            lambda,
            hysteresis_delta,
            include_suffix: false,
            word_boundary_only: word_boundary_only != 0,
            margin_threshold,
            ..LiveRescoreConfig::default()
        };
        controller.set_live_qwen_rescore(Some(config), Some(rescore.model.as_mut()))
    }

    pub(crate) fn reset(&self, day: i32) -> Result<()> {
        if day < -1 {
            return Err(invalid("Invalid Studio reset"));
        }
        self.lock().controller.reset(day)
    }

    pub(crate) fn step(
        &self,
        samples: &[f32],
        day: i32,
        day_start: Option<u32>,
        eof: bool,
        max_output_bytes: usize,
    ) -> Result<CString> {
        let mut state = self.lock();
        let Studio {
            controller,
            rescore,
            ..
        } = &mut *state;
        let context = rescore.as_mut().map(Rescore::context);
        // The controller checks fp16 bounds before mutating history.
        // Only legacy C clients pass None. Explicit zero is meaningful.
        let prediction = controller.consume_with_rescorer(samples, day, day_start, context)?;
        if !prediction.rescore_error.is_empty() {
            *rescore = None;
        }
        let mut out = replay::prediction_json(&prediction);
        out["is_eof"] = eof.into();
        // Check the JNI destination while still holding the session lock.
        // Losing an already-consumed packet requires an explicit reset.
        let result = encode(&out).and_then(|json| {
            if json.as_bytes().len() > max_output_bytes {
                Err(invalid("Prediction exceeds session buffer"))
            } else {
                Ok(json)
            }
        });
        if result.is_err() {
            controller.poison();
        }
        result
    }

    pub(crate) fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub(crate) fn benchmark(&self, path: &Path, paced: bool, modes: &str) -> Result<CString> {
        let mut state = self.lock();
        self.cancel.store(false, Ordering::Relaxed);
        let mut options = ReplayOptions {
            cancel: Some(Arc::clone(&self.cancel)),
            paced,
            policy: state.policy,
            ..ReplayOptions::validation()
        };
        if !modes.is_empty() {
            modes.clone_into(&mut options.modes);
        }
        let Studio {
            controller,
            rescore,
            ..
        } = &mut *state;
        controller.rewind(false);
        let (model, existing) = match rescore.as_mut().map(Rescore::context) {
            Some((scorer, model)) => {
                let turn = options.modes.split(',').any(|m| m.trim() == "turn_rescore");
                if turn {
                    options.incremental_qwen = scorer.incremental_enabled();
                    options.turn_extras = scorer.extras().clone();
                    options.preserve_digits = scorer.preserve_digits();
                }
                (Some(model), turn.then_some(scorer))
            }
            None => (None, None),
        };
        let report =
            replay::speech_with_rescorer(path, &options, controller.engine_mut(), model, existing)?;
        options.check_cancel()?;
        encode(&report)
    }
}

/// Opaque whole-trial decoder. The session owns all adapter tensors.
pub struct FettuccineHandle {
    pub(crate) channels: u32,
    session: Mutex<FettuccineSession>,
}

impl FettuccineHandle {
    pub(crate) fn open(source: &PackSource, kind: u32, cache: Option<PathBuf>) -> Result<Self> {
        let backend = backend(kind)?;
        let config = RuntimeConfig {
            backend,
            closed_gate_backend: backend,
            pipeline_cache_path: cache,
            ..RuntimeConfig::default()
        };
        let model = match backend {
            BackendKind::Cpu => bci_cpu::open_fettuccine(source, &config)?,
            BackendKind::Vulkan => bci_vulkan::open_fettuccine(source, &config)?,
        };
        Ok(Self {
            channels: model.manifest().in_channels,
            session: Mutex::new(FettuccineSession::new(model)),
        })
    }

    fn lock(&self) -> Result<MutexGuard<'_, FettuccineSession>> {
        self.session
            .lock()
            .map_err(|_| BciError::Backend("Reopen FETTUCCINE session after panic".into()))
    }

    pub(crate) fn set_adapter(
        &self,
        kind: u32,
        weights: &[f32],
        bias: &[f32],
        gain: &[f32],
    ) -> Result<()> {
        let kind = match kind {
            0 => FettuccinePreAdapterKind::None,
            1 => FettuccinePreAdapterKind::BlockDiagonal128,
            2 => FettuccinePreAdapterKind::Dense,
            _ => return Err(invalid("Invalid FETTUCCINE pre-adapter kind")),
        };
        for values in [weights, bias, gain] {
            validate_spikes(values)?;
        }
        self.lock()?.set_pre_adapter(kind, weights, bias, gain)
    }

    pub(crate) fn decode(
        &self,
        samples: &[f32],
        bins: u32,
        day: i32,
        tokens: u32,
        beam: u32,
    ) -> Result<CString> {
        let output = self
            .lock()?
            .decode(samples, bins, day, tokens, beam.max(1))?;
        encode(&replay::decode_json(&output))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn android_options_validate_live_and_turn_values_before_any_model_change() {
        let options = json!({
            "turn": TurnRescoreExtras::default(), "preserve_digits": false,
            "incremental": false, "live": false, "lambda": 0.3, "hysteresis_delta": 2.,
            "word_boundary_only": false, "margin_threshold": 1.5, "delay_terminal_collection": true,
            "escalation_beam": 8, "escalation_margin": 0.5,
        });
        assert!(QwenOptions::parse(&options.to_string()).is_ok());
        for (key, bad) in [
            ("lambda", -1.),
            ("hysteresis_delta", -0.1),
            ("margin_threshold", -1.),
            ("escalation_margin", -1.),
            ("unknown", 1.),
        ] {
            let mut invalid = options.clone();
            invalid[key] = json!(bad);
            assert!(QwenOptions::parse(&invalid.to_string()).is_err());
        }
        let mut invalid = options.clone();
        invalid["escalation_beam"] = json!(6);
        assert!(QwenOptions::parse(&invalid.to_string()).is_err());
        let mut invalid = options;
        invalid["turn"]["user_lexicon"] = json!(["A\nB"]);
        assert!(QwenOptions::parse(&invalid.to_string()).is_err());
        assert!(QwenOptions::parse(&" ".repeat(2 * 1024 * 1024 + 1)).is_err());
    }

    #[test]
    fn drop_old_lm_before_loading_and_keep_disabled_on_error() {
        struct Model<'a>(&'a Cell<usize>);
        impl Drop for Model<'_> {
            fn drop(&mut self) {
                self.0.set(self.0.get() - 1);
            }
        }
        let live = Cell::new(1);
        let mut slot = Some(Model(&live));
        replace(&mut slot, || {
            assert_eq!(live.get(), 0);
            live.set(1);
            Ok(Model(&live))
        })
        .unwrap();
        assert_eq!(live.get(), 1);
        assert!(replace(&mut slot, || {
            assert_eq!(live.get(), 0);
            Err(invalid("failed replacement"))
        })
        .is_err());
        assert!(slot.is_none());
    }
}
