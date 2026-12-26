//! Validation-only native replay for desktop and Android.
#![forbid(unsafe_code)]

mod args;
mod checks;

use args::{Command, Job};
use bci_core::{replay, FettuccineSession, ReportWriter};
use bci_types::{BackendKind, BciError, PackSource, Qwen35Backend, Result, WakeMode};
use serde_json::{json, Value};
use std::{env, io::Read, process::ExitCode};

fn read_lexicon(input: impl Read) -> Result<Vec<String>> {
    const MAX: u64 = 2 * 1024 * 1024;
    let mut text = String::new();
    input.take(MAX + 1).read_to_string(&mut text)?;
    if text.len() as u64 > MAX {
        return Err(BciError::InvalidArgument(
            "User lexicon exceeds 2 MiB".into(),
        ));
    }
    Ok(text
        .trim_start_matches('\u{feff}')
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect())
}

#[test]
fn user_lexicon_accepts_utf8_and_crlf_and_rejects_invalid_input() {
    assert_eq!(
        read_lexicon("\u{feff}Dr. Patel\r\n \n San José \n".as_bytes()).unwrap(),
        ["Dr. Patel", "San José"]
    );
    assert!(read_lexicon(&[255u8][..]).is_err());
    assert!(read_lexicon(std::io::repeat(b'x')).is_err());
}

fn replay_command(command: &Command) -> Result<Value> {
    let cfg = &command.runtime;
    let opts = &command.options;
    match &command.job {
        Job::SelfTest => checks::run(cfg),
        Job::ThermalSample => Ok(json!({
            "split":"val", "thermal_headroom": bci_core::telemetry::thermal_headroom(),
        })),
        Job::Offline { pack, corpus } => {
            let source = PackSource::from_dir(pack);
            let model = match cfg.backend {
                BackendKind::Cpu => bci_cpu::open_fettuccine(&source, cfg)?,
                BackendKind::Vulkan => bci_vulkan::open_fettuccine(&source, cfg)?,
            };
            let mut report = replay::offline(corpus, opts, &mut FettuccineSession::new(model))?;
            // Whole-trial inference has no wake gate. The C++ report uses
            // "open" for that case, whereas Vulkan's raw DecodeOutput leaves
            // this streaming-only field at its Rust default (false).
            if let Some(trials) = report["trials"].as_array_mut() {
                for trial in trials {
                    for mode in opts.modes.split(',') {
                        trial[mode]["gate_open"] = Value::Bool(true);
                    }
                }
            }
            Ok(report)
        }
        Job::Qwen { pack, corpus } => {
            // Capture native edge scores before the next batch replaces them.
            let source = PackSource::from_dir(pack);
            match cfg.backend {
                BackendKind::Cpu => {
                    let mut lm = bci_cpu::CpuQwen35Backend::new(&source, cfg)?;
                    replay::qwen_with_token_scores(
                        corpus,
                        opts,
                        &mut lm,
                        bci_cpu::CpuQwen35Backend::token_scores,
                    )
                }
                BackendKind::Vulkan => {
                    let mut lm = bci_vulkan::VulkanQwen35Backend::open(&source, cfg)?;
                    replay::qwen_with_token_scores(
                        corpus,
                        opts,
                        &mut lm,
                        bci_vulkan::VulkanQwen35Backend::token_scores,
                    )
                }
            }
        }
        Job::Live {
            pack,
            corpus,
            studio,
            separate_arrivals,
            soak_seconds,
            qwen,
            user_lexicon,
            turn_beam,
            mbr_temperature,
        } => {
            let mut options = opts.clone();
            if let Some(path) = user_lexicon {
                options.turn_extras.user_lexicon = read_lexicon(std::fs::File::open(path)?)?;
                options.validate()?;
            }
            let mut lm = None;
            if let Some(path) = qwen {
                let source = PackSource::from_dir(path);
                let model = match cfg.backend {
                    BackendKind::Cpu => bci_cpu::open_qwen35(&source, cfg)?,
                    BackendKind::Vulkan => bci_vulkan::open_qwen35(&source, cfg)?,
                };
                let mut turn = replay::default_turn_config(model.as_ref());
                turn.mbr_temperature = *mbr_temperature;
                if let Some(beam) = turn_beam {
                    turn.beam = *beam;
                }
                if let Some(live) = &mut options.live_qwen {
                    live.format = turn.format;
                }
                options.turn_config = Some(turn);
                lm = Some(model);
            }
            // Share the safe Android adapter so gated preroll, wake-up and
            // live day calibration have exactly one implementation.
            let mut live = cfg.clone();
            if !studio && cfg.wake_mode != WakeMode::Gated {
                // Always-on and shadow replays never run a closed encoder.
                // Avoid requiring a second device just to report its setting.
                live.closed_gate_backend = cfg.backend;
            }
            let mut engine = bci_ffi::open_streaming_session(&PackSource::from_dir(pack), live)?;
            let model = lm.as_mut().map(|v| &mut **v as &mut dyn Qwen35Backend);
            if *studio {
                let path = if corpus.is_dir() {
                    corpus.join("conversation_pack.json")
                } else {
                    corpus.clone()
                };
                engine.set_live_chaining(!separate_arrivals);
                let mut report = if let Some(seconds) = soak_seconds {
                    replay::studio_soak(&path, &options, &mut engine, *seconds)
                } else {
                    replay::studio(&path, &options, &mut engine, model)
                }?;
                report["separate_arrivals"] = json!(separate_arrivals);
                report["chained_arrivals"] = json!(engine.chained_arrivals());
                Ok(report)
            } else {
                let mut report = replay::speech(corpus, &options, &mut engine, model)?;
                report["closed_gate_backend"] =
                    json!(replay::backend_name(cfg.closed_gate_backend));
                Ok(report)
            }
        }
    }
}

fn run() -> Result<()> {
    let args: Vec<_> = env::args_os()
        .skip(1)
        .map(|v| {
            v.into_string()
                .map_err(|_| BciError::InvalidArgument("expected UTF-8 arguments".into()))
        })
        .collect::<Result<_>>()?;
    if args == ["--help"] {
        print!("{}", args::USAGE);
        return Ok(());
    }
    let command = Command::parse(&args)?;
    // Hold the open file through validation and inference. ReportWriter only
    // truncates the previous report after a successful run.
    let writer = ReportWriter::open(&command.out).map_err(|e| {
        BciError::InvalidArgument(format!("cannot open --out {} ({e})", command.out.display()))
    })?;
    bci_cpu::configure_threads(command.threads as usize)?;
    let mut report = replay_command(&command)?;
    report["beam_draft"] = json!(command.runtime.beam_draft);
    report["fp16_activations"] = json!(command.runtime.enable_fp16_activations);
    report["enable_coopmat"] = json!(command.runtime.enable_coopmat);
    // Count validation diagnostics after all engines and queues are dropped.
    let (errors, warnings) = bci_vulkan::validation_counts();
    if errors != 0 {
        return Err(BciError::Backend(format!(
            "Vulkan validation reported {errors} errors"
        )));
    }
    if args::enabled("BCI_VULKAN_VALIDATION")
        && (command.runtime.backend == BackendKind::Vulkan || warnings > 0)
    {
        report["vulkan_validation_errors"] = json!(errors);
        report["vulkan_validation_warnings"] = json!(warnings);
    }
    if command.runtime.force_split_lane {
        report["force_split_lane"] = json!(true);
    }
    writer.write_with_runtime(report, &command.runtime, command.threads)
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("bci_replay_rs: {e}\nRun bci_replay_rs --help for usage.");
            ExitCode::FAILURE
        }
    }
}
