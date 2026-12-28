//! The CLI is validation-only. Finish argument checks before opening any files.
use bci_core::ReplayOptions;
use bci_types::{
    BackendKind, BciError, DecodePolicy, KvCacheMode, LiveRescoreConfig, Result, RuntimeConfig,
    WakeMode,
};
use std::{collections::HashSet, env, path::PathBuf};

pub const USAGE: &str = "\
Usage
  bci_replay_rs --val-only --sirloin PACK --corpus JSON [--qwen35 PACK] [options]
  bci_replay_rs --val-only --sirloin PACK --studio-pack JSON [--paired-arrivals] [--qwen35 PACK]
  bci_replay_rs --val-only --fettuccine PACK --corpus JSON [options]
  bci_replay_rs --val-only --qwen35 PACK --corpus JSON [options]
  bci_replay_rs --val-only --olmo2 PACK --corpus JSON [--incremental-olmo2] [options]
  bci_replay_rs --val-only --self-test [--backend cpu|vulkan] [--out FILE]
  bci_replay_rs --val-only --thermal-sample [--out FILE]

Options
  --backend cpu|vulkan       --closed-gate-backend cpu|vulkan
  --modes greedy,beam3,beam5,beam8,beam16,pass2,turn_rescore  or  --beam 1|3|5|8|16
  --kv-cache fp16|q8_0|q8_decoder|q8_source|q8_cross|q8_cross_blocks|q11_0
  --policy unconstrained|la3|confla3  --max-tokens N  --wake always|gated|shadow
  --ctc-threshold P  --short-hold  --paced  --allow-unseen-days
  --soak-seconds N          One continuous paced greedy Studio take (1..3600)
  --separate-arrivals       Studio parity control with separate encode and decode
  --revision-reuse (alias --reuse-frontend)  --revision-draft
  --mbr  --mbr-temperature T  --turn-beam 8|16
  --incremental-qwen        Cache Qwen prefixes or verify standalone Qwen parity
  --incremental-olmo2       Same checks for OLMo-2. Use --live-olmo2 for Studio.
  --pass2-union-beam 0|8|16  Blend causal and revision searches (default off)
  --pass2-weight FLOAT       Revision weight in [0,1] (default 0.5)
  --truecase                 Restore names for Qwen and score both . and ?
  --user-lexicon PATH        One proper name per UTF-8 line (implies --truecase)
  --preserve-digits          Keep digits in display and LM text only
  --cross-turn-context 0|1|2 Prior finalized hypotheses (cued replay resets on day change)
  --live-qwen               Joint Studio scoring with Qwen (Beam-3 by default)
  --live-qwen-lambda FLOAT  --live-qwen-hysteresis FLOAT  --live-qwen-word-boundary
  --live-qwen-margin FLOAT  Skip clear acoustic decisions (0 disables, default)
  --delay-terminal-collection    Begin collecting on the first nonempty acoustic winner
  --live-escalation-beam 0|3|5|8  Start with greedy, widen uncertain arrivals only
  --live-escalation-margin FLOAT  Escalate above this token surprisal (default 1.5)
  --beam-draft (default) | --no-beam-draft  --fp16-activations
  --threads 1..4  --fast-int8  --steps-per-submission N (0 uses 4, capped at 4)
  --coopmat (alias --enable-coopmat) | --no-coopmat  --pipeline-cache PATH
  --force-virtual-subgroup16 (alias --force-virtual-subgroup-16)  --force-split-lane
  --probes|--no-probes  --probe-out DIR  --out REPORT.json (defaults to stdout)
  --paced skips future and ILME probes unless --probes or --probe-out is supplied.
  BIT-test is locked.
";

#[derive(Debug)]
pub enum Job {
    SelfTest,
    ThermalSample,
    Offline {
        pack: PathBuf,
        corpus: PathBuf,
    },
    Qwen {
        pack: PathBuf,
        corpus: PathBuf,
    },
    Live {
        pack: PathBuf,
        corpus: PathBuf,
        studio: bool,
        separate_arrivals: bool,
        soak_seconds: Option<u32>,
        qwen: Option<PathBuf>,
        user_lexicon: Option<PathBuf>,
        turn_beam: Option<u32>,
        mbr_temperature: Option<f64>,
    },
}

#[derive(Debug)]
pub struct Command {
    pub job: Job,
    pub runtime: RuntimeConfig,
    pub options: ReplayOptions,
    pub out: PathBuf,
    pub threads: u32,
}

fn invalid(msg: impl Into<String>) -> BciError {
    BciError::InvalidArgument(msg.into())
}

fn backend(s: &str) -> Result<BackendKind> {
    match s {
        "cpu" => Ok(BackendKind::Cpu),
        "vulkan" => Ok(BackendKind::Vulkan),
        _ => Err(invalid("expected backend cpu|vulkan")),
    }
}

fn number(s: &str) -> Result<u32> {
    s.parse()
        .ok()
        .filter(|_| !s.starts_with('+'))
        .ok_or_else(|| invalid("expected an unsigned integer"))
}

fn decimal(s: &str) -> Result<f64> {
    s.parse::<f64>()
        .ok()
        .filter(|n| n.is_finite())
        .ok_or_else(|| invalid("expected a finite decimal number"))
}

pub fn enabled(name: &str) -> bool {
    env::var_os(name).is_some_and(|v| v == "1")
}

impl Command {
    pub fn parse(args: &[String]) -> Result<Self> {
        let mut runtime = RuntimeConfig {
            backend: BackendKind::Cpu,
            force_virtual_subgroup16: enabled("BCI_VULKAN_FORCE_VIRTUAL_SUBGROUP_16"),
            force_split_lane: enabled("BCI_VULKAN_FORCE_SPLIT_LANE"),
            ..Default::default()
        };
        let mut options = ReplayOptions::default();
        let mut live = LiveRescoreConfig::default();
        let (mut sirloin, mut fettuccine, mut qwen) = (None, None, None);
        let (mut corpus, mut studio) = (None, None);
        let mut out = PathBuf::from("-");
        let mut threads = 4;
        let mut turn_beam = None;
        let mut user_lexicon = None;
        let mut soak_seconds = None;
        let mut mbr_temperature = None;
        let mut flags = HashSet::new();
        let mut require_olmo = false;
        let mut args = args.iter().map(String::as_str);
        while let Some(arg) = args.next() {
            require_olmo |= matches!(arg, "--olmo2" | "--incremental-olmo2" | "--live-olmo2");
            let key = match arg {
                "--olmo2" => "--qwen35",
                "--incremental-olmo2" => "--incremental-qwen",
                "--live-olmo2" => "--live-qwen",
                "--reuse-frontend" => "--revision-reuse",
                "--enable-coopmat" => "--coopmat",
                "--force-virtual-subgroup-16" => "--force-virtual-subgroup16",
                _ => arg,
            };
            if !flags.insert(key) {
                return Err(invalid(format!("duplicate option {arg}")));
            }
            let mut value = || {
                args.next()
                    .filter(|s| !s.is_empty() && !s.starts_with("--"))
                    .ok_or_else(|| invalid(format!("missing argument for {arg}")))
            };
            match key {
                "--val-only" => options.val_only = true,
                "--self-test" | "--thermal-sample" => {}
                "--sirloin" => sirloin = Some(PathBuf::from(value()?)),
                "--fettuccine" => fettuccine = Some(PathBuf::from(value()?)),
                "--qwen35" => qwen = Some(PathBuf::from(value()?)),
                "--incremental-qwen" => options.incremental_qwen = true,
                "--pass2-union-beam" => options.turn_extras.pass2_union_beam = number(value()?)?,
                "--pass2-weight" => options.turn_extras.pass2_weight = decimal(value()?)?,
                "--truecase" => options.turn_extras.truecase_and_question = true,
                "--preserve-digits" => options.preserve_digits = true,
                "--cross-turn-context" => {
                    options.turn_extras.cross_turn_context_turns = number(value()?)?
                }
                "--user-lexicon" => {
                    user_lexicon = Some(PathBuf::from(value()?));
                    options.turn_extras.truecase_and_question = true;
                }
                "--delay-terminal-collection" => live.delay_terminal_collection = true,
                "--live-escalation-beam" => live.escalation_beam = number(value()?)?,
                "--live-escalation-margin" => live.escalation_margin = decimal(value()?)?,
                "--live-qwen" => {}
                "--live-qwen-lambda" => live.lambda = decimal(value()?)?,
                "--live-qwen-hysteresis" => live.hysteresis_delta = decimal(value()?)?,
                "--live-qwen-margin" => live.margin_threshold = decimal(value()?)?,
                "--live-qwen-word-boundary" => live.word_boundary_only = true,
                "--corpus" => corpus = Some(PathBuf::from(value()?)),
                "--studio-pack" => studio = Some(PathBuf::from(value()?)),
                "--out" => out = value()?.into(),
                "--probe-out" => options.probes = Some(value()?.into()),
                "--probes" | "--no-probes" => options.run_probes = Some(key == "--probes"),
                "--backend" => runtime.backend = backend(value()?)?,
                "--closed-gate-backend" => runtime.closed_gate_backend = backend(value()?)?,
                "--modes" => options.modes = value()?.into(),
                "--beam" => {
                    options.modes = match number(value()?)? {
                        1 => "greedy".into(),
                        n @ (3 | 5 | 8 | 16) => format!("beam{n}"),
                        _ => return Err(invalid("expected --beam 1, 3, 5, 8 or 16")),
                    };
                }
                "--policy" => {
                    options.policy = match value()? {
                        "unconstrained" => DecodePolicy::Unconstrained,
                        "la3" => DecodePolicy::La3,
                        "confla3" => DecodePolicy::ConfLa3,
                        _ => return Err(invalid("unknown search policy")),
                    }
                }
                "--wake" => {
                    runtime.wake_mode = match value()? {
                        "always" => WakeMode::Always,
                        "gated" => WakeMode::Gated,
                        "shadow" => WakeMode::Shadow,
                        _ => return Err(invalid("unknown wake policy")),
                    }
                }
                "--kv-cache" => {
                    runtime.kv_cache_override = Some(KvCacheMode::from_str_name(value()?)?)
                }
                "--ctc-threshold" => {
                    let threshold = decimal(value()?)?;
                    if !(0.0..=1.0).contains(&threshold) {
                        return Err(invalid("expected --ctc-threshold between 0 and 1"));
                    }
                    runtime.ctc_threshold = threshold as f32;
                }
                "--max-tokens" => options.max_tokens = Some(number(value()?)?),
                "--threads" => threads = number(value()?)?,
                "--steps-per-submission" => runtime.steps_per_submission = number(value()?)?,
                "--turn-beam" => turn_beam = Some(number(value()?)?).filter(|n| *n != 0),
                "--mbr" => {
                    mbr_temperature.get_or_insert(1.);
                }
                "--mbr-temperature" => mbr_temperature = Some(decimal(value()?)?),
                "--paced" => options.paced = true,
                "--soak-seconds" => soak_seconds = Some(number(value()?)?),
                "--paired-arrivals" => options.paired = true,
                "--separate-arrivals" => (),
                "--short-hold" => options.long_hold = false,
                "--allow-unseen-days" => options.allow_unseen_days = true,
                "--revision-reuse" => runtime.reuse_frontend = true,
                "--revision-draft" => runtime.revision_draft = true,
                "--fast-int8" => runtime.fast_int8 = true,
                "--fp16-activations" => runtime.enable_fp16_activations = true,
                "--beam-draft" | "--no-beam-draft" => runtime.beam_draft = key == "--beam-draft",
                "--force-virtual-subgroup16" => runtime.force_virtual_subgroup16 = true,
                "--force-split-lane" => runtime.force_split_lane = true,
                "--coopmat" | "--no-coopmat" => runtime.enable_coopmat = key == "--coopmat",
                "--pipeline-cache" => runtime.pipeline_cache_path = Some(value()?.into()),
                _ => return Err(invalid(format!("unknown option {arg}"))),
            }
        }

        options.validate()?;
        if require_olmo
            && !qwen
                .as_ref()
                .is_some_and(|p| p.join(bci_core::olmo2::MANIFEST).is_file())
        {
            return Err(invalid("OLMo-2 requires a pack with olmo2_manifest.json"));
        }
        if flags.contains("--separate-arrivals") && studio.is_none() {
            return Err(invalid("--separate-arrivals requires --studio-pack"));
        }
        if soak_seconds.is_some_and(|s| {
            !(1..=3600).contains(&s)
                || !options.paced
                || options.paired
                || options.probes_enabled()
                || options.modes != "greedy"
                || studio.is_none()
                || qwen.is_some()
        }) {
            return Err(invalid("--soak-seconds needs 1..3600 seconds, --studio-pack, --paced and greedy search without probes, pairs or Qwen"));
        }
        if options.incremental_qwen && qwen.is_none() {
            return Err(invalid("--incremental-qwen requires --qwen35"));
        }
        let extras = &options.turn_extras;
        let turn_options = extras.truecase_and_question
            || extras.cross_turn_context_turns > 0
            || extras.pass2_union_beam > 0;
        if turn_options && (qwen.is_none() || sirloin.is_none()) {
            return Err(invalid(
                "Turn rescoring options require --sirloin and --qwen35",
            ));
        }
        if options.preserve_digits && (sirloin.is_none() || (studio.is_none() && qwen.is_none())) {
            return Err(invalid(
                "--preserve-digits requires Studio or turn rescoring",
            ));
        }
        if !matches!(live.escalation_beam, 0 | 3 | 5 | 8) || live.escalation_margin < 0. {
            return Err(invalid(
                "Expected escalation beam 0, 3, 5 or 8 and nonnegative margin",
            ));
        }
        if flags.contains("--live-qwen") {
            if studio.is_none() || qwen.is_none() {
                return Err(invalid("--live-qwen requires --studio-pack and --qwen35"));
            }
            if !flags.contains("--modes") && !flags.contains("--beam") {
                options.modes = if live.escalation_beam > 0 {
                    "greedy"
                } else {
                    "beam3"
                }
                .into();
            }
            if !(matches!(options.modes.as_str(), "beam3" | "beam5" | "beam8")
                || (live.escalation_beam > 0 && options.modes == "greedy"))
            {
                return Err(invalid(
                    "--live-qwen requires --modes beam3, beam5, beam8 or adaptive greedy",
                ));
            }
            live.truecase_and_question = extras.truecase_and_question;
            live.cross_turn_context_turns = extras.cross_turn_context_turns;
            if live.lambda < 0. || live.hysteresis_delta < 0. || live.margin_threshold < 0. {
                return Err(invalid(
                    "Live Qwen weight, hysteresis and margin must be nonnegative",
                ));
            }
            options.live_qwen = Some(live);
        } else if live.word_boundary_only
            || live.delay_terminal_collection
            || flags.contains("--live-escalation-beam")
            || flags.contains("--live-escalation-margin")
            || flags.contains("--live-qwen-margin")
            || flags.contains("--live-qwen-lambda")
            || flags.contains("--live-qwen-hysteresis")
        {
            return Err(invalid("Live Qwen settings require --live-qwen"));
        }
        if (options.incremental_qwen || turn_options || options.preserve_digits)
            && sirloin.is_some()
            && studio.is_none()
            && !options.modes.contains("turn_rescore")
        {
            options.modes.push_str(",turn_rescore");
        }
        if flags.contains("--no-probes") && flags.contains("--probes") {
            return Err(invalid("--no-probes conflicts with --probes"));
        }
        if flags.contains("--coopmat") && flags.contains("--no-coopmat") {
            return Err(invalid("choose one cooperative matrix setting"));
        }
        if flags.contains("--beam-draft") && flags.contains("--no-beam-draft") {
            return Err(invalid("choose one beam drafting setting"));
        }
        if flags.contains("--modes") && flags.contains("--beam") {
            return Err(invalid("choose --beam or --modes"));
        }
        if !flags.contains("--closed-gate-backend") {
            runtime.closed_gate_backend = runtime.backend;
        }
        if studio.is_some() && !flags.contains("--policy") {
            options.policy = DecodePolicy::ConfLa3;
        }
        if !(1..=4).contains(&threads) {
            return Err(invalid("expected 1 to 4 CPU threads"));
        }
        let job = if flags.contains("--thermal-sample") {
            if flags
                .iter()
                .any(|key| !matches!(*key, "--thermal-sample" | "--val-only" | "--out"))
            {
                return Err(invalid("--thermal-sample takes only --val-only and --out"));
            }
            Job::ThermalSample
        } else if flags.contains("--self-test") {
            if sirloin.is_some()
                || fettuccine.is_some()
                || qwen.is_some()
                || corpus.is_some()
                || studio.is_some()
            {
                return Err(invalid("--self-test does not load user packs"));
            }
            Job::SelfTest
        } else {
            let studio_mode = studio.is_some();
            let corpus = match (corpus, studio) {
                (Some(path), None) | (None, Some(path)) => path,
                _ => return Err(invalid("choose a validation corpus or a Studio pack")),
            };
            if options.paced && sirloin.is_none() {
                return Err(invalid("--paced requires a streaming model"));
            }
            if studio_mode && sirloin.is_none() {
                return Err(invalid("Studio requires --sirloin"));
            }
            if options.paired && !studio_mode {
                return Err(invalid("--paired-arrivals requires --studio-pack"));
            }
            if turn_beam.is_some_and(|n| !matches!(n, 8 | 16)) {
                return Err(invalid("expected --turn-beam 8 or 16"));
            }
            if mbr_temperature.is_some_and(|t| t <= 0. || sirloin.is_none() || qwen.is_none()) {
                return Err(invalid("MBR requires Whisper, Qwen and T > 0"));
            }
            match (sirloin, fettuccine, qwen) {
                (Some(pack), None, qwen) => Job::Live {
                    pack,
                    corpus,
                    studio: studio_mode,
                    separate_arrivals: flags.contains("--separate-arrivals"),
                    soak_seconds,
                    qwen,
                    user_lexicon,
                    turn_beam,
                    mbr_temperature,
                },
                (None, Some(pack), None) => Job::Offline { pack, corpus },
                (None, None, Some(pack)) => Job::Qwen { pack, corpus },
                (None, None, None) => return Err(invalid("missing model pack")),
                _ => return Err(invalid("FETTUCCINE expects one offline pack")),
            }
        };
        Ok(Self {
            job,
            runtime,
            options,
            out,
            threads,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(s: &str) -> Command {
        let args: Vec<_> = std::iter::once("--val-only")
            .chain(s.split_whitespace())
            .map(str::to_owned)
            .collect();
        Command::parse(&args).unwrap()
    }

    #[test]
    fn incremental_and_live_qwen_are_independent_opt_ins() {
        let studio = "--sirloin pack --studio-pack data --qwen35 lm";
        let off = parse(studio).options;
        assert!(!off.incremental_qwen && off.live_qwen.is_none());
        let live = parse(&format!("{studio} --live-qwen")).options;
        assert!(!live.incremental_qwen);
        assert_eq!(live.modes, "beam3");
        let config = live.live_qwen.unwrap();
        assert_eq!(config.margin_threshold, 0.);
        assert_eq!((config.lambda, config.hysteresis_delta), (0.60, 0.15));
        assert!(!config.include_suffix && !config.word_boundary_only);
        let both = parse(&format!(
            "{studio} --modes beam3 --live-qwen-lambda 0 --incremental-qwen --live-qwen \
             --live-qwen-hysteresis 0.025 --live-qwen-word-boundary --live-qwen-margin 1.5"
        ))
        .options;
        assert!(both.incremental_qwen);
        assert_eq!(both.modes, "beam3");
        let config = both.live_qwen.unwrap();
        assert_eq!((config.lambda, config.hysteresis_delta), (0., 0.025));
        assert_eq!(config.margin_threshold, 1.5);
        assert!(!config.include_suffix && config.word_boundary_only);
    }

    #[test]
    fn opt_in_union_language_and_adaptive_settings_reach_both_scorers() {
        let jobs = "--sirloin pack --qwen35 lm";
        let defaults = parse(&format!("{jobs} --corpus val")).options;
        assert_eq!(
            (
                defaults.turn_extras.pass2_union_beam,
                defaults.turn_extras.pass2_weight
            ),
            (0, 0.5)
        );
        assert!(!defaults.turn_extras.truecase_and_question && !defaults.preserve_digits);
        assert_eq!(defaults.turn_extras.cross_turn_context_turns, 0);
        let command = parse(&format!("{jobs} --corpus val --pass2-union-beam 16 --pass2-weight 0.4 --user-lexicon names.txt --preserve-digits --cross-turn-context 2"));
        assert_eq!(command.options.modes, "greedy,turn_rescore");
        assert!(
            matches!(command.job, Job::Live { user_lexicon: Some(ref path), .. } if path == std::path::Path::new("names.txt"))
        );
        let turn = &command.options.turn_extras;
        assert_eq!((turn.pass2_union_beam, turn.pass2_weight), (16, 0.4));
        assert!(turn.truecase_and_question && command.options.preserve_digits);
        assert_eq!(turn.cross_turn_context_turns, 2);
        for width in [3, 5, 8] {
            let options = parse(&format!("{jobs} --studio-pack val --modes greedy --live-qwen --delay-terminal-collection --live-escalation-beam {width} --truecase --cross-turn-context 1")).options;
            let live = options.live_qwen.unwrap();
            assert!(live.delay_terminal_collection && live.truecase_and_question);
            assert_eq!((live.escalation_beam, live.escalation_margin), (width, 1.5));
            assert_eq!(live.cross_turn_context_turns, 1);
        }
    }

    #[test]
    fn invalid_margins_and_conflicting_settings_are_rejected_before_opening_packs() {
        for extra in [
            "--pass2-union-beam 3",
            "--pass2-weight 1.01",
            "--pass2-weight NaN",
            "--cross-turn-context 3",
            "--delay-terminal-collection",
            "--live-escalation-beam 8",
            "--live-qwen --live-escalation-beam 16",
            "--live-qwen --live-escalation-margin -0.01",
            "--live-qwen --live-escalation-margin inf",
            "--live-qwen --live-qwen-margin -0.01",
            "--live-qwen --live-qwen-margin NaN",
            "--live-qwen --live-qwen-margin inf",
            "--live-qwen-margin 0",
            "--beam-draft --no-beam-draft",
            "--thermal-sample",
        ] {
            let line = format!("--val-only --sirloin pack --studio-pack data --qwen35 lm {extra}");
            let args: Vec<_> = line.split_whitespace().map(str::to_owned).collect();
            assert!(Command::parse(&args).is_err(), "{extra}");
        }
        let runtime = parse("--self-test").runtime;
        assert!(runtime.beam_draft && !runtime.enable_fp16_activations);
        assert!(parse("--self-test --beam-draft").runtime.beam_draft);
        let runtime = parse("--self-test --no-beam-draft --fp16-activations").runtime;
        assert!(!runtime.beam_draft && runtime.enable_fp16_activations);
        assert!(matches!(parse("--thermal-sample").job, Job::ThermalSample));
    }

    #[test]
    fn soak_is_a_bounded_paced_acoustic_studio_take() {
        let input = "--sirloin p --studio-pack data --paced --soak-seconds 1800";
        assert!(matches!(
            parse(input).job,
            Job::Live {
                soak_seconds: Some(1800),
                ..
            }
        ));
        for args in [
            input.replace("1800", "0"),
            input.replace("1800", "3601"),
            input.replace("--paced", ""),
            input.replace("--studio-pack", "--corpus"),
            format!("{input} --paired-arrivals"),
            format!("{input} --qwen35 lm"),
            format!("{input} --modes beam3"),
            format!("{input} --probes"),
        ] {
            let line = format!("--val-only {args}");
            let values: Vec<_> = line.split_whitespace().map(str::to_owned).collect();
            assert!(Command::parse(&values).is_err(), "{args}");
        }
    }

    #[test]
    fn incremental_cli_selects_turn_scoring_only_for_speech() {
        let flags = "--qwen35 lm --corpus data --incremental-qwen";
        let standalone = parse(flags);
        assert!(matches!(standalone.job, Job::Qwen { .. }));
        assert!(standalone.options.incremental_qwen);
        assert!(!standalone.options.modes.contains("turn_rescore"));
        for modes in ["greedy", "greedy,turn_rescore"] {
            let cmd = parse(&format!("{flags} --sirloin model --modes {modes}"));
            assert_eq!(cmd.options.modes, "greedy,turn_rescore");
            assert!(cmd.options.live_qwen.is_none());
        }
        let cmd = parse(
            "--qwen35 lm --sirloin model --studio-pack data --incremental-qwen --modes greedy",
        );
        assert_eq!(cmd.options.modes, "greedy");
    }

    #[test]
    fn studio_policy_gate_backend_and_turn_settings() {
        let cmd = parse("--sirloin pack --studio-pack data --backend vulkan --paired-arrivals");
        assert_eq!(cmd.runtime.closed_gate_backend, BackendKind::Vulkan);
        assert_eq!(cmd.options.policy, DecodePolicy::ConfLa3);
        assert!(cmd.options.paired && cmd.options.long_hold);
        let cmd = parse(
            "--sirloin pack --studio-pack data --qwen35 lm --policy la3 --short-hold \
             --closed-gate-backend cpu --backend vulkan --turn-beam 16 --mbr-temperature 0.7 --mbr",
        );
        assert_eq!(cmd.runtime.closed_gate_backend, BackendKind::Cpu);
        assert_eq!(cmd.options.policy, DecodePolicy::La3);
        assert!(!cmd.options.long_hold);
        assert!(matches!(cmd.job, Job::Live {
            studio: true, qwen: Some(_), turn_beam: Some(16), mbr_temperature: Some(t), ..
        } if t == 0.7));
    }

    #[test]
    fn paced_replay_requires_an_explicit_probe_request() {
        for (extra, probes) in [
            ("", false),
            ("--probes", true),
            ("--no-probes", false),
            ("--probe-out dir", true),
        ] {
            let cmd = parse(&format!("--sirloin pack --corpus data --paced {extra}"));
            assert!(cmd.options.paced);
            assert_eq!(cmd.options.probes_enabled(), probes);
        }
    }

    #[test]
    fn beam_alias_and_all_cache_modes_reach_replay() {
        for (width, mode) in [(1, "greedy"), (3, "beam3"), (8, "beam8"), (16, "beam16")] {
            let cmd = parse(&format!("--fettuccine pack --corpus data --beam {width}"));
            assert_eq!(cmd.options.modes, mode);
        }
        for cache in [
            "fp16",
            "q8_0",
            "q8_decoder",
            "q8_source",
            "q8_cross",
            "q8_cross_blocks",
            "q11_0",
        ] {
            let cmd = parse(&format!("--sirloin pack --corpus data --kv-cache {cache}"));
            assert_eq!(cmd.runtime.kv_cache_override.unwrap().as_str(), cache);
        }
    }

    #[test]
    fn extended_flags_reach_the_runtime_configuration() {
        let cmd = parse(
            "--sirloin pack --corpus data --backend vulkan --wake shadow --ctc-threshold 0.6 \
             --revision-draft --reuse-frontend --enable-coopmat --steps-per-submission 2 \
             --pipeline-cache local.vk --allow-unseen-days --force-split-lane --max-tokens 4096",
        );
        let cfg = &cmd.runtime;
        assert_eq!(cfg.wake_mode, WakeMode::Shadow);
        assert_eq!(cfg.ctc_threshold, 0.6);
        assert_eq!(cfg.steps_per_submission, 2);
        assert!(
            cfg.enable_coopmat && cfg.reuse_frontend && cfg.revision_draft && cfg.force_split_lane
        );
        assert_eq!(cfg.pipeline_cache_path, Some("local.vk".into()));
        assert!(cmd.options.allow_unseen_days);
        assert_eq!(cmd.options.max_tokens, Some(4096));
    }
}
