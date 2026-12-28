//! Exercise the actual CLI boundary, including the order of file access.
#![forbid(unsafe_code)]

use serde_json::Value;
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
    sync::atomic::{AtomicU32, Ordering},
};

fn cli() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_bci_replay_rs"));
    command
        .env_remove("BCI_VULKAN_FORCE_VIRTUAL_SUBGROUP_16")
        .env_remove("BCI_VULKAN_FORCE_SPLIT_LANE");
    command
}

fn rejected(out: Output, message: &str) {
    let error = String::from_utf8(out.stderr).unwrap();
    assert_eq!(out.status.code(), Some(1), "{error}");
    assert!(out.stdout.is_empty());
    assert!(error.contains(message), "expected {message:?} in {error:?}");
}

fn json(out: &Output) -> Value {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "bci-cli-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn validation_lock_covers_self_test_and_all_models_before_output_open() {
    let dir = Scratch::new();
    let path = dir.0.join("missing.json");
    for args in [
        "--self-test",
        "--sirloin absent --corpus absent",
        "--fettuccine absent --corpus absent",
        "--qwen35 absent --corpus absent",
        "--olmo2 absent --corpus absent --incremental-olmo2",
        "--sirloin absent --studio-pack absent --olmo2 absent --live-olmo2",
        "--qwen35 absent --corpus absent --incremental-qwen",
        "--sirloin absent --studio-pack absent --qwen35 absent --live-qwen",
        "--sirloin absent --studio-pack absent --qwen35 absent --user-lexicon absent --truecase --pass2-union-beam 8 --cross-turn-context 2",
        "--sirloin absent --studio-pack absent --qwen35 absent --live-qwen --live-escalation-beam 8 --delay-terminal-collection",
        "--sirloin absent --studio-pack absent",
    ] {
        let output = cli()
            .args(args.split_whitespace())
            .arg("--out")
            .arg(&path)
            .output()
            .unwrap();
        rejected(output, "--val-only is required. BIT-test is locked.");
        assert!(!path.exists());
    }
}

#[test]
fn help_is_standalone() {
    let out = cli().arg("--help").output().unwrap();
    assert!(out.status.success());
    let help = String::from_utf8(out.stdout).unwrap();
    for flag in [
        "--val-only",
        "--probe-out",
        "--studio-pack",
        "--incremental-qwen",
        "--live-qwen",
        "--live-qwen-lambda",
        "--live-qwen-hysteresis",
        "--live-qwen-word-boundary",
        "--pass2-union-beam",
        "--pass2-weight",
        "--truecase",
        "--user-lexicon",
        "--preserve-digits",
        "--cross-turn-context",
        "--delay-terminal-collection",
        "--live-escalation-beam",
        "--live-escalation-margin",
        "--steps-per-submission",
        "--self-test",
    ] {
        assert!(help.contains(flag));
    }
    rejected(
        cli().args(["--help", "--val-only"]).output().unwrap(),
        "unknown option",
    );
}

#[test]
fn invalid_arguments_fail_before_loading_packs() {
    for (args, message) in [
        ("--incremental-qwen", "--incremental-qwen requires --qwen35"),
        (
            "--qwen35 lm --corpus data --live-qwen",
            "requires --studio-pack and --qwen35",
        ),
        (
            "--sirloin speech --studio-pack data --live-qwen",
            "requires --studio-pack and --qwen35",
        ),
        ("--live-qwen-word-boundary", "settings require --live-qwen"),
        ("--live-qwen-lambda 0", "settings require --live-qwen"),
        (
            "--live-qwen-hysteresis 0.15",
            "settings require --live-qwen",
        ),
        ("--live-qwen-lambda NaN", "finite decimal"),
        ("--live-qwen-hysteresis inf", "finite decimal"),
        ("--live-qwen --live-qwen", "duplicate option"),
        ("--val-only --self-test", "duplicate option"),
        ("--self-test --corpus absent", "does not load"),
        ("--backend gpu", "backend"),
        ("--sirloin --corpus a", "missing argument"),
        ("--sirloin a --corpus b --fettuccine c", "offline pack"),
        ("--studio-pack a --qwen35 b", "Studio requires"),
        (
            "--sirloin a --studio-pack b --corpus c",
            "validation corpus",
        ),
        ("--qwen35 a --corpus b --paced", "streaming model"),
        (
            "--sirloin a --corpus b --paired-arrivals",
            "requires --studio-pack",
        ),
        ("--no-probes --probe-out p", "conflicts"),
        ("--probes --no-probes", "conflicts"),
        ("--probe-out p --no-probes --probes", "conflicts"),
        ("--threads 5", "CPU threads"),
        ("--max-tokens 0", "token budget"),
        ("--max-tokens 4097", "token budget"),
        ("--max-tokens +5", "unsigned integer"),
        ("--beam 2", "--beam"),
        ("--modes greedy --beam 1", "choose --beam"),
        ("--ctc-threshold NaN", "finite decimal"),
        ("--ctc-threshold 1.01", "between 0 and 1"),
        ("--steps-per-submission -1", "unsigned integer"),
        ("--revision-reuse --reuse-frontend", "duplicate option"),
        ("--enable-coopmat --no-coopmat", "cooperative matrix"),
        (
            "--force-virtual-subgroup-16 --force-virtual-subgroup16",
            "duplicate option",
        ),
        ("--sirloin a --corpus b --turn-beam 3", "turn-beam"),
        ("--sirloin a --corpus b --mbr", "MBR requires"),
        (
            "--sirloin a --corpus b --qwen35 c --mbr-temperature 0",
            "MBR requires",
        ),
        ("--policy unknown", "policy"),
        ("--wake unsupported", "wake"),
    ] {
        rejected(
            cli()
                .arg("--val-only")
                .args(args.split_whitespace())
                .output()
                .unwrap(),
            message,
        );
    }
}

#[test]
fn live_settings_reject_invalid_modes_and_negative_values_before_loading() {
    for (extra, expected) in [
        ("--modes greedy", "requires --modes beam3"),
        ("--modes beam3,greedy", "requires --modes beam3"),
        ("--beam 1", "requires --modes beam3"),
        ("--live-qwen-hysteresis -0.01", "must be nonnegative"),
        ("--live-qwen-lambda -1", "must be nonnegative"),
    ] {
        let output = cli()
            .args([
                "--val-only",
                "--sirloin",
                "speech",
                "--qwen35",
                "lm",
                "--studio-pack",
                "data",
                "--live-qwen",
            ])
            .args(extra.split_whitespace())
            .output()
            .unwrap();
        rejected(output, expected);
    }
}

#[test]
fn cpu_incremental_validation_matches_trie_for_both_layouts_and_all_formats() {
    let Some(dir) = std::env::var_os("BCI_CORE_FIXTURES") else {
        return;
    };
    let root = PathBuf::from(dir).join("qwen35");
    for layout in ["linear", "metal_simd"] {
        let pack = root.join(layout);
        for format in ["rawLower", "sentPeriod", "spokenPrompt"] {
            let corpus = pack.join(format).join("corpus.json");
            let replay = |incremental| {
                let mut cmd = cli();
                cmd.args(["--val-only", "--backend", "cpu", "--out", "-", "--qwen35"])
                    .arg(&pack)
                    .arg("--corpus")
                    .arg(&corpus);
                if incremental {
                    cmd.arg("--incremental-qwen");
                }
                json(&cmd.output().unwrap())
            };
            let baseline = replay(false);
            assert!(baseline.get("incremental_qwen").is_none());
            assert!(baseline["mode_timings"].get("prefill").is_none());
            let actual = replay(true);
            assert_eq!(actual["incremental_qwen"], true);
            assert_eq!(actual["format"], format);
            for key in ["scores", "token_scores"] {
                assert_eq!(actual[key], baseline[key]);
                assert_eq!(actual[format!("incremental_{key}")], baseline[key]);
            }
            assert_eq!(actual["probability_sha256"], baseline["probability_sha256"]);
            assert_eq!(actual["incremental_sentence_max_abs"], 0.);
            assert_eq!(actual["incremental_token_max_abs"], 0.);
            let batches = actual["incremental_batches"].as_array().unwrap();
            let count = actual["scores"].as_array().unwrap().len();
            assert_eq!(batches.len(), count.div_ceil(16));
            for (i, row) in batches.iter().enumerate() {
                assert_eq!(row["start"], i * 16);
                assert_eq!(row["count"], (count - i * 16).min(16));
                assert!(row["cache_hit_tokens"].is_u64() && row["advanced_tokens"].is_u64());
                assert!(row["rolled_back"].is_boolean() && row["memo_hit"].is_boolean());
                assert_eq!(row["live_qwen_ms"], 0.);
            }
            for mode in ["prefill", "incremental"] {
                assert_eq!(
                    actual["mode_timings"][mode]["chunk_ms"]
                        .as_array()
                        .unwrap()
                        .len(),
                    batches.len()
                );
            }
        }
    }
}

#[test]
fn report_preflight_precedes_model_loading_and_preserves_rejected_runs() {
    let dir = Scratch::new();
    let report = dir.0.join("report.json");
    let run = |p: &std::path::Path| {
        cli()
            .current_dir(&dir.0)
            .args([
                "--val-only",
                "--sirloin",
                "missing-pack",
                "--corpus",
                "missing-corpus",
                "--out",
            ])
            .arg(p)
            .output()
            .unwrap()
    };
    rejected(run(&dir.0), "cannot open --out");
    fs::write(&report, b"previous report\n").unwrap();
    rejected(run(&report.join("child")), "cannot open --out");
    let output = run(&report);
    assert_eq!(output.status.code(), Some(1));
    assert!(!String::from_utf8_lossy(&output.stderr).contains("cannot open --out"));
    assert_eq!(fs::read(&report).unwrap(), b"previous report\n");
}

#[test]
fn self_test_stdout_contains_actual_measurements_and_runtime_options() {
    let out = cli()
        .args([
            "--val-only",
            "--self-test",
            "--threads",
            "1",
            "--fast-int8",
            "--out",
            "-",
        ])
        .env("BCI_VULKAN_FORCE_VIRTUAL_SUBGROUP_16", "1")
        .env("BCI_VULKAN_FORCE_SPLIT_LANE", "1")
        .output()
        .unwrap();
    let root = json(&out);
    assert_eq!(root["backend"], "cpu");
    assert_eq!(root["split"], "val");
    assert_eq!(root["threads"], 1);
    for key in [
        "passed",
        "self_test",
        "force_virtual_subgroup16",
        "force_split_lane",
        "fast_int8",
    ] {
        assert_eq!(root[key], true, "{key}");
    }
    let names = root["checks"].as_array().unwrap();
    assert_eq!(root["count"], names.len());
    assert!(names.len() >= 10);
    assert_eq!(root["measurements"]["cpu_dot_products"][0], 263.625);
    assert!(root["capabilities"]["vulkan_available"].is_boolean());
}

#[test]
fn file_reports_are_compact_and_replace_old_data_only_on_success() {
    let dir = Scratch::new();
    let path = dir.0.join("nested/report.json");
    for existing in [false, true] {
        if existing {
            fs::write(&path, [b'x'; 32 * 1024]).unwrap();
        }
        let out = cli()
            .args(["--val-only", "--self-test", "--out"])
            .arg(&path)
            .env("BCI_VULKAN_FORCE_VIRTUAL_SUBGROUP_16", "0")
            .env("BCI_VULKAN_FORCE_SPLIT_LANE", "0")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(out.stdout.is_empty());
        let body = fs::read_to_string(&path).unwrap();
        assert!(body.ends_with('\n'));
        assert_eq!(body.lines().count(), 1);
        let report: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(report["passed"], true);
        assert_eq!(report["threads"], 4);
        assert_eq!(report["fast_int8"], false);
        assert_eq!(report["force_virtual_subgroup16"], false);
        assert_ne!(report["force_split_lane"], true);
    }
}
