#![forbid(unsafe_code)]
use crate::{scripted::*, temp::TempDir};
use bci_core::*;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::Duration;

fn row(bins: usize) -> Value {
    json!({"id":0,"day":3,"num_bins":bins,"spikes":vec![0.;bins],"reference":"Yes!",
        "decoder_input_ids":[3]})
}
fn corpus(rows: Vec<Value>) -> Value {
    json!({"split":"val","val_index_sha256":sha256(b"validation"),"trials":rows})
}
fn write(tmp: &TempDir, root: &Value) -> PathBuf {
    let path = tmp.0.join("corpus.json");
    std::fs::write(&path, root.to_string()).unwrap();
    path
}

#[test]
fn validation_lock_covers_root_rows_ids_and_modes_before_inference() {
    let tmp = TempDir::new();
    let (mut engine, s) = session(2048, RuntimeConfig::default());
    let options = ReplayOptions::validation();
    let path = write(&tmp, &corpus(vec![row(16)]));
    assert!(
        replay::speech(&path, &ReplayOptions::default(), &mut engine, None)
            .unwrap_err()
            .to_string()
            .contains("--val-only")
    );
    for mode in ["", "greedy,", "greedy,greedy", "beam4", "turn_rescore"] {
        let opts = ReplayOptions {
            modes: mode.into(),
            ..options.clone()
        };
        assert!(replay::speech(&path, &opts, &mut engine, None).is_err());
    }
    for (key, value) in [
        ("split", json!("train")),
        ("val_index_sha256", json!(sha256(b"other"))),
        ("chunk_bins", json!(8)),
        ("bin_ms", json!(10)),
        ("max_tokens", json!(0)),
        ("flush_bins", json!(65536)),
    ] {
        let mut root = corpus(vec![row(16)]);
        root[key] = value;
        assert!(replay::speech(&write(&tmp, &root), &options, &mut engine, None).is_err());
    }
    for (key, value) in [
        ("split", json!("test")),
        ("val_index_sha256", json!(sha256(b"other"))),
        ("day", json!(-1)),
        ("day", json!(99)),
        ("id", json!(0)),
        ("num_bins", json!(0)),
        ("day", json!(3.5)),
    ] {
        let mut second = row(16);
        second["id"] = json!(1);
        second[key] = value;
        let root = corpus(vec![row(16), second]);
        assert!(replay::speech(&write(&tmp, &root), &options, &mut engine, None).is_err());
    }
    assert_eq!(s.lock().unwrap().resets, 0);
    let mut unseen = row(16);
    unseen["day"] = json!(99);
    let allow = ReplayOptions {
        allow_unseen_days: true,
        ..options
    };
    let out = replay::speech(
        &write(&tmp, &corpus(vec![unseen])),
        &allow,
        &mut engine,
        None,
    )
    .unwrap();
    assert_eq!(out["trials"][0]["day"], 99);
    assert_eq!(s.lock().unwrap().resets, 1);
}

#[test]
fn rejects_unavailable_revision_and_wrong_ilme_day_up_front() {
    let tmp = TempDir::new();
    let (mut model, s) = Scripted::new(128);
    model.m.pass2_max_bins = 0;
    let mut engine =
        StreamingSession::new(Box::new(model), tokenizer(), RuntimeConfig::default()).unwrap();
    let pass = ReplayOptions {
        modes: "pass2".into(),
        ..ReplayOptions::validation()
    };
    let path = write(&tmp, &corpus(vec![row(16)]));
    assert!(replay::speech(&path, &pass, &mut engine, None)
        .unwrap_err()
        .to_string()
        .contains("pass2_max_bins"));
    assert_eq!(s.lock().unwrap().resets, 0);
    let (mut engine, s) = session(128, RuntimeConfig::default());
    for n in [0, 17, 129] {
        let mut root = corpus(vec![row(16)]);
        root["trials"][0]["revision_bins"] = json!(n);
        assert!(replay::speech(&write(&tmp, &root), &pass, &mut engine, None).is_err());
    }
    for (key, value) in [("ilme_day", 8), ("ilme_bins", 63)] {
        let mut root = corpus(vec![row(16)]);
        root["ilme_paths"] = json!([[0]]);
        root[key] = json!(value);
        assert!(replay::speech(&write(&tmp, &root), &pass, &mut engine, None).is_err());
    }
    assert_eq!(s.lock().unwrap().resets, 0);
}

#[test]
fn mixed_mode_reports_share_encoder_and_revision_excludes_flush() {
    let tmp = TempDir::new();
    let (mut engine, s) = session(
        128,
        RuntimeConfig {
            backend: BackendKind::Cpu,
            revision_draft: true,
            ..Default::default()
        },
    );
    let mut root = corpus(vec![row(32)]);
    root["ilme_paths"] = json!([[1, 2], [0]]);
    root["ilme_day"] = json!(3);
    root["ilme_bins"] = json!(64);
    root["flush_bins"] = json!(8);
    let options = ReplayOptions {
        modes: "greedy,beam3,beam8,beam16,pass2,turn_rescore".into(),
        ..ReplayOptions::validation()
    };
    let mut lm = Lm::new();
    let report = replay::speech(&write(&tmp, &root), &options, &mut engine, Some(&mut lm)).unwrap();
    assert_eq!(report["backend"], "cpu");
    assert_eq!(report["chunk_ms"].as_array().unwrap().len(), 3);
    for mode in ["greedy", "beam3", "beam8", "beam16"] {
        assert_eq!(
            report["mode_timings"][mode]["chunk_ms"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
        assert_eq!(report["trials"][0][mode]["word_edits"], 0);
        assert_eq!(report["trials"][0][mode]["encode_ms"], 3.);
    }
    assert!(report.get("backlog_completion_ms").is_none());
    assert!((report["shared_encoder_gpu_ms"].as_f64().unwrap() - 0.6).abs() < 1e-9);
    assert!((report["gpu_active_ms"].as_f64().unwrap() - 0.6).abs() < 1e-9);
    assert_eq!(report["trials"][0]["pass2"]["revision_bins"], 32);
    assert_eq!(report["trials"][0]["ilme_logprobs"], json!([0., 0.]));
    assert_eq!(report["trials"][0]["turn_rescore"]["winning_text"], "no");
    assert_eq!(report["trials"][0]["turn_rescore"]["word_edits"], 1);
    assert_eq!(s.lock().unwrap().revision, Some((32, 32, vec![0])));
    assert_eq!(s.lock().unwrap().flush, [false, false, true]);
    assert!(!engine.is_ready());
    let output = tmp.0.join("report.json");
    replay::write_report(&output, &report).unwrap();
    let readback: Value = serde_json::from_slice(&std::fs::read(output).unwrap()).unwrap();
    assert_eq!(readback["split"], "val");
    assert_eq!(
        readback["trials"][0]["pass2"]["text"],
        report["trials"][0]["pass2"]["text"]
    );
}

#[test]
fn speech_replay_drafts_only_the_previous_greedy_display() {
    let tmp = TempDir::new();
    let path = write(&tmp, &corpus(vec![row(48)]));
    let options = ReplayOptions {
        modes: "greedy,beam3".into(),
        policy: DecodePolicy::ConfLa3,
        run_probes: Some(false),
        ..ReplayOptions::validation()
    };
    for enabled in [true, false] {
        let (mut engine, state) = session(
            2048,
            RuntimeConfig {
                beam_draft: enabled,
                ..Default::default()
            },
        );
        replay::speech(&path, &options, &mut engine, None).unwrap();
        let state = state.lock().unwrap();
        let drafts: Vec<_> = state
            .drafts
            .iter()
            .filter(|(width, _)| *width == 1)
            .collect();
        assert!(drafts[0].1.is_empty());
        assert_eq!(drafts[1].1, if enabled { vec![0] } else { vec![] });
        assert!(state
            .drafts
            .iter()
            .all(|(width, tail)| *width == 1 || tail.is_empty()));
    }
}

#[test]
fn future_probe_detects_prior_deltas_and_skips_when_requested() {
    let tmp = TempDir::new();
    let (mut engine, s) = session(2048, RuntimeConfig::default());
    let mut trial = row(16);
    trial["future_spikes"] = json!(vec![0.25; 16]);
    trial["future_cuts"] = json!([7]);
    let path = write(&tmp, &corpus(vec![trial]));
    let mut options = ReplayOptions::validation();
    let out = replay::speech(&path, &options, &mut engine, None).unwrap();
    assert_eq!(out["trials"][0]["max_future_delta"], 0.);
    s.lock().unwrap().leak_future = true;
    options.run_probes = Some(false);
    let out = replay::speech(&path, &options, &mut engine, None).unwrap();
    assert!(out["trials"][0].get("max_future_delta").is_none());
    options.run_probes = None;
    options.paced = true;
    let out = replay::speech(&path, &options, &mut engine, None).unwrap();
    assert_eq!(out["probes_enabled"], false);
    assert_eq!(out["backlog_completion_ms"].as_array().unwrap().len(), 1);
    assert!(out["mode_timings"]["greedy"]["backlog_latency_ms"]["p99"].is_number());
    options.run_probes = Some(true);
    let err = replay::speech(&path, &options, &mut engine, None).unwrap_err();
    assert!(err.to_string().contains("max_future_delta > 0"), "{err}");
}

#[test]
fn complete_probes_check_prior_logits_and_vacuous_suffixes() {
    let tmp = TempDir::new();
    let (mut engine, s) = session(2048, RuntimeConfig::default());
    let mut trial = row(35);
    trial["future_spikes"] = json!(vec![0.25; 35]);
    trial["future_cuts"] = json!([7, 16, 17, 32, 34]);
    let path = write(&tmp, &corpus(vec![trial.clone()]));
    let probes = tmp.0.join("probes");
    let mut opts = ReplayOptions {
        probes: Some(probes.clone()),
        modes: "pass2".into(),
        ..ReplayOptions::validation()
    };
    let out = replay::speech(&path, &opts, &mut engine, None).unwrap();
    assert_eq!(out["trials"][0]["future_boundaries"], 5);
    for (key, size) in [
        ("logits", 7 * 4),
        ("encoder_hidden", 35 * 4),
        ("ctc_blank_winner", 35),
        ("ctc_blank", 35 * 4),
        ("ctc_nonblank", 35 * 4),
        ("pass2_logits", 7 * 4),
        ("pass2_encoder_hidden", 35 * 4),
    ] {
        assert_eq!(
            std::fs::metadata(probes.join(format!("trial_0_{key}.bin")))
                .unwrap()
                .len(),
            size
        );
    }
    s.lock().unwrap().change_logit = true;
    assert!(replay::speech(&path, &opts, &mut engine, None)
        .unwrap_err()
        .to_string()
        .contains("prior decoder logit"));
    s.lock().unwrap().change_logit = false;
    trial["future_spikes"] = json!(vec![1e-12; 35]);
    assert!(
        replay::speech(&write(&tmp, &corpus(vec![trial])), &opts, &mut engine, None)
            .unwrap_err()
            .to_string()
            .contains("FP16")
    );
    opts.run_probes = Some(false);
    assert!(opts.validate().is_err());
    opts.run_probes = None;
    opts.paced = true;
    assert!(opts.probes_enabled());
}

#[test]
fn pacing_preserves_scheduled_origin_and_cancellation_interrupts_wait() {
    use bci_core::telemetry::Pacer;
    let mut series = TimingSeries::default();
    series.record(110., 120., Some(100.), 20.);
    series.record(440., 740., Some(420.), 0.);
    series.record(800., 1100., Some(740.), 21.);
    let mut out = json!({});
    series.write(&mut out).unwrap();
    assert_eq!(out["chunk_ms"], json!([30., 300., 321.]));
    assert_eq!(out["backlog_completion_ms"], json!([20., 320., 360.]));
    assert_eq!(out["chunks_over_320ms"], 1);
    assert_eq!(out["backlog_over_320ms"], 1);
    let cancel = Arc::new(AtomicBool::new(false));
    let mut pacer = Pacer::new(true);
    let first = pacer.wait_for_arrival(None).unwrap().unwrap();
    let next = pacer.wait_for_arrival(None).unwrap().unwrap();
    assert!((next - first - 320.).abs() < 1e-6);
    // Start a fresh wait so a delayed first quantum cannot turn this into a
    // catch-up packet before the cancelling thread runs.
    let mut pacer = Pacer::new(true);
    pacer.wait_for_arrival(None).unwrap();
    let flag = cancel.clone();
    let thread = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(20));
        flag.store(true, Ordering::Relaxed);
    });
    assert!(matches!(
        pacer.wait_for_arrival(Some(&cancel)),
        Err(BciError::Cancelled)
    ));
    thread.join().unwrap();
    let (mut engine, s) = session(128, RuntimeConfig::default());
    let opts = ReplayOptions {
        cancel: Some(cancel),
        ..ReplayOptions::validation()
    };
    assert!(matches!(
        replay::speech(std::path::Path::new("unused"), &opts, &mut engine, None),
        Err(BciError::Cancelled)
    ));
    assert_eq!(s.lock().unwrap().resets, 0);
}

#[test]
fn offline_file_inputs_are_confined_hashed_and_adapter_bound() {
    let tmp = TempDir::new();
    let outside = TempDir::new();
    let (model, s) = Offline::new(Some(3));
    let mut engine = FettuccineSession::new(Box::new(model));
    let opts = ReplayOptions {
        modes: "greedy,beam16".into(),
        probes: Some(tmp.0.join("out")),
        ..ReplayOptions::validation()
    };
    let mut r = row(16);
    r["spikes"] = json!("input.bin");
    r["dtype"] = json!("float16");
    let payload = vec![0; 32];
    r["spikes_sha256"] = json!(sha256(&payload));
    std::fs::write(tmp.0.join("input.bin"), &payload).unwrap();
    let mut other = r.clone();
    other["id"] = json!("other");
    other["day"] = json!(8);
    let path = write(&tmp, &corpus(vec![r.clone(), other]));
    let allow = ReplayOptions {
        allow_unseen_days: true,
        ..opts.clone()
    };
    assert!(replay::offline(&path, &allow, &mut engine)
        .unwrap_err()
        .to_string()
        .contains("adapter_day"));
    assert_eq!(s.lock().unwrap().calls, 0);
    let path = write(&tmp, &corpus(vec![r.clone()]));
    let report = replay::offline(&path, &opts, &mut engine).unwrap();
    assert_eq!(report["trials"][0]["beam16"]["wer"], 0.);
    assert_eq!(s.lock().unwrap().calls, 3);
    assert_eq!(
        std::fs::read(tmp.0.join("out/trial_0_logits.bin"))
            .unwrap()
            .len(),
        32
    );
    std::fs::write(tmp.0.join("input.bin"), [1; 32]).unwrap();
    assert!(replay::offline(&path, &opts, &mut engine)
        .unwrap_err()
        .to_string()
        .contains("SHA-256"));
    let external = outside.0.join("external.bin");
    std::fs::write(&external, payload).unwrap();
    std::os::unix::fs::symlink(&external, tmp.0.join("escape.bin")).unwrap();
    for key in [
        "escape.bin",
        external.to_str().unwrap(),
        "",
        "input\u{0}.bin",
    ] {
        r["spikes"] = json!(key);
        assert!(
            replay::offline(&write(&tmp, &corpus(vec![r.clone()])), &opts, &mut engine).is_err()
        );
    }
    r.as_object_mut().unwrap().remove("spikes_sha256");
    r["spikes"] = json!(vec![vec![0.]; 16]);
    assert!(replay::offline(&write(&tmp, &corpus(vec![r.clone()])), &opts, &mut engine).is_ok());
    // Independent NumPy 1.0 header and a little-endian FP32 payload.
    let header = b"{'descr': '<f4', 'fortran_order': False, 'shape': (16,1), }     \n";
    let mut npy = b"\x93NUMPY\x01\x00".to_vec();
    npy.extend((header.len() as u16).to_le_bytes());
    npy.extend(header);
    npy.extend([0; 64]);
    std::fs::write(tmp.0.join("input.npy"), &npy).unwrap();
    r.as_object_mut().unwrap().remove("spikes");
    r["spikes_file"] = json!("input.npy");
    r["spikes_file_sha256"] = json!(sha256(&npy));
    assert!(replay::offline(&write(&tmp, &corpus(vec![r])), &opts, &mut engine).is_ok());
}

#[test]
fn qwen_reports_16_row_batches_flat_control_and_index_enforcement() {
    let tmp = TempDir::new();
    let candidates: Vec<_> = (0..33).map(|n| format!("word {n}")).collect();
    let mut root = json!({"split":"val","val_index_sha256":sha256(b"validation"),"candidates":candidates,"format":"spokenPrompt"});
    let mut model = Lm::new();
    let options = ReplayOptions::validation();
    model.m.val_index_sha256 = Some(sha256(b"different"));
    let path = write(&tmp, &root);
    assert!(replay::qwen(&path, &options, &mut model).is_err());
    assert!(model.calls.is_empty());
    model.m.val_index_sha256 = None;
    let report = replay::qwen(&path, &options, &mut model).unwrap();
    let calls: Vec<_> = model
        .calls
        .iter()
        .map(|(rows, _, flat)| (rows.len(), *flat))
        .collect();
    assert_eq!(
        calls,
        [
            (16, false),
            (16, false),
            (1, false),
            (16, true),
            (16, true),
            (1, true)
        ]
    );
    assert_eq!(report["scores"], report["flat_scores"]);
    assert_eq!(report["token_scores"], report["flat_token_scores"]);
    let expected = [(-1f32).to_le_bytes(), (-0.5f32).to_le_bytes()]
        .concat()
        .repeat(33);
    assert_eq!(report["probability_sha256"], sha256(&expected));
    assert_eq!(
        report["mode_timings"]["trie"]["chunk_ms"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    model.scores = vec![f64::NAN];
    assert!(replay::qwen(&path, &options, &mut model).is_err());
    root["format"] = json!("custom");
    assert!(replay::qwen(&write(&tmp, &root), &options, &mut model).is_err());
}

#[test]
fn incremental_verifier_prefills_the_common_words_per_trie_batch_only() {
    let tmp = TempDir::new();
    let mut texts = (0..16)
        .map(|i| format!("the red car {i}"))
        .collect::<Vec<_>>();
    texts[15] = "the red".into();
    texts.extend(["same word".into(), "different word".into()]);
    let path = write(
        &tmp,
        &json!({"split":"val","val_index_sha256":sha256(b"validation"),
        "format":"sentPeriod","candidates": texts}),
    );
    let opts = ReplayOptions {
        incremental_qwen: true,
        ..ReplayOptions::validation()
    };
    let mut model = Lm::new();
    assert!(replay::qwen(&path, &opts, &mut model).is_err());
    assert!(model.calls.is_empty());
    let cache = model.enable_cache();
    let out = replay::qwen(&path, &opts, &mut model).unwrap();
    let trace = cache.lock().unwrap();
    assert_eq!(
        (trace.sessions, trace.resets, trace.releases, trace.live),
        (1, 2, 2, 0)
    );
    assert_eq!(
        trace.prefills,
        [
            (
                vec!["the".to_owned(), "red".to_owned()],
                Qwen35Format::SentPeriod
            ),
            (vec![], Qwen35Format::SentPeriod)
        ]
    );
    assert_eq!(out["scores"], out["incremental_scores"]);
    assert_eq!(out["token_scores"], out["incremental_token_scores"]);
    assert_eq!(out["incremental_batches"][0]["cache_hit_tokens"], 7);
    assert_eq!(out["incremental_batches"][1]["start"], 16);
    assert_eq!(out["incremental_batches"][1]["count"], 2);
    assert_eq!(out["chunk_ms"].as_array().unwrap().len(), 4);
}

#[test]
fn incremental_verifier_rejects_bad_rows_nonfinite_scores_and_drift_above_tolerance() {
    let tmp = TempDir::new();
    let path = write(
        &tmp,
        &json!({"split":"val","val_index_sha256":sha256(b"validation"),
        "format":"rawLower","candidates":["yes"]}),
    );
    let opts = ReplayOptions {
        incremental_qwen: true,
        ..ReplayOptions::validation()
    };
    for (scores, tokens, reason) in [
        (vec![], None, "Incomplete incremental"),
        (vec![f64::NAN], None, "Invalid incremental"),
        (vec![0.], Some(vec![0.]), "token count"),
        (
            vec![0.],
            Some(vec![-1., f32::INFINITY]),
            "Nonfinite incremental",
        ),
        (vec![0.000011], None, "sentence max_abs=0.000011"),
        (vec![0.], Some(vec![-1., 0.]), "token max_abs=0.500000"),
    ] {
        let mut model = Lm::new();
        let cache = model.enable_cache();
        cache.lock().unwrap().scores = scores;
        cache.lock().unwrap().tokens = tokens;
        let error = replay::qwen(&path, &opts, &mut model)
            .unwrap_err()
            .to_string();
        assert!(error.contains(reason), "{error}");
    }
    let mut model = Lm::new();
    model.enable_cache().lock().unwrap().scores = vec![1e-5];
    let out = replay::qwen(&path, &opts, &mut model).unwrap();
    assert_eq!(out["incremental_sentence_max_abs"], 1e-5);
}

fn studio_library(tmp: &TempDir) -> Value {
    let mut payload = vec![0; 8 * 1024];
    payload.extend(half::f16::ONE.to_le_bytes().repeat(216 * 512));
    let root = json!({"schema_version":1,"participant":"T15","split":"val","val_index_sha256":sha256(b"validation"),
        "dtype":"<f2","channels":512,"chunk_bins":16,"bin_ms":20,"file":"conversation_pack.bin","sha256":sha256(&payload),
        "clips":[{"id":"old","day":3,"kind":"silence","normalization":"released_t15","offset_bins":0,"bins":8,
            "segments":[{"trial":1,"start_bin":0,"bins":8}],"words":[]},
            {"id":"new","day":8,"kind":"speech","normalization":"released_t15","offset_bins":8,"bins":216,
            "segments":[{"trial":2,"start_bin":0,"bins":216}],"words":[{"start_bin":1,"end_bin":210,"text":"yes"}]}],
        "sequences":[{"id":"paired","beam":3,"blocks":[{"clip":"old"},{"clip":"new"}]}]});
    std::fs::write(tmp.0.join("conversation_pack.bin"), payload).unwrap();
    root
}
#[test]
fn paired_live_replay_filters_widths_and_counts_only_changed_arrivals() {
    let tmp = TempDir::new();
    let mut root = studio_library(&tmp);
    let mut greedy = root["sequences"][0].clone();
    greedy["id"] = json!("greedy");
    greedy["beam"] = json!(1);
    root["sequences"].as_array_mut().unwrap().push(greedy);
    let (mut model, state) = Scripted::new(2048);
    model.m.in_channels = 512;
    state.lock().unwrap().live_paths = [0, 1]
        .map(|id| LiveBeamCandidate {
            acoustic_tail_sum: -f64::from(id),
            hypothesis: DecodeOutput {
                token_ids: vec![id],
                token_logprobs: vec![-0.1],
                stop: Some(StopReason::Eos),
                ..Default::default()
            },
        })
        .to_vec();
    let mut engine = StreamingSession::with_backends(
        StreamingBackend::Extended(Box::new(model)),
        None,
        tokenizer(),
        RuntimeConfig::default(),
    )
    .unwrap();
    let mut lm = Lm::new();
    let trace = lm.enable_cache();
    let mut options = ReplayOptions {
        paired: true,
        modes: "beam3".into(),
        incremental_qwen: true,
        live_qwen: Some(LiveRescoreConfig {
            lambda: 0.,
            hysteresis_delta: 0.2,
            word_boundary_only: true,
            ..Default::default()
        }),
        ..ReplayOptions::validation()
    };
    let path = write(&tmp, &root);
    assert!(replay::studio(&path, &options, &mut engine, None).is_err());
    let out = replay::studio(&path, &options, &mut engine, Some(&mut lm)).unwrap();
    assert_eq!(out["paired_arrivals"], 14);
    assert_eq!(out["paired_mismatches"], 0);
    assert_eq!(out["sequences"].as_array().unwrap().len(), 1);
    assert_eq!(out["live_qwen_word_boundary"], true);
    assert_eq!(out["live_qwen_hysteresis"], 0.2);
    assert_eq!(out["live_qwen_lambda"], 0.);
    let arrivals = &out["sequences"][0]["arrivals"];
    assert_eq!(arrivals[0]["advanced_tokens"], 5);
    assert!(arrivals[1].get("advanced_tokens").is_none());
    assert_eq!(arrivals[12]["rescore"]["cache_hit_tokens"], 5);
    assert!(!state.lock().unwrap().capture);
    assert_eq!(trace.lock().unwrap().sessions, 1);
    options.live_qwen.as_mut().unwrap().lambda = 1.;
    let changed = replay::studio(&path, &options, &mut engine, Some(&mut lm)).unwrap();
    assert_eq!(changed["paired_mismatches"], 14);
    assert_eq!(changed["sequences"][0]["arrivals"][0]["text"], "no");
    trace.lock().unwrap().score_error = Some(BciError::LanguageModel("bad logits".into()));
    let fallback = replay::studio(&path, &options, &mut engine, Some(&mut lm)).unwrap();
    assert_eq!(fallback["paired_mismatches"], 0);
    assert_eq!(
        fallback["sequences"][0]["arrivals"][0]["live_qwen_error"],
        "bad logits"
    );
    root["sequences"].as_array_mut().unwrap().remove(0);
    let path = write(&tmp, &root);
    let error = replay::studio(&path, &options, &mut engine, Some(&mut lm)).unwrap_err();
    assert!(error.to_string().contains("No Beam-3"));
    options.modes = "greedy".into();
    assert!(replay::studio(&path, &options, &mut engine, Some(&mut lm)).is_err());
    options.live_qwen = None;
    let off = replay::studio(&path, &options, &mut engine, Some(&mut lm)).unwrap();
    assert_eq!(off["paired_mismatches"], 0);
    assert!(off.get("live_qwen").is_none());
}

#[test]
fn soak_uses_one_pacer_and_completes_the_requested_duration() {
    let tmp = TempDir::new();
    let path = write(&tmp, &studio_library(&tmp));
    let (mut model, _) = Scripted::new(2048);
    model.m.in_channels = 512;
    let mut engine = StreamingSession::with_backends(
        StreamingBackend::Extended(Box::new(model)),
        None,
        tokenizer(),
        RuntimeConfig::default(),
    )
    .unwrap();
    let mut opts = ReplayOptions::validation();
    assert!(replay::studio_soak(&path, &opts, &mut engine, 1).is_err());
    opts.paced = true;
    let report = replay::studio_soak(&path, &opts, &mut engine, 1).unwrap();
    assert_eq!(report["soak"]["effective_bins"], 80);
    assert_eq!(report["chunk_ms"].as_array().unwrap().len(), 5);
    assert_eq!(report["backlog_completion_ms"].as_array().unwrap().len(), 5);
    assert!(report["soak_elapsed_ms"].as_f64().unwrap() >= 1280.);
}

#[test]
fn studio_paired_sequences_keep_packet_across_days_and_verify_sha() {
    let tmp = TempDir::new();
    let mut root = studio_library(&tmp);
    let (mut model, state) = Scripted::new(2048);
    model.m.in_channels = 512;
    state.lock().unwrap().eos = true;
    let mut engine = StreamingSession::with_backends(
        StreamingBackend::Extended(Box::new(model)),
        None,
        tokenizer(),
        RuntimeConfig::default(),
    )
    .unwrap();
    let mut options = ReplayOptions {
        paired: true,
        ..ReplayOptions::validation()
    };
    let mut lm = Lm::new();
    let report = replay::studio(&write(&tmp, &root), &options, &mut engine, Some(&mut lm)).unwrap();
    assert_eq!(report["paired_arrivals"], 14);
    assert_eq!(report["paired_mismatches"], 0);
    assert_eq!(report["sequences"][0]["effective_bins"], 224);
    assert_eq!(report["sequences"][0]["arrivals"][0]["woke"], true);
    assert_eq!(report["sequences"][0]["arrivals"][12]["endpoint"], "eos");
    assert_eq!(
        report["sequences"][0]["arrivals"][12]["rescore"]["winning_text"],
        "no"
    );
    assert_eq!(lm.calls.len(), 1);
    options.paired = false;
    let clips = replay::studio(&write(&tmp, &root), &options, &mut engine, None).unwrap();
    assert_eq!(clips["clips"].as_array().unwrap().len(), 2);
    let before = state.lock().unwrap().resets;
    root["sha256"] = json!(sha256(b"wrong"));
    assert!(
        replay::studio(&write(&tmp, &root), &options, &mut engine, None)
            .unwrap_err()
            .to_string()
            .contains("SHA-256")
    );
    assert_eq!(state.lock().unwrap().resets, before);
    root = studio_library(&tmp);
    root["clips"][1]["day"] = json!(33);
    assert!(replay::studio(&write(&tmp, &root), &options, &mut engine, None).is_err());
    options.allow_unseen_days = true;
    assert!(replay::studio(&write(&tmp, &root), &options, &mut engine, None).is_ok());
    root["clips"][1]["day"] = json!(-1);
    assert!(replay::studio(&write(&tmp, &root), &options, &mut engine, None).is_err());
}

#[test]
fn prediction_json_distinguishes_visible_draft_and_endpoint() {
    let output = ConversationPrediction {
        words: vec!["yes".into()],
        awake: true,
        ..Default::default()
    };
    let row = replay::prediction_json(&output);
    assert_eq!(row["text"], "yes");
    assert_eq!(row["endpoint"], false);
    assert!(row["endpoint_reason"].is_null() && row["rescore"].is_null());
    let output = ConversationPrediction {
        awake: false,
        endpoint: Endpoint::Quiet,
        ..output
    };
    let row = replay::prediction_json(&output);
    assert_eq!(row["endpoint_reason"], "quiet");
    assert_eq!(row["endpoint"], true);
}

/// The fixture places synthetic activity on channel zero, including activity
/// that must be trimmed from three silence donors. Exercise both the raw FP16
/// frame reader and its edited timeline independently of the FP32 gate oracle.
#[test]
fn independent_studio_binary_and_timeline() {
    let Some(dir) = std::env::var_os("BCI_CORE_FIXTURES") else {
        return;
    };
    let dir = PathBuf::from(dir).join("studio");
    let pack = load_sirloin_pack(&PackSource::from_dir(dir.join("pack"))).unwrap();
    let expected = replay::read_corpus(
        &dir.join("golden.json"),
        Some(&pack.manifest.val_index_sha256),
    )
    .unwrap();
    let (mut model, _) = Scripted::new(pack.manifest.neural_capacity);
    model.m.in_channels = pack.manifest.in_channels;
    model.m.val_index_sha256 = pack.manifest.val_index_sha256;
    model.m.day_affines = pack.manifest.day_affines;
    let mut engine = StreamingSession::with_backends(
        StreamingBackend::Extended(Box::new(model)),
        None,
        tokenizer(),
        RuntimeConfig::default(),
    )
    .unwrap();
    for paired in [false, true] {
        let options = ReplayOptions {
            paired,
            ..ReplayOptions::validation()
        };
        let actual = replay::studio(
            &dir.join("conversation_pack.json"),
            &options,
            &mut engine,
            None,
        )
        .unwrap();
        let clips = actual[if paired { "sequences" } else { "clips" }]
            .as_array()
            .unwrap();
        let reference = expected["clips"].as_array().unwrap();
        assert_eq!(clips.len(), reference.len());
        let mut total = 0;
        for (a, b) in clips.iter().zip(reference) {
            for key in [
                "id",
                "effective_bins",
                "wakes",
                "rollovers",
                "live_text",
                "rescored_text",
            ] {
                assert_eq!(a[key], b[key], "clip {}, field {key}", b["id"]);
            }
            assert_eq!(
                a["arrivals"].as_array().unwrap().len(),
                b["arrivals"].as_array().unwrap().len()
            );
            total += a["arrivals"].as_array().unwrap().len();
        }
        if paired {
            assert_eq!(actual["paired_mismatches"], 0);
            assert_eq!(actual["paired_arrivals"], total);
        }
        eprintln!("Verified {total} binary Studio arrivals, paired={paired}");
    }
}

/// Replay the exporters' validation files with deterministic network doubles.
/// This checks file formats, indices, perturbations and timing aggregation,
/// independently of the neural kernels in each target-specific crate.
#[test]
fn independent_speech_corpora() {
    let Some(dir) = std::env::var_os("BCI_CORE_FIXTURES") else {
        return;
    };
    let root = PathBuf::from(dir);
    // Both the compact and full-geometry suites describe their case paths
    // in this index. Cache layouts and variant numbers differ between them.
    let fixtures = replay::read_corpus(&root.join("fixtures.json"), None).unwrap();
    let case = |family: &str, pattern: &str| {
        fixtures["cases"]
            .as_array()
            .unwrap()
            .iter()
            .rfind(|row| {
                row["pipeline"] == family && row["name"].as_str().unwrap().contains(pattern)
            })
            .unwrap()
    };
    let live = case("sirloin", "-t12-");
    let pack = load_sirloin_pack(&PackSource::from_dir(
        root.join(live["pack"].as_str().unwrap()),
    ))
    .unwrap();
    let (mut model, _) = Scripted::new(pack.manifest.neural_capacity);
    model.m.in_channels = pack.manifest.in_channels;
    model.m.vocab_size = pack.manifest.vocab_size;
    model.m.val_index_sha256 = pack.manifest.val_index_sha256;
    model.m.day_affines = pack.manifest.day_affines;
    let mut engine = StreamingSession::with_backends(
        StreamingBackend::Extended(Box::new(model)),
        None,
        tokenizer(),
        RuntimeConfig::default(),
    )
    .unwrap();
    let probe = TempDir::new();
    let mut options = ReplayOptions {
        modes: "greedy,beam3,pass2".into(),
        probes: Some(probe.0.clone()),
        ..ReplayOptions::validation()
    };
    let python = replay::read_corpus(
        &root.join(live["golden"].as_str().unwrap()),
        Some(&engine.manifest().val_index_sha256),
    )
    .unwrap();
    let report = replay::speech(
        &root.join(live["corpus"].as_str().unwrap()),
        &options,
        &mut engine,
        None,
    )
    .unwrap();
    for k in ["id", "max_future_delta", "future_boundaries"] {
        assert_eq!(report["trials"][0][k], python["trials"][0][k]);
    }
    let bins = report["trials"][0]["num_bins"].as_u64().unwrap();
    assert_eq!(
        report["trials"][0]["pass2"]["revision_bins"],
        bins.min(u64::from(pack.manifest.pass2_max_bins))
    );
    assert_eq!(
        report["chunk_ms"].as_array().unwrap().len() as u64,
        bins.div_ceil(16)
    );
    assert_eq!(
        std::fs::metadata(probe.0.join("trial_0_ctc_blank_winner.bin"))
            .unwrap()
            .len(),
        bins
    );
    eprintln!(
        "Verified exported T12 replay with {} future cuts",
        report["trials"][0]["future_boundaries"]
    );
    options.modes = "greedy,beam3,beam8,beam16".into();
    options.probes = None;
    let entry = case("fettuccine", "-t15-affine");
    let (mut offline, state) = Offline::new(None);
    offline.m = load_fettuccine_pack(&PackSource::from_dir(
        root.join(entry["pack"].as_str().unwrap()),
    ))
    .unwrap()
    .manifest;
    let path = root.join(entry["corpus"].as_str().unwrap());
    let corpus = replay::read_corpus(&path, Some(&offline.m.val_index_sha256)).unwrap();
    let report = replay::offline(
        &path,
        &options,
        &mut FettuccineSession::new(Box::new(offline)),
    )
    .unwrap();
    let count = corpus["trials"].as_array().unwrap().len();
    assert_eq!(report["trials"].as_array().unwrap().len(), count);
    assert_eq!(state.lock().unwrap().calls, 4 * count);
    eprintln!("Verified {count} exported T15 offline trials at beams 1, 3, 8 and 16");
}

/// The last CTC tap belongs to the closed encoder even when the packet
/// triggers an immediate replay on a different live backend.
#[test]
fn native_ctc_getter_tracks_the_original_encoder_on_wake() {
    let tmp = TempDir::new();
    let (live, live_state) = Scripted::new(128);
    let (idle, idle_state) = Scripted::new(128);
    let mut engine = StreamingSession::with_backends(
        StreamingBackend::with_ctc_probe(live, Scripted::blank_rows),
        Some(StreamingBackend::with_ctc_probe(idle, |m| {
            // A multiclass head can choose blank with less than half the
            // total mass. Make these rows distinct from the live head.
            &[1; 16][..m.blank_rows().len()]
        })),
        tokenizer(),
        RuntimeConfig {
            wake_mode: WakeMode::Gated,
            ..Default::default()
        },
    )
    .unwrap()
    .with_day_affines([vec![8.; 129], vec![3.; 129]].concat())
    .unwrap();
    let mut trial = row(32);
    trial["spikes"] = json!(vec![0.6; 32]);
    let opts = ReplayOptions {
        probes: Some(tmp.0.join("out")),
        ..ReplayOptions::validation()
    };
    replay::speech(&write(&tmp, &corpus(vec![trial])), &opts, &mut engine, None).unwrap();
    let winners = std::fs::read(tmp.0.join("out/trial_0_ctc_blank_winner.bin")).unwrap();
    assert_eq!(winners, [vec![1; 16], vec![0; 16]].concat());
    assert_eq!(idle_state.lock().unwrap().packets.len(), 1);
    assert_eq!(live_state.lock().unwrap().packets.len(), 2);
    engine.reset(3).unwrap();
    engine.bind_recording_day(8).unwrap();
    assert_eq!(live_state.lock().unwrap().day_override, [8.; 129]);
}

#[test]
fn timing_series_rejects_scalar_or_array_report_targets() {
    let mut timings = ReplayTimings::default();
    timings.mode("greedy").record(0., 25., Some(0.), 0.);
    for mut target in [
        json!(true),
        json!([]),
        json!({"mode_timings":"bad"}),
        json!({"mode_timings":{"greedy":[]}}),
    ] {
        assert!(matches!(
            timings.write(&mut target),
            Err(BciError::InvalidArgument(_))
        ));
    }
    let mut report = serde_json::Value::Null;
    timings.write(&mut report).unwrap();
    assert_eq!(report["mode_timings"]["greedy"]["chunk_ms"], json!([25.]));
}

#[test]
fn report_preflight_preserves_previous_results_and_records_runtime_settings() {
    let tmp = TempDir::new();
    let output = tmp.0.join("audit/report.json");
    let config = RuntimeConfig {
        fast_int8: true,
        force_virtual_subgroup16: true,
        ..RuntimeConfig::default()
    };
    assert!(ReportWriter::open(&tmp.0).is_err());
    assert!(ReportWriter::open("/dev/null").is_err());
    let previous = json!({"split":"val","long_field":"x".repeat(4096)});
    replay::write_report(&output, &previous).unwrap();
    let contents = || std::fs::read_to_string(&output).unwrap();
    let saved = contents();
    drop(ReportWriter::open(&output).unwrap());
    assert_eq!(contents(), saved);
    for (value, count) in [(json!({}), 0), (json!({}), 5), (json!(false), 2)] {
        assert!(ReportWriter::open(&output)
            .unwrap()
            .write_with_runtime(value, &config, count)
            .is_err());
        assert_eq!(contents(), saved);
    }
    ReportWriter::open(&output)
        .unwrap()
        .write_with_runtime(json!({"split":"val"}), &config, 3)
        .unwrap();
    let data = contents();
    assert!(data.ends_with('\n') && data.lines().count() == 1);
    assert_eq!(
        serde_json::from_str::<Value>(&data).unwrap(),
        json!({
            "split":"val", "threads":3, "fast_int8":true, "force_virtual_subgroup16":true
        })
    );
}

#[test]
fn pass2_union_pools_aliases_before_blending_and_only_forces_missing_texts() {
    let tmp = TempDir::new();
    for reuse_frontend in [false, true] {
        let (mut engine, state) = session(
            256,
            RuntimeConfig {
                reuse_frontend,
                ..Default::default()
            },
        );
        {
            let mut s = state.lock().unwrap();
            s.candidates = vec![path(0, -0.1, "A"), path(1, -2., "B"), path(2, -1.7, " B!")];
            s.revision_candidates = vec![path(3, -2., "b"), path(4, -0.1, "c")];
            s.live_scores = vec![-5.];
            s.revision_scores = vec![-5.];
        }
        let mut lm = Lm::new();
        lm.scores = vec![0.];
        let mut root = corpus(vec![row(32)]);
        root["flush_bins"] = json!(16);
        let path = write(&tmp, &root);
        for (weight, expected) in [(0., "a"), (0.5, "b"), (1., "c")] {
            let options = ReplayOptions {
                modes: "greedy,turn_rescore".into(),
                turn_extras: TurnRescoreExtras {
                    pass2_union_beam: 16,
                    pass2_weight: weight,
                    ..Default::default()
                },
                ..ReplayOptions::validation()
            };
            let report = replay::speech(&path, &options, &mut engine, Some(&mut lm)).unwrap();
            let score = &report["trials"][0]["turn_rescore"];
            assert_eq!(score["whisper_top1"], "a");
            assert_eq!(score["winning_text"], expected);
            assert_eq!(score["pass2_union_candidates"], 3);
            assert_eq!(report["pass2_union_candidates"], 3);
            assert!(score["pass2_ms"].is_number());
            assert_eq!(lm.calls.last().unwrap().0, ["a", "b", "c"]);
            let s = state.lock().unwrap();
            assert_eq!(s.forced_live, [vec![4]]);
            assert_eq!(s.forced_revision, [vec![0]]);
            assert_eq!(s.paths, [vec![0], vec![2], vec![4]]);
            let input = if reuse_frontend { vec![] } else { vec![0.; 32] };
            assert_eq!(s.pass2_search.last(), Some(&(input, 32, 3, 16)));
        }
    }
}

#[test]
fn cued_history_is_day_scoped_and_user_spelling_only_changes_lm_inputs() {
    let tmp = TempDir::new();
    let (mut engine, state) = session(128, RuntimeConfig::default());
    state.lock().unwrap().candidates = vec![
        path(0, -0.1, "dr patel wants tylenol 250"),
        path(1, -1., "dr patel wants tylenol 500"),
    ];
    let mut lm = Lm::new();
    let trace = lm.enable_cache();
    let rows = [3, 3, 3, 8]
        .iter()
        .enumerate()
        .map(|(id, day)| {
            let mut entry = row(16);
            entry["id"] = json!(id);
            entry["day"] = json!(day);
            entry["reference"] = json!("never feed the reference to the lm");
            entry
        })
        .collect();
    let options = ReplayOptions {
        modes: "greedy,turn_rescore".into(),
        turn_extras: TurnRescoreExtras {
            truecase_and_question: true,
            cross_turn_context_turns: 2,
            user_lexicon: vec!["Dr. Patel".into(), "Tylenol".into()],
            ..Default::default()
        },
        preserve_digits: true,
        allow_unseen_days: true,
        ..ReplayOptions::validation()
    };
    let report = replay::speech(
        &write(&tmp, &corpus(rows)),
        &options,
        &mut engine,
        Some(&mut lm),
    )
    .unwrap();
    assert!(lm.calls.is_empty());
    let t = trace.lock().unwrap();
    assert_eq!(
        t.texts,
        ["Dr. Patel wants Tylenol 250", "Dr. Patel wants Tylenol 500"]
    );
    assert_eq!(
        t.prior[2].0,
        ["Dr. Patel wants Tylenol 500", "Dr. Patel wants Tylenol 500"]
    );
    for (i, n) in [0, 1, 2, 0].into_iter().enumerate() {
        let score = &report["trials"][i]["turn_rescore"];
        assert_eq!(score["winning_text"], "dr patel wants tylenol 500");
        assert_eq!(score["question_scoring"], true);
        assert_eq!(score["cross_turn_context_turns"], n);
        assert_eq!(t.prior[i].0.len(), n);
    }
}

#[test]
fn union_accepts_revision_only_text_and_rejects_missing_or_invalid_teacher_scores() {
    let tmp = TempDir::new();
    let (mut engine, state) = session(128, RuntimeConfig::default());
    {
        let mut s = state.lock().unwrap();
        // An acoustic path consisting of punctuation vanishes in WER space.
        s.candidates = vec![path(0, -0.1, "...")];
        s.revision_candidates = vec![path(1, -0.2, "Yes!")];
    }
    let mut lm = Lm::new();
    lm.scores = vec![0.];
    let input = write(&tmp, &corpus(vec![row(32)]));
    let options = ReplayOptions {
        modes: "greedy,turn_rescore".into(),
        turn_extras: TurnRescoreExtras {
            pass2_union_beam: 8,
            ..Default::default()
        },
        ..ReplayOptions::validation()
    };
    for invalid in [vec![], vec![f64::NAN], vec![0., -3.]] {
        state.lock().unwrap().live_scores = invalid;
        let error = replay::speech(&input, &options, &mut engine, Some(&mut lm)).unwrap_err();
        assert!(error.to_string().contains("teacher scores"));
        assert!(lm.calls.is_empty());
    }
    state.lock().unwrap().live_scores = vec![-1.];
    let report = replay::speech(&input, &options, &mut engine, Some(&mut lm)).unwrap();
    let score = &report["trials"][0]["turn_rescore"];
    assert_eq!(score["whisper_top1"], "");
    assert_eq!(score["winning_text"], "yes");
    assert_eq!(score["pass2_union_candidates"], 1);
    assert_eq!(state.lock().unwrap().forced_live, [vec![1]]);
}

#[test]
fn overlength_revision_falls_back_to_causal_search_without_truncating_the_cue() {
    let tmp = TempDir::new();
    let (mut engine, state) = session(64, RuntimeConfig::default());
    state.lock().unwrap().candidates = vec![path(0, -0.1, "yes")];
    let mut lm = Lm::new();
    let input = write(&tmp, &corpus(vec![row(80)]));
    let options = ReplayOptions {
        modes: "greedy,turn_rescore".into(),
        turn_extras: TurnRescoreExtras {
            pass2_union_beam: 8,
            ..Default::default()
        },
        ..ReplayOptions::validation()
    };
    let report = replay::speech(&input, &options, &mut engine, Some(&mut lm)).unwrap();
    let score = &report["trials"][0]["turn_rescore"];
    assert_eq!(score["winning_text"], "yes");
    assert_eq!(score["pass2_skipped"], true);
    assert_eq!(report["pass2_union_candidates"], 0);
    assert!(state.lock().unwrap().pass2_search.is_empty());
}
