//! Exercise real CPU models through raw public ABI calls, including ownership
//! on failure. Every pack is generated locally and restricted to validation.
#[path = "support/golden.rs"]
mod golden;
mod support;

use bci_ffi::*;
use serde_json::Value;
use std::ffi::{c_char, CStr, CString};
use std::fs::{self, File};
use std::mem::{align_of, offset_of, size_of};
use std::os::fd::AsRawFd;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use support::{cpath, qwen, speech, Pack, CHANNELS};

struct Error([c_char; 512]);
impl Error {
    fn new() -> Self {
        Self([1; 512])
    }
    fn ptr(&mut self) -> *mut c_char {
        self.0.as_mut_ptr()
    }
    fn len(&self) -> usize {
        self.0.len()
    }
    fn text(&self) -> &str {
        let bytes = self.0.as_slice();
        assert!(bytes.contains(&0));
        unsafe { CStr::from_ptr(bytes.as_ptr()) }.to_str().unwrap()
    }
    fn json(&self, raw: *mut c_char) -> Value {
        assert!(!raw.is_null(), "{}", self.text());
        let bytes = unsafe { CStr::from_ptr(raw) }.to_bytes().to_vec();
        unsafe { bci_free_string(raw) };
        assert_eq!(self.text(), "");
        assert_eq!(bci_last_error_code(), BCI_OK);
        serde_json::from_slice(&bytes).unwrap()
    }
}

struct Studio(*mut bci_studio_handle_t);
impl Studio {
    fn open(dir: &Pack, options: Option<&bci_studio_options_t>) -> Self {
        Self::open_path(&dir.path(), options)
    }
    fn open_path(dir: &CStr, options: Option<&bci_studio_options_t>) -> Self {
        let mut err = Error::new();
        let h = unsafe {
            bci_studio_open(
                dir.as_ptr(),
                null(),
                0,
                null(),
                null(),
                0,
                options.map_or(null(), |o| o),
                err.ptr(),
                err.len(),
            )
        };
        assert!(!h.is_null(), "{}", err.text());
        assert_eq!(err.text(), "");
        Self(h)
    }
    fn step(&self, spikes: &[f32], day: i32, start: Option<u32>, err: &mut Error) -> *mut c_char {
        assert_eq!(spikes.len() % CHANNELS, 0);
        let bins = (spikes.len() / CHANNELS) as u32;
        unsafe {
            match start {
                None => bci_studio_step_json(
                    self.0,
                    spikes.as_ptr(),
                    bins,
                    128,
                    day,
                    0,
                    err.ptr(),
                    err.len(),
                ),
                Some(start) => bci_studio_step_mixed_json(
                    self.0,
                    spikes.as_ptr(),
                    bins,
                    128,
                    day,
                    start,
                    1,
                    err.ptr(),
                    err.len(),
                ),
            }
        }
    }
    fn run(&self, path: &CStr, paced: bool, modes: &CStr, err: &mut Error) -> *mut c_char {
        unsafe {
            bci_studio_run_benchmark_json(
                self.0,
                path.as_ptr(),
                i32::from(paced),
                modes.as_ptr(),
                err.ptr(),
                err.len(),
            )
        }
    }
}
impl Drop for Studio {
    fn drop(&mut self) {
        unsafe { bci_studio_close(self.0) }
    }
}

struct Offline(*mut bci_fettuccine_handle_t);
impl Drop for Offline {
    fn drop(&mut self) {
        unsafe { bci_fettuccine_close(self.0) }
    }
}

#[test]
fn layout_and_capability_payload() {
    assert_eq!(BCI_C_API_EXTENSIONS_VERSION, 3);
    assert_eq!(size_of::<bci_error_code_t>(), 4);
    assert_eq!(offset_of!(bci_fd_entry_t, fd), size_of::<usize>());
    assert_eq!(size_of::<bci_fd_entry_t>(), size_of::<usize>() * 2);
    assert_eq!(align_of::<bci_studio_options_t>(), align_of::<usize>());
    assert_eq!(offset_of!(bci_studio_options_t, ctc_threshold), 20);
    assert_eq!(offset_of!(bci_studio_options_t, enable_coopmat), 32);
    let cache_offset = 36usize.next_multiple_of(align_of::<usize>());
    assert_eq!(
        offset_of!(bci_studio_options_t, pipeline_cache_path),
        cache_offset
    );
    assert_eq!(
        size_of::<bci_studio_options_t>(),
        cache_offset + size_of::<usize>()
    );
    let caps = Error([0; 512]).json(bci_probe_capabilities_json());
    assert!(caps["cpu"]["device_name"].is_string());
    assert!(caps["cpu"]["has_dotprod"].is_boolean());
    assert!(caps["cpu"]["has_neon"].is_boolean());
    assert_eq!(caps["vulkan_available"], caps["vulkan"].is_object());
    if caps["vulkan"] == false {
        assert!(caps["vulkan_error"].is_string());
    } else {
        assert!(caps["vulkan"]["has_fp16"].is_boolean());
    }
    unsafe {
        bci_free_string(null_mut());
        bci_fettuccine_close(null_mut());
        bci_studio_close(null_mut());
    }
}

#[test]
fn null_handles_tls_and_output_capacity() {
    let mut err = Error::new();
    unsafe {
        assert_eq!(bci_studio_reset_ex(null_mut(), 0, err.ptr(), 0), -1);
        assert_eq!(err.0[0], 1);
        assert_eq!(bci_studio_reset_ex(null_mut(), 0, err.ptr(), 1), -1);
        assert_eq!(err.0[..2], [0, 1]);
        assert_eq!(bci_studio_cancel_benchmark(null_mut()), -1);
        assert_eq!(bci_last_error_code(), BCI_ERROR_INVALID_ARGUMENT);
        std::thread::spawn(|| {
            assert_eq!(bci_last_error_code(), BCI_OK);
            let h = bci_fettuccine_open(
                c"/does-not-exist/bci-test".as_ptr(),
                null(),
                0,
                0,
                null(),
                null_mut(),
                0,
            );
            assert!(h.is_null());
            assert_eq!(bci_last_error_code(), BCI_ERROR_IO);
        })
        .join()
        .unwrap();
        assert_eq!(bci_last_error_code(), BCI_ERROR_INVALID_ARGUMENT);
        assert_eq!(bci_cpu_refresh_affinity(err.ptr(), err.len()), 0);
        assert_eq!(err.text(), "");
        assert_eq!(bci_last_error_code(), BCI_OK);
    }
}

#[test]
fn zero_options_validate_before_state_changes_and_recover_from_partial() {
    let pack = speech(true);
    let mut err = Error::new();
    let h = Studio::open(&pack, Some(&bci_studio_options_t::default()));
    let mut spikes = [0.; 16 * CHANNELS];
    unsafe {
        assert_eq!(bci_studio_reset_ex(h.0, 3, err.ptr(), err.len()), 0);
        assert_eq!(bci_studio_reset(h.0, -2), -1);
        assert_eq!(bci_studio_reset(h.0, 41), -1);
        assert_eq!(bci_studio_set_fast_int8(h.0, 1, err.ptr(), err.len()), 0);
        assert_eq!(bci_studio_set_fast_int8(h.0, 2, err.ptr(), err.len()), -1);
        assert_eq!(bci_studio_set_fast_int8(h.0, 0, err.ptr(), err.len()), 0);
        assert_eq!(
            bci_studio_set_qwen_cache_path(h.0, null(), err.ptr(), err.len()),
            0
        );
        assert!(
            bci_studio_step_json(h.0, spikes.as_ptr(), 16, 256, 3, 0, err.ptr(), err.len())
                .is_null()
        );
        assert!(
            bci_studio_step_json(h.0, spikes.as_ptr(), 17, 128, 3, 0, err.ptr(), err.len())
                .is_null()
        );
    }
    assert!(h.step(&spikes, 3, Some(16), &mut err).is_null());
    for v in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        65504.,
        -65504.,
        70000.,
    ] {
        *spikes.last_mut().unwrap() = v;
        assert!(h.step(&spikes, 3, None, &mut err).is_null());
        assert_eq!(bci_last_error_code(), BCI_ERROR_INVALID_ARGUMENT);
        assert!(!err.text().is_empty());
    }
    *spikes.last_mut().unwrap() = 0.;
    // A single nonblank observation still scores zero. Threshold zero would
    // incorrectly wake this otherwise idle packet.
    let raw = h.step(&spikes, 3, Some(15), &mut err);
    let result = err.json(raw);
    assert_eq!(result["score"], 0.0);
    assert_eq!(result["is_eof"], true);
    assert_eq!(result["awake"], false);
    assert_eq!(result["endpoint"], false);
    assert_eq!(result["endpoint_reason"], Value::Null);
    assert!(result.get("thermal_headroom").is_some());
    let raw = h.step(&spikes, 3, None, &mut err);
    let result = err.json(raw);
    assert_eq!(result["is_eof"], false);
    assert!(result["score"].as_f64().unwrap() > 0.35);
    assert_eq!(result["woke"], true);

    unsafe {
        assert_eq!(bci_studio_reset(h.0, -1), 0);
    }
    let raw = h.step(&spikes[..CHANNELS], -1, Some(0), &mut err);
    assert_eq!(err.json(raw)["awake"], false);
    assert!(h.step(&spikes, -1, Some(0), &mut err).is_null());
    assert!(h.step(&spikes, -1, Some(0), &mut err).is_null());
    assert_eq!(bci_last_error_code(), BCI_ERROR_RESET_REQUIRED);
    assert!(err.text().contains("Reset"));
    unsafe { assert_eq!(bci_studio_reset(h.0, 8), 0) };
    let raw = h.step(&spikes, 8, None, &mut err);
    assert!(err.json(raw)["words"].is_array());
}

#[test]
fn legacy_mask_inference_and_explicit_zero_are_distinct() {
    let pack = speech(true);
    let h = Studio::open(&pack, None);
    let mut err = Error::new();
    let mut dropped = [0.; CHANNELS * 16];
    dropped[..15 * CHANNELS].fill(-100.);
    for (start, fires) in [(None, false), (Some(0), true), (Some(15), false)] {
        unsafe { assert_eq!(bci_studio_reset(h.0, 3), 0) };
        let raw = h.step(&dropped, 8, start, &mut err);
        assert_eq!(err.json(raw)["fired"], fires);
    }
    unsafe { assert_eq!(bci_studio_reset(h.0, 3), 0) };
    let raw = h.step(&dropped, 3, None, &mut err);
    assert_eq!(err.json(raw)["fired"], true);
}

#[test]
fn invalid_options_and_unmatched_pack_sources_are_rejected() {
    let mut err = Error::new();
    let mut invalid = vec![];
    for threshold in [f32::NAN, f32::INFINITY, -0.1, 1.01] {
        invalid.push(bci_studio_options_t {
            ctc_threshold: threshold,
            ..Default::default()
        });
    }
    invalid.extend([
        bci_studio_options_t {
            backend: 2,
            ..Default::default()
        },
        bci_studio_options_t {
            closed_gate_backend: u32::MAX,
            ..Default::default()
        },
        bci_studio_options_t {
            beam: 2,
            ..Default::default()
        },
        bci_studio_options_t {
            decode_policy: 3,
            ..Default::default()
        },
    ]);
    for options in invalid {
        let h = unsafe {
            bci_studio_open(
                c"/missing".as_ptr(),
                null(),
                0,
                null(),
                null(),
                0,
                &options,
                err.ptr(),
                err.len(),
            )
        };
        assert!(h.is_null());
        assert_eq!(bci_last_error_code(), BCI_ERROR_INVALID_ARGUMENT);
        assert!(!err.text().is_empty());
    }
    let h = unsafe { bci_fettuccine_open(null(), null(), 2, 0, null(), err.ptr(), err.len()) };
    assert!(h.is_null());
    assert!(err.text().contains("named FD array"));
}

#[test]
fn benchmark_cancel_is_concurrent_and_limited_to_one_run() {
    let pack = speech(true);
    let h = Studio::open(&pack, None);
    let path = pack.corpus(48);
    let mut err = Error::new();
    let done = AtomicBool::new(false);
    let addr = h.0 as usize;
    std::thread::scope(|scope| {
        scope.spawn(|| {
            while !done.load(Ordering::Relaxed) {
                // Scoped thread is joined before the handle is closed.
                unsafe { assert_eq!(bci_studio_cancel_benchmark(addr as *mut _), 0) };
                std::thread::sleep(Duration::from_millis(1));
            }
        });
        let stopped = h.run(&path, true, c"greedy,beam3", &mut err);
        done.store(true, Ordering::Relaxed);
        unsafe { bci_free_string(stopped) };
        assert!(stopped.is_null(), "{}", err.text());
        assert_eq!(bci_last_error_code(), BCI_ERROR_CANCELLED);
    });
    unsafe { assert_eq!(bci_studio_cancel_benchmark(h.0), 0) };
    let raw = h.run(&path, false, c"", &mut err);
    let report = err.json(raw);
    assert_eq!(report["chunk_ms"].as_array().unwrap().len(), 3);
    assert_eq!(report["split"], "val");
    assert_eq!(report["modes"], "greedy");
    assert_eq!(report["policy"], "confla3");
    assert!(h.run(&path, false, c"beam3,beam3", &mut err).is_null());
    assert_eq!(bci_last_error_code(), BCI_ERROR_INVALID_ARGUMENT);
    // This synthetic, unbound input must fail before any trial scoring.
    pack.put(
        "corpus.json",
        br#"{"split":"unbound","val_index_sha256":"invalid","trials":[]}"#,
    );
    assert!(h.run(&path, false, c"greedy", &mut err).is_null());
    assert!(!err.text().is_empty());
}

#[test]
fn real_lm_swap_and_failed_replacement_leave_live_decoder_usable() {
    let vulkan = std::env::var_os("BCI_FFI_TEST_VULKAN").is_some();
    for backend in 0..=u32::from(vulkan) {
        exercise_rescore(backend);
    }
    if vulkan {
        assert_eq!(bci_vulkan::validation_counts().0, 0);
    }
}

#[test]
fn incremental_and_live_settings_validate_handle_flags_model_and_beam() {
    let speech = speech(true);
    let lm = qwen();
    let mut err = Error::new();
    let greedy = Studio::open(&speech, None);
    unsafe {
        for (handle, enabled) in [
            (null_mut(), 0),
            (greedy.0, -1),
            (greedy.0, 2),
            (greedy.0, 255),
            (greedy.0, 1),
        ] {
            assert_eq!(
                bci_studio_set_incremental_qwen(handle, enabled, err.ptr(), err.len()),
                -1
            );
            assert_eq!(bci_last_error_code(), BCI_ERROR_INVALID_ARGUMENT);
            assert!(!err.text().is_empty());
        }
        for (handle, enabled, boundary) in [
            (null_mut(), 0, 0),
            (greedy.0, 2, 0),
            (greedy.0, 0, -1),
            (greedy.0, 0, 255),
            (greedy.0, 1, 1),
        ] {
            assert_eq!(
                bci_studio_set_live_qwen_rescore(
                    handle,
                    enabled,
                    0.6,
                    0.15,
                    boundary,
                    err.ptr(),
                    err.len()
                ),
                -1
            );
            assert_eq!(bci_last_error_code(), BCI_ERROR_INVALID_ARGUMENT);
        }
        assert_eq!(err.text(), "Live Qwen requires an active Qwen model");
        assert_eq!(
            bci_studio_set_incremental_qwen(greedy.0, 0, null_mut(), 0),
            0
        );
        assert_eq!(
            bci_studio_set_live_qwen_rescore(greedy.0, 0, f64::NAN, -1., 1, err.ptr(), err.len()),
            0
        );
        assert_eq!(err.text(), "");
        assert_eq!(
            bci_studio_set_turn_rescore(
                greedy.0,
                lm.path().as_ptr(),
                null(),
                0,
                1,
                err.ptr(),
                err.len()
            ),
            0
        );
        assert_eq!(
            bci_studio_set_live_qwen_rescore(greedy.0, 1, 0.6, 0.15, 0, err.ptr(), err.len()),
            -1
        );
        assert!(err.text().contains("Beam-3"));
        assert_eq!(bci_last_error_code(), BCI_ERROR_INVALID_ARGUMENT);
    }
}

#[test]
fn cpu_prefix_settings_share_one_model_and_reset_on_replacement() {
    let pack = speech(true);
    let lm = qwen();
    let corpus = pack.corpus(16);
    let mut err = Error::new();
    let h = Studio::open(
        &pack,
        Some(&bci_studio_options_t {
            beam: 3,
            max_tokens: 4,
            ..Default::default()
        }),
    );
    let load = |err: &mut Error| unsafe {
        assert_eq!(
            bci_studio_set_turn_rescore(
                h.0,
                lm.path().as_ptr(),
                null(),
                0,
                1,
                err.ptr(),
                err.len()
            ),
            0
        );
    };
    let benchmark = |err: &mut Error| {
        let raw = h.run(&corpus, false, c"greedy,turn_rescore", err);
        err.json(raw)
    };
    load(&mut err);
    let control = benchmark(&mut err);
    assert!(control.get("incremental_qwen").is_none());
    assert!(control["trials"][0]["turn_rescore"]
        .get("cache_hit_tokens")
        .is_none());
    unsafe {
        assert_eq!(
            bci_studio_set_incremental_qwen(h.0, 1, err.ptr(), err.len()),
            0
        );
        assert_eq!(
            bci_studio_set_live_qwen_rescore(h.0, 1, 0.6, 0.15, 1, err.ptr(), err.len()),
            0
        );
        for (lambda, delta) in [(-1., 0.), (0., -1.), (f64::NAN, 0.), (0., f64::INFINITY)] {
            assert_eq!(
                bci_studio_set_live_qwen_rescore(h.0, 1, lambda, delta, 0, err.ptr(), err.len()),
                -1
            );
            assert_eq!(bci_last_error_code(), BCI_ERROR_INVALID_ARGUMENT);
        }
        assert_eq!(bci_studio_reset(h.0, 8), 0);
    }
    let raw = h.step(&[0.; 16 * CHANNELS], 8, Some(0), &mut err);
    let step = err.json(raw);
    assert!(step.get("live_qwen_error").is_none());
    let incremental = benchmark(&mut err);
    assert_eq!(incremental["incremental_qwen"], true);
    let score = &incremental["trials"][0]["turn_rescore"];
    assert_eq!(score["text"], control["trials"][0]["turn_rescore"]["text"]);
    assert!(score["cache_hit_tokens"].is_u64() && score["advanced_tokens"].is_u64());
    assert!(score["rolled_back"].is_boolean() && score["memo_hit"].is_boolean());
    assert_eq!(score["live_qwen_ms"], 0.);
    unsafe {
        assert_eq!(
            bci_studio_set_incremental_qwen(h.0, 0, err.ptr(), err.len()),
            0
        );
        assert_eq!(
            bci_studio_set_live_qwen_rescore(h.0, 0, 0., 0., 0, err.ptr(), err.len()),
            0
        );
        assert_eq!(
            bci_studio_set_incremental_qwen(h.0, 1, err.ptr(), err.len()),
            0
        );
        assert_eq!(
            bci_studio_set_live_qwen_rescore(h.0, 1, 0., 0., 0, err.ptr(), err.len()),
            0
        );
    }
    load(&mut err);
    assert!(benchmark(&mut err).get("incremental_qwen").is_none());
    let raw = h.step(&[0.; 16 * CHANNELS], 8, Some(0), &mut err);
    assert!(err.json(raw).get("live_qwen_ms").is_none());
}

fn exercise_rescore(backend: u32) {
    let pack = speech(true);
    let lm = qwen();
    let mut err = Error::new();
    let cfg = bci_studio_options_t {
        backend,
        closed_gate_backend: backend,
        enable_turn_rescore: 1,
        max_tokens: 4,
        ..Default::default()
    };
    let h = Studio(unsafe {
        bci_studio_open(
            pack.path().as_ptr(),
            null(),
            0,
            lm.path().as_ptr(),
            null(),
            0,
            &cfg,
            err.ptr(),
            err.len(),
        )
    });
    assert!(!h.0.is_null(), "{}", err.text());
    let corpus = pack.corpus(16);
    // The optional host check builds a C client against the unchanged
    // headers and a JVM class from NativeBridge.kt. Reuse these exact
    // validation fixtures for both foreign callers.
    if let Some(runner) = std::env::var_os("BCI_FFI_CLIENT_RUNNER").filter(|_| backend == 0) {
        let offline = speech(false);
        let status = std::process::Command::new(runner)
            .args([&pack.0, &lm.0, &offline.0])
            .status()
            .unwrap();
        assert!(status.success(), "foreign client exited with {status}");
    }
    let cache = cpath(&pack.0.join("qwen.cache"));
    unsafe {
        assert_eq!(
            bci_studio_set_qwen_cache_path(h.0, cache.as_ptr(), err.ptr(), err.len()),
            0
        );
        drop(cache);
        assert_eq!(
            bci_studio_set_turn_rescore(
                h.0,
                lm.path().as_ptr(),
                null(),
                0,
                1,
                err.ptr(),
                err.len()
            ),
            0
        );
    }
    let raw = h.run(&corpus, false, c"greedy,beam3,pass2,turn_rescore", &mut err);
    let report = err.json(raw);
    for mode in ["greedy", "beam3", "pass2", "turn_rescore"] {
        assert!(report["mode_timings"][mode]["latency_ms"]["p95"].is_number());
        assert!(report["trials"][0][mode]["text"].is_string());
    }
    unsafe {
        assert_eq!(
            bci_studio_set_turn_rescore(
                h.0,
                pack.path().as_ptr(),
                null(),
                0,
                1,
                err.ptr(),
                err.len()
            ),
            -1
        );
    }
    assert!(h.run(&corpus, false, c"turn_rescore", &mut err).is_null());
    assert!(err.text().contains("requires a Qwen"));
    let raw = h.step(&[0.; 16 * CHANNELS], 8, Some(0), &mut err);
    assert!(err.json(raw)["score"].is_number());
    unsafe {
        assert_eq!(
            bci_studio_set_turn_rescore(h.0, null(), null(), 0, 0, err.ptr(), err.len()),
            0
        )
    };
}

#[test]
fn fettuccine_roundtrip_adapters_and_input_guards() {
    let pack = speech(false);
    let mut err = Error::new();
    let h = Offline(unsafe {
        bci_fettuccine_open(
            pack.path().as_ptr(),
            null(),
            0,
            0,
            null(),
            err.ptr(),
            err.len(),
        )
    });
    assert!(!h.0.is_null(), "{}", err.text());
    let mut spikes = vec![0.; 17 * CHANNELS];
    let decode = |data: &[f32], day, beam, err: &mut Error| unsafe {
        bci_fettuccine_decode_json(
            h.0,
            data.as_ptr(),
            17,
            128,
            day,
            4,
            beam,
            err.ptr(),
            err.len(),
        )
    };
    let raw = decode(&spikes, 8, 0, &mut err);
    let initial = err.json(raw);
    assert!(initial["token_logprobs"].is_array());
    assert!(initial["stop"].is_string());
    assert!(decode(&spikes, 3, 1, &mut err).is_null());
    assert!(err.text().contains("adapter_day 8"));
    for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 65504., -65504.] {
        spikes[1] = v;
        assert!(decode(&spikes, 8, 1, &mut err).is_null());
        assert_eq!(bci_last_error_code(), BCI_ERROR_INVALID_ARGUMENT);
    }
    spikes[1] = 0.;
    let mut identity = vec![0.; CHANNELS * CHANNELS];
    for i in 0..CHANNELS {
        identity[i * (CHANNELS + 1)] = 1.;
    }
    let bias = [0.; CHANNELS];
    let gain = [1.; CHANNELS];
    for kind in [1, 2] {
        unsafe {
            assert_eq!(
                bci_fettuccine_set_pre_adapter(
                    h.0,
                    kind,
                    identity.as_ptr(),
                    identity.len(),
                    bias.as_ptr(),
                    bias.len(),
                    gain.as_ptr(),
                    gain.len()
                ),
                0
            );
        }
        let raw = decode(&spikes, 8, 1, &mut err);
        let swapped = err.json(raw);
        assert_eq!(swapped["token_ids"], initial["token_ids"]);
        assert_eq!(swapped["token_logprobs"], initial["token_logprobs"]);
    }
    identity[0] = 65504.;
    unsafe {
        for (kind, n) in [
            (0, 2),
            (1, 2),
            (2, identity.len()),
            (99, 2),
            (1, usize::MAX),
        ] {
            assert_eq!(
                bci_fettuccine_set_pre_adapter_ex(
                    h.0,
                    kind,
                    identity.as_ptr(),
                    n,
                    null(),
                    0,
                    null(),
                    0,
                    err.ptr(),
                    err.len()
                ),
                -1
            );
            assert_eq!(bci_last_error_code(), BCI_ERROR_INVALID_ARGUMENT);
            assert!(!err.text().is_empty());
        }
        assert_eq!(
            bci_fettuccine_set_pre_adapter(h.0, 0, null(), 0, null(), 0, null(), 0),
            0
        );
    }
    let raw = decode(&spikes, 8, 3, &mut err);
    assert!(err.json(raw)["token_ids"].as_array().unwrap().len() <= 4);
}

fn duplicate(file: &File) -> i32 {
    // Keep transferred raw numbers away from concurrent fixtures and the
    // system's usual low-numbered descriptors.
    let fd = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 128) };
    assert!(fd >= 128);
    fd
}
fn closed(fd: i32) {
    assert_eq!(unsafe { libc::fcntl(fd, libc::F_GETFD) }, -1);
    assert_eq!(
        std::io::Error::last_os_error().raw_os_error(),
        Some(libc::EBADF)
    );
}

#[test]
fn descriptors_are_consumed_once_on_success_and_partial_failure() {
    let pack = speech(true);
    let mut names = vec![];
    let mut entries = vec![];
    for file in fs::read_dir(&pack.0).unwrap() {
        let file = file.unwrap();
        names.push(CString::new(file.file_name().as_encoded_bytes()).unwrap());
        entries.push(bci_fd_entry_t {
            name: names.last().unwrap().as_ptr(),
            fd: duplicate(&File::open(file.path()).unwrap()),
        });
    }
    let mut err = Error::new();
    let h = Studio(unsafe {
        bci_studio_open(
            null(),
            entries.as_ptr(),
            entries.len(),
            null(),
            null(),
            0,
            null(),
            err.ptr(),
            err.len(),
        )
    });
    assert!(!h.0.is_null(), "{}", err.text());
    for entry in &entries {
        closed(entry.fd);
    }
    let raw = h.step(&[0.; 16 * CHANNELS], 8, Some(0), &mut err);
    assert!(err.json(raw)["score"].is_number());
    let f = File::open(pack.0.join("bundle_manifest.json")).unwrap();
    let (a, b, c) = (duplicate(&f), duplicate(&f), duplicate(&f));
    let speech = [
        bci_fd_entry_t {
            name: null(),
            fd: a,
        },
        bci_fd_entry_t {
            name: c"b".as_ptr(),
            fd: b,
        },
    ];
    let lm = [
        bci_fd_entry_t {
            name: c"repeat".as_ptr(),
            fd: a,
        },
        bci_fd_entry_t {
            name: c"c".as_ptr(),
            fd: c,
        },
    ];
    unsafe {
        assert!(bci_studio_open(
            null(),
            speech.as_ptr(),
            speech.len(),
            null(),
            lm.as_ptr(),
            lm.len(),
            null(),
            err.ptr(),
            err.len()
        )
        .is_null());
    }
    for fd in [a, b, c] {
        closed(fd)
    }
    let ignored = bci_fd_entry_t {
        name: null(),
        fd: duplicate(&f),
    };
    unsafe {
        assert_eq!(
            bci_studio_set_turn_rescore(null_mut(), null(), &ignored, 1, 0, err.ptr(), err.len()),
            -1
        );
    }
    closed(ignored.fd);
    let invalid = bci_fd_entry_t {
        name: c"../x".as_ptr(),
        fd: duplicate(&f),
    };
    unsafe {
        assert!(
            bci_fettuccine_open(null(), &invalid, 1, 0, null(), err.ptr(), err.len()).is_null()
        );
    }
    closed(invalid.fd);
    assert!(f.metadata().is_ok());
}

#[test]
fn streaming_gate_and_offline_device_matrix() {
    let pack = speech(true);
    let offline = speech(false);
    let mut err = Error::new();
    let spikes = [0.; 16 * CHANNELS];
    let vulkan = std::env::var_os("BCI_FFI_TEST_VULKAN").is_some();
    for backend in 0..=u32::from(vulkan) {
        for closed_gate_backend in 0..=u32::from(vulkan) {
            let options = bci_studio_options_t {
                backend,
                closed_gate_backend,
                max_tokens: 4,
                ..Default::default()
            };
            let h = Studio::open(&pack, Some(&options));
            unsafe { assert_eq!(bci_studio_reset(h.0, 8), 0) };
            let raw = h.step(&spikes, 8, Some(15), &mut err);
            assert_eq!(err.json(raw)["awake"], false);
            let raw = h.step(&spikes, 8, Some(0), &mut err);
            assert_eq!(err.json(raw)["woke"], true);
            let raw = h.step(&spikes, 3, Some(4), &mut err);
            assert_eq!(err.json(raw)["awake"], true);
            let raw = h.step(&spikes, 3, Some(0), &mut err);
            assert_eq!(err.json(raw)["awake"], true);
        }
        let h = Offline(unsafe {
            bci_fettuccine_open(
                offline.path().as_ptr(),
                null(),
                0,
                backend,
                null(),
                err.ptr(),
                err.len(),
            )
        });
        assert!(!h.0.is_null(), "{}", err.text());
        let raw = unsafe {
            bci_fettuccine_decode_json(h.0, spikes.as_ptr(), 16, 128, 8, 4, 1, err.ptr(), err.len())
        };
        assert!(err.json(raw)["text"].is_string());
        if let Some(root) = std::env::var_os("BCI_FFI_FIXTURES") {
            golden::compare(std::path::Path::new(&root), backend);
        }
    }
    if vulkan {
        assert_eq!(bci_vulkan::validation_counts().0, 0);
    }
}
