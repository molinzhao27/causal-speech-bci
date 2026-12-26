//! Optional Android exporter controls. Only the synthetic tiny validation
//! suite is accepted. The standalone Qwen scorer has no C entry point.
use super::*;
use bci_core::{npz::decode_floats, playback_slices, replay::read_corpus, sha256};
use std::path::Path;

fn number(v: &Value) -> usize {
    usize::try_from(v.as_u64().unwrap()).unwrap()
}
fn rows(v: &Value) -> &[Value] {
    v.as_array().unwrap()
}
fn checked(path: &Path, digest: &Value) -> Vec<u8> {
    let bytes = fs::read(path).unwrap();
    assert_eq!(sha256(&bytes), digest.as_str().unwrap());
    bytes
}

pub(super) fn compare(root: &Path, backend: u32) {
    let suite = read_corpus(&root.join("fixtures.json"), None).unwrap();
    assert_eq!(suite["geometry"], "tiny");
    assert_eq!(suite["is_architecture_stub"], true);
    let mut counts = [0usize; 3];
    let mut err = Error::new();
    for case in rows(&suite["cases"]) {
        let pipeline = case["pipeline"].as_str().unwrap();
        if pipeline == "qwen35" {
            continue;
        }
        let file = |key: &str| root.join(case[key].as_str().unwrap());
        let pack = file("pack");
        let corpus = file("corpus");
        let dir = corpus.parent().unwrap();
        let index = case["val_index_sha256"].as_str().unwrap();
        assert_eq!(case["split"], "val");
        let data = read_corpus(&corpus, Some(index)).unwrap();
        let digest = checked(&file("golden"), &case["golden_sha256"]);
        let gold: Value = serde_json::from_slice(&digest).unwrap();
        assert_eq!(gold["split"], "val");
        assert_eq!(gold["val_index_sha256"], index);
        let manifest = if pipeline == "fettuccine" {
            "fettuccine_manifest.json"
        } else {
            "bundle_manifest.json"
        };
        let header = read_corpus(&pack.join(manifest), Some(index)).unwrap();
        assert_eq!(header["is_architecture_stub"], true);
        assert_eq!(data["is_architecture_stub"], true);
        let channels = number(&header["in_channels"]);
        if pipeline == "fettuccine" {
            let h = Offline(unsafe {
                bci_fettuccine_open(
                    cpath(&pack).as_ptr(),
                    null(),
                    0,
                    backend,
                    null(),
                    err.ptr(),
                    err.len(),
                )
            });
            assert!(!h.0.is_null(), "{}", err.text());
            for (i, trial) in rows(&data["trials"]).iter().enumerate() {
                let file = dir.join(trial["spikes"].as_str().unwrap());
                assert_eq!(trial["dtype"], "<f4");
                let x = decode_floats(&checked(&file, &trial["spikes_sha256"]), true).unwrap();
                let bins = number(&trial["num_bins"]);
                assert_eq!(x.len(), bins * channels);
                let raw = unsafe {
                    bci_fettuccine_decode_json(
                        h.0,
                        x.as_ptr(),
                        bins as u32,
                        channels as u32,
                        trial["day"].as_i64().unwrap() as i32,
                        number(&data["max_tokens"]) as u32,
                        1,
                        err.ptr(),
                        err.len(),
                    )
                };
                assert_eq!(
                    err.json(raw)["token_ids"],
                    gold["trials"][i]["greedy"]["token_ids"]
                );
                counts[2] += 1;
            }
            continue;
        }

        let opts = bci_studio_options_t {
            backend,
            closed_gate_backend: backend,
            decode_policy: 2,
            long_pause_hold: 1,
            ..Default::default()
        };
        let h = Studio::open_path(&cpath(&pack), Some(&opts));
        if pipeline == "sirloin" {
            let raw = h.run(&cpath(&corpus), false, c"greedy,beam3,pass2", &mut err);
            let report = err.json(raw);
            assert_eq!(rows(&report["trials"]).len(), rows(&gold["trials"]).len());
            for (i, result) in rows(&report["trials"]).iter().enumerate() {
                for mode in ["greedy", "beam3", "pass2"] {
                    assert_eq!(
                        result[mode]["token_ids"],
                        gold["trials"][i][mode]["token_ids"]
                    );
                    counts[1] += 1;
                }
            }
            continue;
        }
        assert_eq!(pipeline, "studio");
        assert_eq!(data["dtype"], "<f2");
        let file = dir.join(data["file"].as_str().unwrap());
        let x = decode_floats(&checked(&file, &data["sha256"]), false).unwrap();
        for (i, clip) in rows(&data["clips"]).iter().enumerate() {
            let reference = &gold["clips"][i];
            assert_eq!(clip["id"], reference["id"]);
            let day = clip["day"].as_i64().unwrap() as i32;
            let segments = rows(&clip["segments"])
                .iter()
                .map(|s| number(&s["bins"]))
                .collect::<Vec<_>>();
            let spans = playback_slices(
                clip["kind"].as_str().unwrap(),
                day,
                number(&clip["bins"]),
                &segments,
            )
            .unwrap();
            let count = number(&reference["effective_bins"]);
            let start = number(&clip["offset_bins"]);
            // Mirror the tablet's FrameReader. Edited silence donors loop to
            // preserve the original number of 20 ms bins.
            let samples: Vec<_> = spans
                .into_iter()
                .flat_map(|(s, n)| s..s + n)
                .cycle()
                .take(count)
                .flat_map(|bin| {
                    let at = (start + bin) * channels;
                    x[at..at + channels].iter().copied()
                })
                .collect();
            assert_eq!(samples.len(), count * channels);
            assert_eq!(rows(&reference["arrivals"]).len(), count.div_ceil(16));
            assert_eq!(unsafe { bci_studio_reset(h.0, day) }, 0);
            for (packet, input) in samples.chunks(16 * channels).enumerate() {
                let expected = &reference["arrivals"][packet];
                let raw = unsafe {
                    bci_studio_step_mixed_json(
                        h.0,
                        input.as_ptr(),
                        (input.len() / channels) as u32,
                        channels as u32,
                        day,
                        0,
                        i32::from(packet * 16 + 16 >= count),
                        err.ptr(),
                        err.len(),
                    )
                };
                let out = err.json(raw);
                for key in [
                    "awake",
                    "hold_goal",
                    "text",
                    "hold",
                    "stable",
                    "woke",
                    "rolled",
                    "refreshed",
                ] {
                    assert_eq!(out[key], expected[key], "clip {i}, packet {packet}, {key}");
                }
                assert_eq!(
                    out["endpoint_reason"].as_str().unwrap_or(""),
                    expected["endpoint"]
                );
                assert_eq!(
                    (out["score"].as_f64().unwrap() as f32).to_bits(),
                    number(&expected["score_bits"]) as u32
                );
                counts[0] += 1;
            }
        }
    }
    assert!(counts.iter().all(|&n| n != 0));
    println!(
        "Backend {backend} matched {} Studio arrivals, {} SIRLOIN results, {} FETTUCCINE trials",
        counts[0], counts[1], counts[2]
    );
}
