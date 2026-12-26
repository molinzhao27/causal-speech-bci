//! Small deterministic checks suitable for an Android shell without model files.
use bci_core::{
    normalized_words, pack_io, playback_slices, replay, telemetry, word_edits, ConversationGate,
    ConversationWindow, ReplayOptions, SearchPolicy, TurnRescorer, WhisperSearch, WhisperTokenizer,
};
use bci_types::{
    BackendCapabilities, BackendKind, BciError, DecodeOutput, Result, RuntimeConfig, StopReason,
    TurnCandidate, TurnRescoreConfig,
};
use serde_json::{json, Value};

fn capabilities_json(caps: &BackendCapabilities) -> Value {
    // Keep the reference CLI's device schema. The backend kind is already
    // the key in the surrounding object.
    let mut fields = json!(caps);
    if let Some(object) = fields.as_object_mut() {
        object.remove("kind");
    }
    fields
}

pub fn run(cfg: &RuntimeConfig) -> Result<Value> {
    let mut checks = Vec::new();
    let mut check = |name: &'static str, ok: bool| -> Result<()> {
        if !ok {
            return Err(BciError::Backend(format!("self-test failed: {name}")));
        }
        checks.push(name);
        Ok(())
    };
    let digest = bci_core::sha256(b"validation");
    check(
        "validation lock",
        ReplayOptions::default().validate().is_err()
            && pack_io::require_val("val", &digest, Some(&digest)).is_ok()
            && pack_io::require_val("train", &digest, None).is_err()
            && pack_io::require_val("val", &digest, Some(&bci_core::sha256(b"other"))).is_err(),
    )?;
    let map = pack_io::physical_order(256)?;
    check(
        "T12 physical array order",
        [map[0], map[64], map[128], map[160]] == [32, 160, 0, 96],
    )?;
    let words = normalized_words("ONE, two!");
    check(
        "normalization and word edits",
        words == ["one", "two"] && word_edits(&words, &normalized_words("one three")) == 1,
    )?;

    let tok = WhisperTokenizer {
        prefix_tokens: vec![4],
        suppress_tokens: vec![],
        begin_suppress_tokens: vec![],
        eos_id: 3,
        wait_id: 5,
        bytes: [" a", " word", " goes", "", "", ""]
            .map(|s| s.as_bytes().to_vec())
            .to_vec(),
        cleanup: true,
    };
    let search = WhisperSearch::new(&tok, 16, false)?;
    let mut correct_stops = true;
    for beam in [1, 3, 8, 16] {
        for (last, expected) in [(false, StopReason::Wait), (true, StopReason::Eos)] {
            let out = search.decode(&tok.prefix_tokens, beam, 5, last, |prompt| {
                let mut scores = vec![-8.; tok.bytes.len()];
                if prompt.len() == 1 {
                    scores[1] = 6.;
                } else {
                    scores[5] = 4.;
                    scores[3] = 3.;
                }
                Ok(scores)
            })?;
            correct_stops &= out.token_ids == [1] && out.stop == Some(expected);
        }
    }
    check(
        "Whisper WAIT and EOS across four beam widths",
        correct_stops,
    )?;
    let mut policy = SearchPolicy::default();
    let proposal = DecodeOutput {
        token_ids: vec![0, 1],
        token_logprobs: vec![-0.1, -0.1],
        ..Default::default()
    };
    for _ in 0..3 {
        policy.update(&proposal, false, &tok, |_| Ok(0.))?;
    }
    check(
        "ConfLA3 leaves the last word revisable",
        policy.committed == [0] && policy.display == [0, 1],
    )?;

    let mut ctc = [0.; 34];
    ctc[..2].fill(1.);
    ctc[3] = 0.9;
    ctc[33] = 0.35;
    let score = ConversationGate::score(&ctc)?;
    check("Studio second-highest CTC in 32 bins", score == 0.35)?;
    check(
        "Studio silence donor trimming",
        playback_slices("silence", 3, 273, &[104, 49, 120])? == [(0, 64), (153, 80)],
    )?;
    let rolled = ConversationWindow::default().roll(&words, &normalized_words("two three"));
    check("Studio overlap", rolled == ["one", "two", "three"])?;

    let paths = ["a", "a word", "a word goes"]
        .into_iter()
        .enumerate()
        .map(|(i, text)| TurnCandidate {
            text: text.into(),
            tokens: (0..=i as i32).collect(),
            raw_logprob: -0.1 * i as f64,
        })
        .collect::<Vec<_>>();
    let mut config = TurnRescoreConfig {
        beta: 0.,
        ..TurnRescoreConfig::qwen08b()
    };
    let map = TurnRescorer::winner(&paths, &[0.; 3], &[0.; 3], &config)?;
    config.mbr_temperature = Some(1.);
    let mbr = TurnRescorer::winner(&paths, &[0.; 3], &[0.; 3], &config)?;
    check("turn-end MAP and word-edit MBR", map == 0 && mbr == 1)?;
    let latency = telemetry::summarize_latency(&[321., 1., 320., 2.])?;
    check(
        "320 ms deadline and median",
        latency.p50 == 161. && latency.chunks_over_320ms == 1,
    )?;

    let cpu = bci_cpu::probe_cpu_capabilities();
    check(
        "CPU capabilities and thread limits",
        cpu.kind == Some(BackendKind::Cpu)
            && !cpu.device_name.is_empty()
            && bci_cpu::configure_threads(0).is_err()
            && bci_cpu::configure_threads(5).is_err(),
    )?;
    let dots = bci_cpu::probe_cpu_reductions();
    // Sum of i^2 / 16 for i=-18..18, scaled by the row number.
    check(
        "CPU worker reductions and scalar tails",
        dots == [263.625, 527.25, 790.875, 1054.5],
    )?;
    #[cfg(target_arch = "aarch64")]
    let dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
    #[cfg(not(target_arch = "aarch64"))]
    let dotprod = false;
    let mut capabilities =
        json!({"cpu": capabilities_json(&cpu), "vulkan": false, "vulkan_available": false});
    capabilities["cpu"]["has_dotprod"] = json!(dotprod);

    // A CPU-only device can still run the CPU checks and report the loader
    // error. A request for Vulkan must actually execute its FP16 shader.
    match bci_vulkan::probe_vulkan_capabilities_with_config(cfg) {
        Ok(gpu) => {
            check(
                "Vulkan compute and FP16 conversion",
                gpu.kind == Some(BackendKind::Vulkan)
                    && !gpu.device_name.is_empty()
                    && gpu.subgroup_size > 0,
            )?;
            capabilities["vulkan"] = capabilities_json(&gpu);
            capabilities["vulkan_available"] = json!(true);
        }
        Err(e) if cfg.backend == BackendKind::Cpu => {
            capabilities["vulkan_error"] = json!(e.to_string());
        }
        Err(e) => return Err(e),
    }
    Ok(json!({
        "split": "val", "backend": replay::backend_name(cfg.backend), "capabilities": capabilities,
        "thermal_headroom": bci_core::telemetry::thermal_headroom(),
        "self_test": true, "passed": true, "count": checks.len(), "checks": checks,
        "measurements": {"cpu_dot_products": dots, "studio_ctc_score": score}
    }))
}
