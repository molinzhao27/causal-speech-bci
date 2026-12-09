"""Check the mobile graph against the project's independent PyTorch implementation."""

import copy
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import export_causal_coreml as ex
from test_causal_fettuccine_whisper import (
    TINY_EOS,
    TINY_IN_CHANNELS,
    TINY_PROMPT,
    TINY_WAIT,
    TINY_WIDTHS,
    _make_tiny_backbone,
    _make_tiny_model,
)


@torch.inference_mode()
def test_lora_merge_is_exact_for_trained_nonzero_adapters():
    model = _make_tiny_model().eval()
    for proj in model.modules():
        if isinstance(proj, ex.LoRAProjection):
            proj.b.weight.normal_(std=0.02)
    merged = ex.merge_lora(copy.deepcopy(model))
    assert not any(isinstance(p, ex.LoRAProjection) for p in merged.modules())
    x = torch.randn(1, 48, TINY_IN_CHANNELS)
    for original, converted in zip(model.whisper.model.encoder.layers, merged.whisper.model.encoder.layers):
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            assert (
                getattr(original.self_attn, name)(x) - getattr(converted.self_attn, name)(x)
            ).abs().max() < 1e-6
    a = model.encode([x[0]]).last_hidden_state
    b = merged.encode([x[0]]).last_hidden_state
    assert (a - b).abs().max() < 1e-6


@pytest.mark.skipif(sys.platform != "darwin", reason="Core ML execution requires macOS")
@torch.inference_mode()
def test_export_executes_dynamic_encoder_and_cached_decoder(tmp_path, monkeypatch):
    ct = pytest.importorskip("coremltools")
    model = _make_tiny_model(stop_mode="nocaptions").eval()
    offline = ex.FettuccineWhisper(
        _make_tiny_backbone(), widths=TINY_WIDTHS, in_channels=TINY_IN_CHANNELS
    ).eval()
    ex.export_models(model, offline, tmp_path, 64)
    enc, off, step = [
        ct.models.MLModel(str(tmp_path / f"{name}.mlpackage"), compute_units=ct.ComputeUnit.CPU_ONLY)
        for name in ("CausalEncoder", "OfflineEncoder", "WhisperDecoderStep")
    ]
    torch.manual_seed(48)
    raw = torch.randn(48, TINY_IN_CHANNELS).half().float()
    monkeypatch.setattr(ex, "MAX_TOKENS", 7)
    cfg = dict(
        prefix_tokens=list(TINY_PROMPT),
        eos_id=TINY_EOS,
        wait_id=TINY_WAIT,
        suppress_tokens=[],
        begin_suppress_tokens=[],
    )
    for n in (16, 31, 48):
        args = ex.encoded_input(raw[:n].numpy(), n, (n + 15) // 16 * 16)
        prediction = enc.predict(args)
        reference = model.encode([raw[:n]], apply_jitter=False)
        assert (
            torch.nn.functional.cosine_similarity(
                torch.tensor(prediction["encoder_hidden"][:, :n]).float().flatten(),
                reference.last_hidden_state.flatten(),
                dim=0,
            )
            > 0.999
        )
        for committed in ([], [4]):
            ids = ex.greedy_coreml(step, prediction["cross_kv"], n, cfg, committed, final=False)
            expected = model.streaming_greedy(
                reference, TINY_PROMPT, [committed], 7, allow_empty_start=True, allow_wait=True
            )
            assert ids == expected.tokens[0]
    for boundary in (16, 32):
        changed = args["spikes"].copy()
        changed[:, boundary:] *= -2
        alternate = enc.predict(dict(args, spikes=changed))
        np.testing.assert_array_equal(alternate["encoder_hidden"][:, :boundary], prediction["encoder_hidden"][:, :boundary])

    # A final, non-quantum arrival carries a real 24-bin silence flush.
    flushed = torch.nn.functional.pad(raw[:31], (0, 0, 0, 24))
    model.whisper.generation_config.suppress_tokens = cfg["suppress_tokens"] = [4, TINY_WAIT]
    model.whisper.generation_config.begin_suppress_tokens = cfg["begin_suppress_tokens"] = [3, TINY_EOS]
    causal = enc.predict(ex.encoded_input(raw[:31].numpy(), 55, 64))
    expected = model.greedy([flushed], TINY_PROMPT, 7, allow_empty_start=True, allow_wait=False)[0].tokens
    assert ex.greedy_coreml(step, causal["cross_kv"], 55, cfg, [], final=True) == expected
    offline.whisper.generation_config.suppress_tokens = cfg["suppress_tokens"]
    offline.whisper.generation_config.begin_suppress_tokens = cfg["begin_suppress_tokens"]
    out = off.predict(ex.encoded_input(raw[:31].numpy(), 31, 64, offline=True))
    expected_hidden = offline.encode([raw[:31]]).last_hidden_state
    assert torch.nn.functional.cosine_similarity(torch.tensor(out["encoder_hidden"]).float().flatten(),
                                                expected_hidden.flatten(), dim=0) > 0.999
    expected = offline.greedy([raw[:31]], TINY_PROMPT, 7)[0].tokens
    assert ex.greedy_coreml(step, out["cross_kv"], 64, cfg, [], final=True, offline=True) == expected
    with pytest.raises(ValueError, match="multiple of 16"):
        ex.encoded_input(raw[:31].numpy(), 31, 31)
    with pytest.raises(ValueError, match="multiple of 16"):
        ex.ExportEncoder(model, True)(raw[:31][None], torch.tensor([31]))


def test_banned_best_tokens_are_excluded_at_the_correct_steps(monkeypatch):
    class FixedLogits:
        def predict(self, features):
            logits = np.arange(12, dtype=np.float32)
            return {"logits": logits, "new_cache": features["cache"]}

    cfg = dict(prefix_tokens=[1], eos_id=9, wait_id=11, suppress_tokens=[8, 11], begin_suppress_tokens=[7, 9])
    kv = np.zeros((2, 1, 16, 2), np.float16)
    monkeypatch.setattr(ex, "MAX_TOKENS", 4)
    assert ex.greedy_coreml(FixedLogits(), kv, 16, cfg, [], final=False) == []  # WAIT
    assert ex.greedy_coreml(FixedLogits(), kv, 16, cfg, [], final=True) == []  # EOS
    assert ex.greedy_coreml(FixedLogits(), kv, 16, cfg, [], final=True, offline=True) == [6]


def test_real_validation_bundle_has_bytes_alignments_and_all_policy_references():
    folder = ex.KIT / "Resources"
    bundle = json.loads((folder / "iphone_benchmark_bundle.json").read_text())
    assert bundle["split"] == "val" and bundle["max_day"] == 33
    assert {t["trial_id"] for t in bundle["trials"]} >= set(ex.SHOWCASE)
    trials = bundle["trials"]
    assert len(trials) == len({t["day"] for t in trials}) == 12
    assert max(ex.bucket_length(t["bins"] + bundle["flush_bins"], bundle["max_bins"]) for t in trials) == 1520
    assert abs(sum(ex.word_errors(t["ref"], t["reference_text"]["la3"])[0] for t in trials) /
               sum(len(t["ref"].split()) for t in trials) - 0.1001) <= 0.015
    for trial in trials:
        assert 0 <= trial["day"] <= 33
        assert (folder / trial["spikes_file"]).stat().st_size == trial["bins"] * 512 * 2
        assert len(trial["word_intervals_ms"]) == len(trial["ref"].split())
        for policy in ("unconstrained", "la3", "offline"):
            tokens = trial["reference_tokens"][policy]
            assert len(tokens) == (1 if policy == "offline" else (trial["bins"] + 15) // 16)
            assert len(tokens) == len(trial["reference_chunk_text"][policy])
            assert all(0 <= token < bundle["config"]["eos_id"] for row in tokens for token in row)


@pytest.mark.skipif(sys.platform != "darwin", reason="Swift toolchain required")
def test_swift_la3_matches_python_word_boundaries(tmp_path):
    from bit_experiments.fettuccine_streaming import word_safe_token_prefix

    # The token bytes are the shipped English tokenizer's byte-level vocabulary.
    # Compose BPEs directly to force cleanup across token boundaries.
    import base64

    table = json.loads((ex.KIT / "Resources/token_bytes.json").read_text())
    by_bytes = {base64.b64decode(v): i for i, v in enumerate(table) if v}
    from transformers import PreTrainedTokenizerBase

    class Tokenizer:
        def decode(self, ids, skip_special_tokens=True):
            raw = b"".join(base64.b64decode(table[i]) for i in ids).decode(errors="replace")
            return PreTrainedTokenizerBase.clean_up_tokenization(raw)

    rng = random.Random(42)
    cases = []
    pieces = ["do", "ca", "wo", "is", " n", "'t", " go", " home", "s", " !", " ?", " '", " d"]
    for k in range(1024):
        stem = ["do", "ca", "wo", "is"][k % 4]
        parts = [stem, " n", "'t", " go"] + rng.choices(pieces, k=rng.randrange(12))
        # Fall back to individual bytes when the fixture fragment isn't a single BPE.
        ids = [i for part in parts for i in (
            [by_bytes[part.encode()]] if part.encode() in by_bytes else [by_bytes[bytes([v])] for v in part.encode()]
        )]
        limit = rng.randrange(len(ids) + 1)
        cases.append(dict(ids=ids, limit=limit, expected=word_safe_token_prefix(Tokenizer(), ids, limit)))
    (tmp_path / "cases.json").write_text(json.dumps(cases))
    driver = tmp_path / "main.swift"
    driver.write_text("""
import Foundation
struct Row: Decodable { let ids: [Int]; let limit, expected: Int }
let files = CommandLine.arguments
let json = JSONDecoder()
let bytes = try json.decode([String].self, from: Data(contentsOf: URL(fileURLWithPath: files[1])))
let tokenizer = BPETokenizer(bytes: bytes.map { Data(base64Encoded: $0)! }, cleanup: true)
let rows = try json.decode([Row].self, from: Data(contentsOf: URL(fileURLWithPath: files[2])))
for row in rows {
    let history = [row.ids, Array(row.ids.prefix(row.limit)), row.ids]
    precondition(tokenizer.commitLength(row.ids, history) == row.expected)
}
""")
    binary = tmp_path / "test"
    subprocess.run(["xcrun", "swiftc", "-O", ex.KIT / "App/BenchmarkMetrics.swift", driver, "-o", binary], check=True)
    subprocess.run([binary, ex.KIT / "Resources/token_bytes.json", tmp_path / "cases.json"], check=True)


def test_final_release_scheme_and_content_are_reproducible():
    import xml.etree.ElementTree as xml

    project = ex.KIT / "CausalBCIBench.xcodeproj"
    action = xml.parse(project / "xcshareddata/xcschemes/CausalBCIBench.xcscheme").getroot().find("LaunchAction")
    assert action.get("buildConfiguration") == "Release"
    assert action.get("selectedDebuggerIdentifier") == ""
    assert action.get("selectedLauncherIdentifier") == "Xcode.IDEFoundation.Launcher.PosixSpawn"
    assert action.get("disableMainThreadChecker") == action.get("disablePerformanceAntipatternChecker") == "YES"
    pbx = (project / "project.pbxproj").read_text()
    assert 'CODE_SIGN_IDENTITY = "Apple Development";' in pbx and "ProvisioningStyle = Automatic;" in pbx
    assert "vocab.json" not in pbx and not (ex.KIT / "Resources/vocab.json").exists()
    bundle = json.loads((ex.KIT / "Resources/iphone_benchmark_bundle.json").read_text())
    assert bundle["model_package_sha256"] == ex.model_digests(ex.KIT / "Resources")
    assert {f.name for f in (ex.KIT / "Resources/Spikes").glob("*.bin")} == {
        Path(row["spikes_file"]).name for row in bundle["trials"]
    }


@pytest.mark.skipif(sys.platform != "darwin", reason="Swift toolchain required")
def test_swift_draft_alignment_and_matched_offline_words(tmp_path):
    # Use PyTorch partials from real trials, with known compute time and no display.
    driver = tmp_path / "main.swift"
    driver.write_text("""
import Foundation
let json = JSONDecoder()
json.keyDecodingStrategy = .convertFromSnakeCase
let corpus = try json.decode(Corpus.self, from: Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1])))
var results = [TrialResult]()
for trial in corpus.trials where [303, 4].contains(trial.trialId) {
    for mode in Policy.allCases {
        let texts = trial.referenceChunkText[mode.rawValue]!
        let ids = trial.referenceTokens[mode.rawValue]!
        var timeline = WordTimeline(ref: normalizedWords(trial.ref), intervals: trial.wordIntervalsMs)
        var chunks = [Chunk]()
        for (i, text) in texts.enumerated() {
            let arrival = (mode == .offline ? trial.bins : min(trial.bins, 16 * (i + 1))) * 20
            let done = Double(arrival) + 400
            let backlog = max(Double(arrival), chunks.last?.backlogCompletionMs ?? 0) + 400
            _ = timeline.append(text: text, arrival: arrival, final: i == texts.count - 1)
            chunks.append(Chunk(arrivalMs: arrival, encoderInputBins: 0, encodeMs: 100,
                decodeMs: 300, totalChunkMs: 400, completionMs: done, backlogCompletionMs: backlog,
                sleepJitterMs: nil, publishMs: nil, overrunMs: 80, stepTimesMs: [],
                tokens: ids[i], text: text, exactTokens: true, exactText: true))
        }
        let row = TrialResult(trial: trial, policy: mode, chunks: chunks, timeline: timeline, binMs: 20, backgrounded: false)
        if mode == .la3 && trial.trialId == 4 {
            precondition(row.words.compactMap(\\.firstDisplayLagMs).min() == -160)
        }
        if mode == .la3 && trial.trialId == 303 {
            let joy = row.words.first { $0.word == "joy" }!
            precondition(joy.firstDisplayAnyLatencyMs == 720 && joy.firstCorrectDisplayLatencyMs == 1360)
            precondition(joy.stabilizedCorrectLatencyMs == 1360)
            precondition(joy.backlogFirstCorrectLatencyMs! > joy.firstCorrectDisplayLatencyMs!)
        }
        results.append(row)
    }
}
let off = Summary(.offline, results)
precondition(off.offlineAllWordsLatencyMs.count == 13)
precondition(off.offlineMatchedToLa3LatencyMs.count == Summary(.la3, results).stabilizedCorrectLatencyMs.count)
precondition(off.offlineMatchedToUnconstrainedLatencyMs.count == Summary(.unconstrained, results).stabilizedCorrectLatencyMs.count)
""")
    binary = tmp_path / "metrics"
    subprocess.run(["xcrun", "swiftc", "-O", ex.KIT / "App/BenchmarkMetrics.swift", driver, "-o", binary], check=True)
    subprocess.run([binary, ex.KIT / "Resources/iphone_benchmark_bundle.json"], check=True)
