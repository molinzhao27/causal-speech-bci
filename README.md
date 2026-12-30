# Strictly Causal Speech BCI & On-Device Studio

Strictly causal (`0 ms` lookahead, verified `0.00000000` fp64 future Jacobian) streaming neural-to-text decoding for intracortical speech BCIs—adapting **FETTUCCINE** (McCart et al., NeurIPS 2026 Spotlight) and **Whisper** (Radford et al., ICML 2023) for real-time streaming—paired with native on-device **Speech BCI Studio** apps for **iOS / Apple Silicon** (Swift, Metal 3, Core ML / ANE) and **Android / Galaxy Tab** (Rust, Vulkan 1.3 GLSL 4.60, Jetpack Compose).

**Why this exists.** Offline neural-to-Whisper decoders (like FETTUCCINE) wait for the entire sentence to finish before emitting a single word, and running a bidirectional decoder naively on live prefixes causes severe early hallucinations. We build an end-to-end strictly causal architecture that streams words every `320 ms` directly on consumer mobile hardware while staying silent during pauses and passive listening.

![Real Trial 303 streaming timeline: strictly causal vs bidirectional streaming vs offline FETTUCCINE](figures/overview_timeline.png)

---

## Architecture & Streaming Design

1. **Per-day physical-array input alignment:** `4 × 128` block-orthogonal rotations ($Q_d \in O(128)^4$) + per-channel affine calibration per Utah array on T15 (`512` channels at `50 Hz`).
2. **Strictly causal neural frontend:** replaces bidirectional `ChannelGroupNorm` and `max_pool1d(2)` with per-frame normalization (`FrameLayerNorm` / causal EMA) and causal convolutions/decimation so frame $t$ has exact `0.00000000` fp64 sensitivity to any frame $> t$.
3. **Causal Whisper encoder + attention sinks:** lower-triangular causal self-attention with `4` learned prefix sink bins (inspired by StreamingLLM), folded LoRA (`r = 16`, zero extra runtime ops in W8), auxiliary token/phoneme CTC heads, clean-audio mel rehearsal, and dual-view prefix-crop training with `<|nocaptions|>` (`WAIT`) silence supervision.
4. **Live commit & optional on-device LM rescoring:** `Conf-LA3` / `LA-3` streaming commit policies paired with optional **incremental KV / DeltaNet prefix-cached** `Qwen3.5-0.8B/2B` and `OLMo-2-1B` rescoring (plus ILME and optional turn-end revision).

---

## Key Results (T15 All-45 `BIT-val`, `n = 713` trials, `4,675` words)

All evaluations use `--val-only` so `BIT-test` stays strictly locked. Offline replay uses prepared neural features; closed-loop clinical use requires separate prospective evaluation.

### 1. Decoding Accuracy (`320 ms` streaming chunks, `L = 0 ms`)

| System | External LM | T15 `BIT-val` WER | Notes |
| :--- | :---: | :---: | :--- |
| Offline Whisper-Small.en Teacher (bidirectional) | None | 4.56% | Non-causal reference ceiling |
| **Causal Whisper-Small v3 + clean-audio rehearsal + soup3** | **None** | **5.54%** (259 edits) | 0 passive listening/reading leaks |
| + On-device live incremental **Qwen3.5-0.8B W8** | Prefix-cached | **5.01%** | Live Beam-3 streaming |
| + On-device live incremental **Qwen3.5-2B W8** | Prefix-cached | **4.92%** | Live Beam-3 streaming |
| + Turn-end causal Beam-16 + **Qwen3.5-2B W8** | Prefix-cached | **3.91%** (183 edits) | Single-checkpoint causal beam |
| + Turn-end causal Beam-32 + **OLMo-2-1B W8** (calibrated) | Prefix-cached | **3.57%** (167 edits) | 100% causal; `54.2 ms` p50 Metal |
| + Multi-view end-of-turn ensemble (Wave 6/7, train-selected MBR) | Multi-LM | **2.31%** (108 edits) | Known turn boundary (`2.27%` MAP) |

- **Zero passive-listening confabulation:** `0` false wakes across all 51 edited Studio silence/listening controls and Kunz et al. (2025) passive-listening controls ([`docs/LISTENING_AUDIT.md`](docs/LISTENING_AUDIT.md)).
- **Unseen-word & compositional generalization:** clean-audio rehearsal and reverse-synthesized OOV stress tests (`src/bit_experiments/compositional_synth.py`) preserve generalization beyond the training vocabulary.

### 2. On-Device Mobile Performance & Speech BCI Studio (`mobile/`)

![iPhone real-time paced word latency, chunk compute, and RAM footprint](figures/iphone_benchmark.png)

| Platform | Stack | Highlights |
| :--- | :--- | :--- |
| **iOS / Apple Silicon** ([`mobile/iphone_causal_bci/`](mobile/iphone_causal_bci/README.md)) | Swift + Metal 3 + Core ML / ANE (`W8` / `W4E8`) | Interactive multi-turn Conversation Studio over all 771 T15 validation clips; `0/758` chunks over `320 ms` on physical iPhone (`414 ms` p50 word latency, flat `44–59 MB` CPU RAM); `5.05 ms` p50 / `17.29 ms` p95 live Greedy on M5 Pro; incremental KV/DeltaNet prefix-cached Qwen3.5 & OLMo-2 rescoring (`1.66×–2.86×` median speedup). |
| **Android / Galaxy Tab** ([`mobile/android_bci/`](mobile/android_bci/README.md)) | 6-crate Rust workspace + Vulkan 1.3 (GLSL 4.60) + Jetpack Compose | Unified Rust CPU (Arm NEON) & Vulkan compute engine packaged via JNI; supports live causal streaming, Pass-2 revision, offline FETTUCCINE with daily adapters, and incremental Qwen3.5 & OLMo-2 rescoring. |

---

## Repository Layout

```text
src/bit_experiments/       Causal Whisper adapter, streaming beam/endpointing, Core ML/Metal quantization
scripts/                   Training, clean-audio rehearsal, evals, and Core ML / Metal / Vulkan exporters
mobile/iphone_causal_bci/  iOS & macOS Speech BCI Studio (Swift, Metal 3, Core ML / ANE)
mobile/android_bci/        Android Speech BCI Studio (Rust workspace, Vulkan 1.3 shaders, Compose app)
docs/                      Causality audits, listening controls, and pre-registered specs
figures/                   Streaming timeline and on-device iPhone latency benchmarks
results/paper1/            Audited validation reports, ablations, and on-device timing benchmarks
tests/                     Python CPU/parity unit tests (1,500+ cases)
```

---

## Quickstart

### Python training, evaluation & on-device export
```bash
git clone --recurse-submodules https://github.com/molinzhao27/causal-speech-bci.git
cd causal-speech-bci
uv sync --extra dev --extra fettuccine    # or: pip install -e ".[dev,fettuccine]"
pytest -q                                 # fast CPU tests
```

Key entry points (always pass `--val-only`):
```bash
# Train strictly causal streaming decoder
python scripts/train_causal_fettuccine.py --val-only ...

# Evaluate live streaming & conversational endpointing
python scripts/eval_causal_streaming.py --val-only ...
python scripts/eval_conversational_streaming.py --val-only ...

# Export on-device packs (Metal / Core ML / Qwen3.5 / OLMo-2)
python scripts/export_sirloin_metal_pack.py --val-only ...
python scripts/export_qwen35_metal.py --val-only ...
python scripts/export_olmo2_metal.py --val-only ...
```

### iOS / macOS Studio (Metal 3 & Core ML)
```bash
cd mobile/iphone_causal_bci
Verification/build.sh
Verification/build/Replay --val-only --self-test
# Full app & Studio checks: see mobile/iphone_causal_bci/README.md
```

### Android / Galaxy Tab (Rust + Vulkan 1.3)
```bash
cd mobile/android_bci
cargo build --release --locked
target/release/bci_replay_rs --val-only --self-test
# Vulkan validation, Android arm64 APK & tablet bring-up: see mobile/android_bci/README.md
```

---

## Related Repositories

| Repository | Focus |
| :--- | :--- |
| **`causal-speech-bci`** *(this repo)* | Strictly causal streaming neural-to-text decoding + on-device iOS/Apple Silicon & Android Speech BCI Studio |
| [`chronic-bci-drift`](https://github.com/molinzhao27/chronic-bci-drift) | Multi-timescale chronic drift geometry and low-shot physical-array orthogonal recalibration |
| [`bit-phoneme-free`](https://github.com/molinzhao27/bit-phoneme-free) | BIT audit, SSL pretraining, contrastive alignment, block-diffusion LLM decoding, and mechanistic interpretability |
| [`KunzInnerSpeechReproduction`](https://github.com/molinzhao27/KunzInnerSpeechReproduction) | Isolated-word inner-speech reproduction & extension of Kunz et al. 2025 (*Cell*) |

---

## References

- **FETTUCCINE:** McCart et al., *FETTUCCINE: Fast and efficient brain-to-text decoding on mobile devices*, NeurIPS 2026 Spotlight ([arXiv:2611.18561](https://arxiv.org/abs/2611.18561)).
- **Whisper & Streaming Policies:** Radford et al., *Robust speech recognition via large-scale weak supervision*, ICML 2023; Macháček et al., *Turning Whisper into real-time transcription system*, IJCNLP-AACL 2023; Liu et al., *Low-latency sequence-to-sequence speech recognition and translation by partial hypothesis selection*, Interspeech 2020; Xiao et al., *Efficient streaming language models with attention sinks*, ICLR 2024; Hu et al., *LoRA*, ICLR 2022; Graves et al., *CTC*, ICML 2006.
- **Clinical Datasets & Controls:** Card et al., *An accurate and rapidly calibrating speech neuroprosthesis*, *NEJM* 391(7):609–618, 2024 ([doi:10.1056/NEJMoa2314132](https://doi.org/10.1056/NEJMoa2314132); Dryad [10.5061/dryad.dncjsxm85](https://doi.org/10.5061/dryad.dncjsxm85)); Willett et al., *A high-performance speech neuroprosthesis*, *Nature* 620:1031–1036, 2023 ([doi:10.1038/s41586-023-06377-x](https://doi.org/10.1038/s41586-023-06377-x); Dryad [10.5061/dryad.x69p8czpq](https://doi.org/10.5061/dryad.x69p8czpq); *Brain-to-Text Benchmark '24*, [arXiv:2412.17227](https://arxiv.org/abs/2412.17227)); Kunz et al., *Inner speech in motor cortex and implications for speech neuroprostheses*, *Cell*, 2025 ([doi:10.1016/j.cell.2025.06.015](https://doi.org/10.1016/j.cell.2025.06.015)); Wairagkar et al., *An instantaneous voice-synthesis neuroprosthesis*, *Nature* 644:145–152, 2025 ([doi:10.1038/s41586-025-09127-3](https://doi.org/10.1038/s41586-025-09127-3)) & *Brain2voice 2.0*, bioRxiv 2026 ([doi:10.64898/2026.06.30.735633](https://doi.org/10.64898/2026.06.30.735633)).
- **Contemporary Speech BCI Decoders:** Zhang et al., *BIT*, ICLR 2026 ([arXiv:2511.21740](https://arxiv.org/abs/2511.21740)); Feng et al., *BEST*, NeurIPS 2026 ([arXiv:2610.23175](https://arxiv.org/abs/2610.23175)); Boccato et al., *BrainWhisperer*, NeurIPS 2026 ([arXiv:2603.13321](https://arxiv.org/abs/2603.13321)); Cowan & Linderman, *B-CORP*, NeurIPS 2026 ([OpenReview](https://openreview.net/forum?id=dg1ZRMGStk)); Zhang et al., *MAS-BIT*, 2026 ([arXiv:2611.29457](https://arxiv.org/abs/2611.29457)); Feghhi et al., *LightBeam*, 2026 ([arXiv:2603.14002](https://arxiv.org/abs/2603.14002)).
- **On-Device Rescoring LMs:** `Qwen/Qwen3.5-0.8B-Base`, `Qwen/Qwen3.5-2B-Base`, and `allenai/OLMo-2-0425-1B`.
