# Strictly Causal Speech BCI & On-Device Studio

Strictly causal (`0 ms` lookahead, exact `0.00000000` fp64 future Jacobian) streaming neural-to-text decoding for intracortical speech BCIs, paired with native on-device **Speech BCI Studio** runtimes for **iOS / Apple Silicon** (Swift, Metal 3, Core ML / ANE) and **Android / Galaxy Tab** (Rust, Vulkan 1.3 GLSL 4.60, Jetpack Compose).

**Core goal.** Close the gap between offline whole-sentence speech BCI decoders and real-time, strictly causal streaming systems that run live on mobile hardware—without hallucinating during silence or passive listening.

---

## Key Results (T15 All-45 `BIT-val`, `n = 713` trials, `4,675` words)

All evaluations use `--val-only` (`BIT-test` remains strictly locked). Offline replay uses prepared neural features; closed-loop clinical deployment is outside the scope of these benchmarks.

### 1. Strictly Causal Streaming Decoder (`320 ms` chunks, `L = 0 ms`)

| System | External LM | T15 `BIT-val` WER | Notes |
| :--- | :---: | :---: | :--- |
| Offline Whisper-Small.en Teacher (bidirectional) | None | 4.56% | Non-causal reference ceiling |
| **Causal Whisper-Small v3 + clean-audio rehearsal + soup3** | **None** | **5.54%** (259 edits) | 0 passive listening/reading leaks |
| + On-device live incremental **Qwen3.5-0.8B W8** | Prefix-cached | **5.01%** | Live Beam-3 streaming |
| + On-device live incremental **Qwen3.5-2B W8** | Prefix-cached | **4.92%** | Live Beam-3 streaming |
| + Turn-end causal Beam-16 + **Qwen3.5-2B W8** | Prefix-cached | **3.91%** (183 edits) | Single-checkpoint causal beam |
| + Turn-end causal Beam-32 + **OLMo-2-1B W8** (calibrated) | Prefix-cached | **3.57%** (167 edits) | 100% causal; `54.2 ms` p50 Metal |
| + Multi-view end-of-turn ensemble (Wave 6/7, train-selected MBR) | Multi-LM | **2.31%** (108 edits) | Known turn boundary (`2.27%` MAP) |

- **Zero passive-listening confabulation:** `0` false wakes across all 51 edited Studio silence/listening controls and Kunz passive-listening controls.
- **Exact causality & quantization:** `0.00000000` sampled fp64 future Jacobian; W8/Q8 folded LoRA runs with zero extra bytes or ops.

### 2. On-Device Speech BCI Studio (`mobile/`)

| Platform | Stack | Highlights |
| :--- | :--- | :--- |
| **iOS / Apple Silicon** ([`mobile/iphone_causal_bci/`](mobile/iphone_causal_bci/README.md)) | Swift + Metal 3 + Core ML / ANE (`W8` / `W4E8`) | Interactive multi-turn Conversation Studio over all 771 T15 validation clips; `5.05 ms` p50 / `17.29 ms` p95 live Greedy on M5 Pro; incremental KV/DeltaNet prefix-cached Qwen3.5 & OLMo-2 rescoring (`1.66×–2.86×` median speedup). |
| **Android / Galaxy Tab** ([`mobile/android_bci/`](mobile/android_bci/README.md)) | 6-crate Rust workspace + Vulkan 1.3 (GLSL 4.60) + Jetpack Compose | Unified Rust CPU (Arm NEON) & Vulkan GPU engine packaged via JNI; supports live causal streaming, Pass-2 revision, offline FETTUCCINE with daily adapters, and incremental Qwen3.5 & OLMo-2 rescoring. |

---

## Repository Layout

```text
src/bit_experiments/       Causal Whisper adapter, streaming beam/endpointing, Core ML/Metal quantization
scripts/                   Training, clean-audio rehearsal, evals, and Core ML / Metal / Vulkan exporters
mobile/iphone_causal_bci/  iOS & macOS Speech BCI Studio (Swift, Metal 3, Core ML / ANE)
mobile/android_bci/        Android Speech BCI Studio (Rust workspace, Vulkan 1.3 shaders, Compose app)
docs/                      Causality audits, listening controls, and pre-registered specs
results/paper1/            Audited validation reports, ablations, and on-device timing benchmarks
tests/                     Python CPU/parity unit tests (1,500+ cases)
```

---

## Quickstart

### Python training, evaluation & export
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
