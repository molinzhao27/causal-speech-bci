# PyTorch 2.9.1 + `torch.compile` Benchmark (Synthetic T15 Geometry, Seed 42)

- **Timestamp (UTC):** 2026-12-27T06:18:36Z
- **Scope:** `synthetic_t15_val_only` (`--val-only`, seed `42`, tiny=`True`)
- **Host / Device:** `molins-mac-mini` / `CPU (arm64)` (`dtype=float32`, `backend=aot_eager`)
- **Software:** `torch=2.16.0` (`/Users/molin/.t3/projects/bit-experiments/.venv/lib/python3.12/site-packages/torch/__init__.py`), `triton=unavailable`, `transformers=4.48.2`, `peft=unavailable`, `python=3.12.16`

## Speedup & Memory Summary

| Benchmark | Dynamic Policy (Enc / Dec) | Eager (ms/step) | Compiled (ms/step) | Speedup | Compile Warmup (s) | Peak VRAM Eager / Comp (GB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `fettuccine_small_2560` | `False` / `True` | 14.52 | 16.05 | **0.90x** | 0.62 | CPU |
| `fettuccine_medium_2560` | `False` / `True` | 17.13 | 17.67 | **0.97x** | 0.74 | CPU |
| `causal_small_varlen` | `True` / `True` | 15.18 | 259.03 | **0.06x** | 2.16 | CPU |

## Eager vs Compiled Parity Verification

| Benchmark | Pass | Eager Loss | Compiled Loss | Loss Abs / Rel Diff | Max Grad Abs Diff | Min / Med Grad Cos Sim | Grad Params |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fettuccine_small_2560` | **PASS** | 10.611419 | 10.611419 | 0.00e+00 / 0.00e+00 | 1.49e-08 | 1.000000 / 1.000000 | 106 |
| `fettuccine_medium_2560` | **PASS** | 11.101110 | 11.101110 | 0.00e+00 / 0.00e+00 | 1.49e-08 | 1.000000 / 1.000000 | 114 |
| `causal_small_varlen` | **PASS** | 16.542919 | 16.542919 | 0.00e+00 / 0.00e+00 | 1.19e-07 | 1.000000 / 1.000000 | 111 |
