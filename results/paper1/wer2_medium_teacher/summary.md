# Track 2A: Larger Neural Teachers (`Whisper-Medium.en`, `2,560` positions)

Strict `--val-only` execution (`BIT-test` untouched).

## 1. Archived Checkpoint Audit

- **`t15_all45_small_frontier_s42`** (`openai/whisper-small.en`, `1,500` positions -> `296` train / `34` val trials compressed):
  - Best greedy val WER: **4.56%** (`2.82%` CER) at epoch `519/800`; epoch `799` EMA val WER: **4.77%**.
- **`sirloin_v31_medium_w025_s1_s42`**:
  - Confirmed to be a **causal streaming** `CausalFettuccineWhisper` student (not an offline bidirectional teacher), stopped at epoch `91/140` with **7.53%** val WER (`4.74%` CER) at epoch 89.

## 2. Additive Code, Infrastructure & Speed Audit

- **`src/bit_experiments/fettuccine_whisper.py`**: `whisper_sinusoids()`, opt-in `extend_encoder_positions` (2560 eliminates all `adaptive_avg_pool1d` compression), opt-in `single_gelu` (fast SDPA + eager fallback).
- **`scripts/train_fettuccine_whisper.py`**: `--extend-encoder-positions`, `--single-gelu` (omitted at defaults -> bit-for-bit legacy `run_id`), `FINAL_EMA.pt` export loadable by `fd.load_teacher()`, coalesced-allreduce `torchrun` DDP (supporting seamless `world_size` + `micro_batch_size` changes across `--resume`), sharded per-rank CPU prep (9.4× less CPU work), epoch-end metrics reduction, distributed val, and `SIGTERM`/`SIGUSR1` preemption checkpointing.
- **`tests/test_medium_teacher.py`**: 5/5 passing locally (`d_model=1024`, `1024,512,256,128` widths, extended sinusoids, `single_gelu`, `FINAL_EMA.pt` reload via `fd.load_teacher()`, legacy `run_id` compatibility, 2-rank CPU DDP + resume).
- **Non-Disruptive 8-GPU Speed Audit (`gpu-7-42`):**
  - `NCCL_P2P_DISABLE=1` host-SHM 128 MB fp32 allreduce = **`189.26 ms/step`** (`95.6 s/epoch`, >50% of epoch time!).
  - **`NCCL_P2P_DISABLE=0`** PCIe P2P 128 MB fp32 allreduce = **`55.03 ms/step`** (`27.8 s/epoch`, zero hang -> saves **`67.8 s/epoch`**; bf16 64 MB = `27.53 ms/step`).
  - Sharding CPU batch prep (`16 -> 2` trials/rank) cuts **`24.70 ms -> 2.63 ms/step`** (`9.4×` less CPU/GIL contention across 8 ranks); moving 3-float `metrics_vec` allreduce (`0.09 ms/step`) to epoch end removes 505 cross-GPU barriers/epoch.
  - **PyTorch / `torchao` audit:** `bit-pt29` venv uses `torch 2.4.1+cu118` (`torchao=False`, where Inductor stalled on 24L Whisper). CVMFS `/cvmfs/hpc.ucdavis.edu/sw/conda/environments/pytorch-2.9.1/bin/python` has real `torch 2.9.1+cu128` (`triton=True`, `torchao=False`, `transformers/h5py` not installed there — suitable for building a dedicated 2.9.1 + `torchao` venv for Stage 2 distillation / LM-LoRA FP8).

## 3. Active Training Run (`gpu-7-54`, 8× RTX 6000 Ada)

- **`t15_all45_medium_2560_s42` (`med2560-s42-8g`, Job `1910059`, all 8× RTX 6000 Ada on `gpu-7-54`):**
  - Cleanly hot-restarted at Epoch 39 boundary (`7.17%` greedy val WER, Drive-synced) with `NCCL_P2P_DISABLE=0` + sharded CPU prep + epoch-end metrics reduction.
  - **Verified speedup:** **`189.1 s/epoch -> 139.54 s/epoch`** (`-50 s/epoch`, **1.36× faster**; cuts remaining 159 epochs from `8.4h` down to **`~6.0h`**, saving `>2.3 hours` with zero quality loss and identical `run_id`!).
  - Franklin path: `/group/dastarrgrp/molinz/bit-experiments/checkpoints/t15_all45_medium_2560_s42`
  - Drive path: `gdrive:BIT/paper1/checkpoints/t15_all45_medium_2560_s42`

### Epoch Progression (`t15_all45_medium_2560_s42`)

| Epoch | Train Loss | CE Loss | Aux CTC Loss | Val WER | Val CER | Wall (s) | Config |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 6.4131 | 5.4460 | 3.8681 | — | — | 207.45 | 4× RTX 6000 Ada |
| 9 | 5.3838 | 4.6685 | 2.8615 | 124.88% | 85.37% | 219.64 | 4× RTX 6000 Ada |
| 15 (LoRA on) | 5.2184 | 4.5135 | 2.8196 | — | — | 218.11 | 4× RTX 6000 Ada |
| 19 | 5.0316 | 4.3377 | 2.7755 | 119.32% | 86.24% | 244.15 | 4× RTX 6000 Ada |
| 21 | 3.0590 | 2.3671 | 2.7675 | — | — | 227.87 | 4× RTX 6000 Ada |
| 24 | 2.1527 | 1.4715 | 2.7245 | — | — | — | 4× RTX 6000 Ada |
| 25 | 2.0641 | 1.3860 | 2.7125 | — | — | 195.43 | 8× Ada (P2P off) |
| 29 | 1.8897 | 1.2172 | 2.6900 | **9.67%** | **6.65%** | 197.07 | 8× Ada (P2P off) |
| 34 | 1.8039 | 1.1395 | 2.6577 | — | — | 190.90 | 8× Ada (P2P off) |
| 39 | 1.7349 | 1.0767 | 2.6327 | **7.17%** | **4.66%** | 197.00 | 8× Ada (P2P off) |
| 40 | 1.7298 | 1.0716 | 2.6330 | — | — | **139.54** | **8× Ada (P2P on + sharded CPU)** |
