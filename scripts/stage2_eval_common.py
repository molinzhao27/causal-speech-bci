"""Shared T15 cache access and inference-only Stage-2 restoration."""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import h5py

ROOT = Path(__file__).resolve().parents[1]
BIT = ROOT / "external/bit"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(BIT))

from bit_experiments.paper_metrics import Predictions, load_predictions_csv
from bit_experiments.t12_data import load_cache_split
from bit_experiments.textmetrics import normalize


def add_common(parser):
    parser.add_argument("--cache", type=Path, default=ROOT / "data/processed/t15_b2t25_cache.h5")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    lock = parser.add_mutually_exclusive_group()
    lock.add_argument("--val-only", action="store_true", help="explicit validation lock (default policy)")
    lock.add_argument("--allow-test", action="store_true", help="permit --split test")
    parser.add_argument("--hf-root", type=Path, default=ROOT / "checkpoints/hf")
    parser.add_argument("--ckpt-root", type=Path, default=ROOT / "checkpoints/stage2")
    parser.add_argument("--results-root", type=Path, default=ROOT / "results/stage2")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--limit", type=int, help="evaluate only the first N cache indices")
    parser.add_argument("--max-tokens", type=int, default=25)
    parser.add_argument("--out", type=Path, required=True)


def validate_common(parser, args):
    if args.split == "test" and not args.allow_test:
        parser.error("--split test requires --allow-test")
    args.val_only = not args.allow_test
    if args.max_tokens < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--max-tokens and --limit must be positive")


def read_cache(args, *, spikes, training):
    if args.split not in ("val", "test") or (args.split == "test" and not args.allow_test):
        raise ValueError("locked split")
    with h5py.File(args.cache, "r") as f:
        if f.attrs.get("dataset") != "brandman_2024_text":
            raise ValueError("expected a T15 cache")
        group = f[args.split]
        refs = group["sentence"].asstr()[:args.limit].tolist()
        if not refs:
            raise ValueError("empty evaluation split")
        rows = load_cache_split(group, range(len(refs))) if spikes else None
        train = f["train/sentence"].asstr()[:].tolist() if training else None
    return refs, rows, train


def check_csv_split(path, split):
    for candidate in (path, path.resolve()):
        markers = {s for s in ("val", "test") if s in candidate.parts[:-1]
                   or re.search(rf"(?:^|[^a-z0-9]){s}(?:$|[^a-z0-9])", candidate.stem.lower())}
        if markers - {split}:
            raise ValueError(f"{path} disagrees with --split {split}")
    sidecar = path.with_suffix(".meta.json")
    if sidecar.is_file():
        meta = json.loads(sidecar.read_text())
        if meta.get("split", split) not in (split, f"brandman_2024_text:{split}"):
            raise ValueError(f"{sidecar} disagrees with --split {split}")


def verified_csv(path, split, refs, limit=None):
    check_csv_split(path, split)
    raw = load_predictions_csv(path)
    rows = []
    for i, r, h in zip(raw.trial_ids, raw.refs, raw.hyps, strict=True):
        if limit is not None and i >= limit:
            continue
        if i >= len(refs) or normalize(r) != normalize(refs[i]):
            raise ValueError(f"reference mismatch at {split} trial {i} in {path}")
        rows.append((i, r, h))
    if not rows:
        raise ValueError(f"no selected trials in {path}")
    return Predictions(*map(tuple, zip(*sorted(rows))), sha256=raw.sha256)


def write_predictions(path, predictions, split):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["trial_id", "ref", "hyp"])
        writer.writerows(zip(predictions.trial_ids, predictions.refs, predictions.hyps, strict=True))
    write_json(path.with_suffix(".meta.json"), {"split": split})


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n")


class Checkpoint:
    """Restore the actual saved run config and inference modules before strict weight loading."""
    def __init__(self, args, run, checkpoint=None):
        import torch
        from transformers import AutoTokenizer
        from utils.config import DictConfig
        from nbest_decode import drop_audio_tower, model_class, resolve_device
        from bit_experiments import day_adapter, encoder_augment, stage1, stage2, temporal_frontend

        meta = json.loads((args.results_root / run / "run.json").read_text())
        cfg, opts = DictConfig(meta["config"]), meta["args"]
        snapshot = (args.hf_root / Path(cfg.method.model_kwargs.llm_path).name).resolve()
        model_kwargs = dict(cfg.method.model_kwargs, llm_path=str(snapshot))
        self.device = resolve_device(args.device)
        self.dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
        self.tok = AutoTokenizer.from_pretrained(snapshot, add_bos_token=False, add_eos_token=False)
        left, right = cfg.data.prompt.split("#")
        def encode(s):
            return self.tok(s)["input_ids"]
        a, b = encode(left), encode(right)
        self.prompt = torch.tensor([a + b], device=self.device, dtype=torch.long)
        self.split = torch.tensor([len(a)], device=self.device)
        self.eos = self.tok.eos_token_id
        ckpt = checkpoint or args.ckpt_root / run / "BEST"
        self.provenance = dict(run=run, checkpoint=str(ckpt), seed=opts["seed"], prompt=cfg.data.prompt,
                               training={k: opts.get(k) for k in ("dataset", "arm", "init", "label_fraction",
                                                                  "encoder_augment", "day_adapter", "temporal_frontend",
                                                                  "aux_ctc", "temporal_smoothing")})
        with stage1.in_bit_dir(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(opts["seed"])
            model = model_class(cfg.model.model_class)(cfg.model, **model_kwargs, **cfg.method.dataset_kwargs,
                                                       features="all")
        stage2.fix_padding(model)
        if opts.get("encoder_augment"):
            encoder_augment.install_augment(model, opts["encoder_augment"])
        if opts.get("day_adapter"):
            days = meta["init_report"]["day_adapter"]["num_days"]
            day_adapter.install_day_adapter(model, opts["day_adapter"], days)
        if opts.get("temporal_frontend"):
            days = meta.get("init_report", {}).get("day_adapter", {}).get("num_days")
            joint = isinstance(days, dict) or opts.get("dataset") == "joint_t15_t12"
            temporal_frontend.install_temporal_frontend(model, opts["temporal_frontend"], None if joint else 0)
        if opts.get("ablation"):
            from bit_experiments import neural_ablations
            neural_ablations.apply(model, opts["ablation"], None, opts["seed"])
        self.smoothing = None
        if opts.get("temporal_smoothing"):
            from bit_experiments import temporal_smoothing
            self.smoothing = temporal_smoothing.entry(opts["temporal_smoothing"])
        self.seed = opts["seed"]
        stage2.load_model_state(model, ckpt)
        drop_audio_tower(model)
        self.model = model.to(self.device).eval()
        self.diffusion = hasattr(model, "_denoise")

    def inputs(self, spikes, day):
        import torch
        # Only the arrived tensor determines masks, timestamps, lengths and encoder input.
        x = torch.as_tensor(spikes, device=self.device, dtype=torch.float32).unsqueeze(0)
        t = x.shape[1]
        return dict(input_ids=self.prompt, attention_mask=torch.ones_like(self.prompt), input_split=self.split,
                    spikes=x, spikes_mask=torch.ones((1, t), device=self.device, dtype=torch.long),
                    spikes_timestamp=torch.arange(t, device=self.device)[None], spikes_lengths=self.prompt.new_tensor([t]),
                    dataset_name=self.prompt.new_tensor([0]), day_idx=self.prompt.new_tensor([int(day)]))

    def autocast(self):
        import torch
        return torch.autocast(self.device.type, dtype=self.dtype, enabled=self.dtype != torch.float32)

    def greedy(self, row, spikes, max_tokens):
        import torch
        if self.smoothing:
            from bit_experiments.temporal_smoothing import transform_trial
            spikes, _ = transform_trial(dict(row, spikes=spikes), self.smoothing, self.seed)
        with torch.inference_mode(), self.autocast():
            ids = self.model.generate(**self.inputs(spikes, row["day_idx"]), max_new_tokens=max_tokens, do_sample=False,
                                      eos_token_id=self.eos, pad_token_id=self.tok.vocab_size)
        return self.tok.decode(ids[0], skip_special_tokens=True).strip()
