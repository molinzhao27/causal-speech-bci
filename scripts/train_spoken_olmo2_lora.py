#!/usr/bin/env python3
"""Train native OLMo-2-0425-1B attention LoRA on 4-gram-clean spoken text.

Selection uses only the plain C beam of Wave 7 cal_select shards or held-out
spoken perplexity. The merged/ directory is a standalone FP32 HF snapshot.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import build_wave7_block_split as blocks
import eval_surprisal_multilm as reference
from train_spoken_qwen_lora import build_spoken_corpus, collate_micro_batch
from bit_experiments import fettuccine_data as fd
from bit_experiments.textmetrics import normalize, word_errors

MODEL = "allenai/OLMo-2-0425-1B"
RANK, ALPHA, DROPOUT = 8, 16, 0.05
TRAINABLE = 2_097_152


def build_corpus(directory, cache, *, seed=42, num_sentences=50_000, holdout=1000):
    sentences, stats = build_spoken_corpus(directory, exclude_train_h5=cache,
                                          num_sentences=num_sentences, seed=seed)
    if len(sentences) != num_sentences or not 0 <= holdout < len(sentences):
        raise ValueError("Insufficient clean unique spoken sentences")
    cut = len(sentences) - holdout
    train, dev = sentences[:cut], sentences[cut:]
    stats.update(seed=seed, corpus_sha256=blocks.fingerprint(sentences),
                 train_sha256=blocks.fingerprint(train), heldout_sha256=blocks.fingerprint(dev),
                 n_train=len(train), n_heldout=len(dev))
    (directory / "decontamination.json").write_text(json.dumps(stats, indent=2) + "\n")
    return train, dev, stats


def select_lora_targets(model):
    targets = [f"model.layers.{i}.self_attn.{name}_proj" for i in range(16) for name in ("q", "k", "v", "o")]
    actual = {n for n, m in model.named_modules() if ".self_attn." in n and isinstance(m, nn.Linear)}
    if model.config.model_type != "olmo2" or model.config.num_hidden_layers != 16 or actual != set(targets):
        raise ValueError("Expected exactly 64 OLMo-2 attention projections in 16 layers")
    return targets


class LoRALinear(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.dropout = nn.Dropout(DROPOUT)
        self.a = nn.Linear(base.in_features, RANK, bias=False, device=base.weight.device)
        self.b = nn.Linear(RANK, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.b.weight)
        self.enabled = True

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        update = self.b(self.a(self.dropout(x).to(self.a.weight.dtype)))
        return y + (ALPHA / RANK) * update.to(y.dtype)


def install_lora(model):
    targets = select_lora_targets(model)
    model.requires_grad_(False)
    adapters = {}
    for name in targets:
        module = LoRALinear(model.get_submodule(name))
        model.set_submodule(name, module)
        adapters[name] = module
    expected = {name + suffix for name in targets for suffix in (".a.weight", ".b.weight")}
    if {n for n, p in model.named_parameters() if p.requires_grad} != expected:
        raise ValueError("Unexpected trainable tensors")
    return adapters


def tensor_hash(tensor):
    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(raw).hexdigest()


def untouched_hashes(model, targets):
    changed = {name + ".weight" for name in targets}
    return {k: tensor_hash(v) for k, v in model.state_dict().items() if k not in changed}


@torch.no_grad()
def merge_lora(model, adapters, before):
    """Preserve every non-target tensor byte for byte, including Q/K norms."""
    for name, adapter in adapters.items():
        base = adapter.base
        # CPU matmul also avoids TF32 on CUDA hosts.
        weight = base.weight.detach().cpu().float()
        a, b = (part.weight.detach().cpu().float() for part in (adapter.a, adapter.b))
        merged = weight + (ALPHA / RANK) * (b @ a)
        base.weight = nn.Parameter(merged.to(base.weight.device), requires_grad=False)
        model.set_submodule(name, base)
    if set(select_lora_targets(model)) != set(adapters) or untouched_hashes(model, adapters) != before:
        raise ValueError("Untouched tensor SHA-256 mismatch after merge")
    return model.eval()


def save_merged(model, tokenizer, directory, before):
    directory.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(directory, safe_serialization=True)
    tokenizer.save_pretrained(directory)
    saved = {}
    for path in directory.glob("*.safetensors"):
        with safe_open(path, framework="pt", device="cpu") as src:
            for key in src.keys():
                if key in before:
                    saved[key] = tensor_hash(src.get_tensor(key))
    if saved != before:
        raise ValueError("Untouched tensor SHA-256 mismatch on disk")
    (directory / "untouched_sha256.json").write_text(json.dumps(saved, indent=2) + "\n")


def load_cal_select(shards, train, manifest, width=32):
    """Accept only matching Wave 7 shards. Never consult an auxiliary beam."""
    expected = set(manifest["cal_select_ids"])
    pools, checkpoints = {}, set()
    files = [p for src in shards for p in (sorted(src.glob("shard-*.jsonl")) if src.is_dir() else [src])]
    for path in files:
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                trial = row["trial"]
                if (row.get("val_only") is not True or row.get("split") != "cal_select"
                        or row.get("split_sha256") != manifest["split_sha256"] or trial not in expected):
                    raise ValueError("Expected only matching cal_select shards")
                if row["width"] != width:
                    continue
                checkpoints.add(row["checkpoint_sha256"])
                indices = list(dict.fromkeys(row["beam"].get(f"C{width}", [])))
                if trial in pools or not indices or any(not 0 <= i < len(row["texts"]) for i in indices):
                    raise ValueError("Duplicate trial or missing causal beam")
                groups = {}
                for i in indices:
                    text = normalize(row["texts"][i])
                    score = row["lp"]["C"][i] - 0.22 * row["lp"]["bg"][i]
                    if not math.isfinite(score):
                        raise ValueError("Nonfinite causal score")
                    groups[text] = float(np.logaddexp(groups.get(text, -math.inf), score))
                ref = train.reference(trial)
                pools[trial] = dict(texts=list(groups), scores=np.array(list(groups.values())),
                                    errors=[word_errors(ref, t)[0] for t in groups], words=len(normalize(ref).split()))
    if set(pools) != expected or len(checkpoints) != 1:
        raise ValueError("Need complete cal_select coverage from one checkpoint")
    return [pools[i] for i in sorted(pools)], checkpoints.pop()


def evaluate(model, sequences, pools, device, batch_size):
    model.eval()
    scores = reference.score_sequences_exact_batches(model, list(sequences.values()), device, batch_size=batch_size)
    if not all(map(math.isfinite, scores)):
        raise ValueError("Nonfinite selection likelihood")
    if not pools:
        tokens = sum(len(ids) - start for ids, start in sequences.values())
        return math.exp(-sum(scores) / tokens)
    lookup = dict(zip(sequences, scores, strict=True))
    errors = words = 0
    for pool in pools:
        rank = pool["scores"] + np.array([0.60 * lookup[t] - len(t.split()) for t in pool["texts"]])
        errors += pool["errors"][int(rank.argmax())]
        words += pool["words"]
    return 100 * errors / words


def spoken_loss(model, adapters, batch):
    ids, mask, loss_mask, _ = batch
    keep = loss_mask.bool()

    def logits():
        return model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, :-1][keep].float()

    model.eval()
    for adapter in adapters.values():
        adapter.enabled = False
    try:
        with torch.no_grad():
            base = logits().log_softmax(-1)
    finally:
        for adapter in adapters.values():
            adapter.enabled = True
    model.train()
    student = logits().log_softmax(-1)
    ce = F.nll_loss(student, ids[:, 1:][keep])
    kl = F.kl_div(student, base, log_target=True, reduction="batchmean")
    return ce + 0.1 * kl


def train(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pools, provenance = [], {}
    if args.eval_shards:
        with h5py.File(args.cache, "r") as cache:
            split = fd.CacheSplit(cache, "train")
            manifest = blocks.load_manifest(args.block_split_manifest, split)
            pools, digest = load_cal_select(args.eval_shards, split, manifest, args.eval_width)
            provenance.update(split_sha256=manifest["split_sha256"], checkpoint_sha256=digest,
                              beam=f"C{args.eval_width}", trials=len(pools))
    spoken, heldout, stats = build_corpus(args.out_dir, args.cache, seed=args.seed,
                                         holdout=0 if pools else 1000)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prefix = reference.build_lm_prefix_ids(tokenizer, MODEL)
    items = [(*reference.encode_candidate_sequence(tokenizer, t, prefix), 0.0) for t in spoken]
    texts = sorted({t for pool in pools for t in pool["texts"]}) if pools else heldout
    sequences = {t: reference.encode_candidate_sequence(tokenizer, t, prefix) for t in texts}
    # FP32 master weights preserve the exact base through BF16 autocast training.
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, use_kernels=False)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    targets = select_lora_targets(model)
    before = untouched_hashes(model, targets)
    adapters = install_lora(model.to(device))
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if sum(p.numel() for p in params.values()) != TRAINABLE or model.config.vocab_size != 100352:
        raise ValueError("Expected native OLMo-2-0425-1B and 2,097,152 trainable parameters")
    optimizer = torch.optim.AdamW(params.values(), lr=5e-5)
    metric = "cal_select_map_wer_pct" if pools else "heldout_spoken_perplexity"
    history, best = [], math.inf
    rng = random.Random(args.seed)
    pending = []
    for step in range(1, args.steps + 1):
        lr = 5e-6 + 0.5 * (5e-5 - 5e-6) * (1 + math.cos(math.pi * (step - 1) / max(1, args.steps - 1)))
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.accum_steps):
            if not pending:
                rng.shuffle(items)
                pending = [items[i:i+args.micro_batch] for i in range(0, len(items), args.micro_batch)]
            batch = collate_micro_batch(pending.pop(), tokenizer.eos_token_id, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.dtype == "bf16"):
                loss = spoken_loss(model, adapters, batch)
            (loss / args.accum_steps).backward()
        torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % args.eval_every and step != args.steps:
            continue
        value = evaluate(model, sequences, pools, device, args.micro_batch)
        history.append(dict(step=step, lr=lr, **{metric: value}))
        print(json.dumps(history[-1]), flush=True)
        if value < best:
            best, best_step = value, step
            torch.save({n: p.detach().cpu() for n, p in params.items()}, args.out_dir / "adapter.pt")
    selected = torch.load(args.out_dir / "adapter.pt", map_location="cpu", weights_only=True)
    with torch.no_grad():
        for name, param in params.items():
            param.copy_(selected[name])
    merge_lora(model.cpu(), adapters, before)
    save_merged(model, tokenizer, args.out_dir / "merged", before)
    report = dict(val_only=True, model=args.model, settings=vars(args), corpus=stats, selection=provenance,
                  metric=metric, history=history, best_step=best_step, trainable=TRAINABLE, targets=targets,
                  rank=RANK, alpha=ALPHA, dropout=DROPOUT, kl_weight=0.1, untouched_sha256=blocks.fingerprint(before))
    (args.out_dir / "training.json").write_text(json.dumps(report, indent=2, default=str, allow_nan=False) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--val-only", action="store_true", required=True)
    parser.add_argument("--cache", "--exclude-train-h5", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--eval-shards", type=Path, nargs="+")
    parser.add_argument("--block-split-manifest", type=Path, default=blocks.DEFAULT_OUT)
    parser.add_argument("--eval-width", type=int, default=32)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--micro-batch", type=int, default=25)
    parser.add_argument("--accum-steps", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if min(args.steps, args.eval_every, args.micro_batch, args.accum_steps, args.eval_width) < 1:
        parser.error("Expected positive step, batch and width settings")
    train(args)


if __name__ == "__main__":
    main()
