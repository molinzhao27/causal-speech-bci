#!/usr/bin/env python3
"""Pinned T15 validation candidates and HF reference for the Metal turn scorer.

All generated files contain validation text or model outputs. Keep them local.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from time import perf_counter

import numpy as np

MODELS = ("Qwen/Qwen3.5-0.8B-Base", "Qwen/Qwen3.5-2B-Base")
FORMATS = {
    "rawLower": ("", ""),
    "sentPeriod": ("\n", "."),
    "spokenPrompt": ('The person said: "', '."'),
}
NBEST = "542793fa5be30e434166673d6898f37d2e99fac8228c90bf5fe033e620b6db3f"
BACKGROUND = "73f642df8040f7703c294b48087481da7b7a58f409ebc0b1fa34984b87a26389"


def pinned(path: Path, expected: str):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"{path.name} is not the pinned T15 validation cache")
    return json.loads(raw)


def validation(directory):
    data = pinned(directory / "soup3_nbest_b16_val.json", NBEST)
    rows = data["rows"]
    if [r["trial"] for r in rows] != list(range(713)) or {r["fold"] for r in rows} != {"A", "B"}:
        raise ValueError("Incomplete validation set or missing parity folds")
    return rows


def sentence(text):
    text = re.sub(r"\bi('m|'ll|'ve|'d)?\b", lambda m: "I" + (m[1] or ""), text)
    return text[:1].upper() + text[1:]


def tokenize(tok, fmt, text):
    prefix, suffix = FORMATS[fmt]
    body = text if fmt == "rawLower" else sentence(text)
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    # Deliberately independent BPE at the two seams, as in the original sweep.
    enc = lambda x: tok.encode(x, add_special_tokens=False)
    head = [bos] + enc(prefix)
    return head + enc(body) + enc(suffix), len(head)


def corpus(rows, tok):
    texts = sorted({c["text"] for r in rows for k in ("b3", "b8", "b16") for c in r[k]})
    index = {s: i for i, s in enumerate(texts)}
    trials = [{"trial": r["trial"], **{k: list(dict.fromkeys(index[c["text"]] for c in r[k]))
                                       for k in ("b8", "b16")}} for r in rows]
    extra = sorted({r["b1"]["text"] for r in rows} - index.keys())
    # Stress the tokenizer independently of the normalized ASCII candidates.
    extra.extend(["", "I've read it. i won't!", "i'm here and i'll go", "e\u0301🚀中文 — ñ",
                  "  007\tHi!\r\n  ", "<|endoftext|>test<|im_end|>", "a-a a", "a\u0301\u0323"])
    return {"split": "val", "source": NBEST, "texts": texts, "extra": extra, "trials": trials,
            "ids": {fmt: [tokenize(tok, fmt, s)[0] for s in texts + extra] for fmt in FORMATS}}


def reference(model, tok, texts, fmt, device):
    import torch

    items = [(i, *tokenize(tok, fmt, s)) for i, s in enumerate(texts)]
    items.sort(key=lambda x: len(x[1]))
    scores = [None] * len(items)
    tokens = [None] * len(items)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    t0 = perf_counter()
    with torch.inference_mode():
        # Match the original BF16 batch shape and order, including right padding.
        for start in range(0, len(items), 48):
            batch = items[start:start + 48]
            size = (len(batch), max(len(x[1]) for x in batch))
            ids = torch.full(size, pad, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for j, (_, seq, _) in enumerate(batch):
                ids[j, :len(seq)] = torch.tensor(seq)
                mask[j, :len(seq)] = 1
            ids = ids.to(device)
            logits = model(ids, attention_mask=mask.to(device), use_cache=False).logits
            logp = torch.log_softmax(logits[:, :-1].float(), dim=-1)
            token_lp = logp.gather(-1, ids[:, 1:, None]).squeeze(-1).cpu().numpy()
            del logits, logp
            for j, (i, seq, head) in enumerate(batch):
                lp = token_lp[j, head - 1:len(seq) - 1]
                scores[i] = float(lp.sum()) if lp.size else -50.0
                tokens[i] = lp.tolist()
            if start % 2400 == 0:
                print(fmt, start, len(items), round(perf_counter() - t0, 2), "s", flush=True)
    return {"scores": scores, "tokens": tokens}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--val-only", action="store_true", required=True)
    ap.add_argument("--data", type=Path, required=True, help="Directory of the two pinned JSON caches")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", choices=MODELS, default=MODELS[0])
    ap.add_argument("--formats", nargs="+", choices=FORMATS, help="Also run the PyTorch BF16 reference")
    ap.add_argument("--device", default="mps", choices=("cpu", "mps"))
    args = ap.parse_args()
    rows = validation(args.data)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    data = corpus(rows, tok)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "candidates.json").write_text(json.dumps(data), encoding="utf-8")
    print(f"{len(rows)} trials, {len(data['texts'])} unique N-best strings", flush=True)
    if args.formats:
        import torch
        import transformers

        lm = transformers.AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, local_files_only=True).to(args.device).eval()
        for fmt in args.formats:
            out = reference(lm, tok, data["texts"], fmt, args.device)
            out.update(split="val", source=NBEST, model=args.model, format=fmt,
                       torch=torch.__version__, transformers=transformers.__version__)
            (args.out / f"{fmt}.json").write_text(json.dumps(out, allow_nan=False), encoding="utf-8")
            print("Saved", fmt, flush=True)


if __name__ == "__main__":
    main()
