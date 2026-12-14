#!/usr/bin/env python3
"""Complete a validation lookup with alternatives seen only by the live beam.

Keep the PyTorch cache untouched. Run locally with the same BF16 reference as
the Qwen pack tests. No default scores, target sentences, or trial IDs are
provided to the LM or to MockLookupRescorer.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def read(path: Path, source: str) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["split"] != "val" or data["source"] != source:
        raise ValueError("Expected the pinned T15 validation reference")
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--val-only", action="store_true", required=True)
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--beam", choices=(8, 16), type=int, required=True)
    ap.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = ap.parse_args()
    from qwen35_reference import MODELS, NBEST, reference

    model, fmt = (MODELS[0], "spokenPrompt") if args.beam == 8 else (MODELS[1], "sentPeriod")
    if args.out.resolve() == args.reference.resolve():
        raise ValueError("Use a separate output directory")
    capture = read(args.capture / "turn_validation.json", NBEST)
    texts = read(args.reference / "candidates.json", NBEST)["texts"]
    scores = read(args.reference / (fmt + ".json"), NBEST)
    if (scores["model"] != model or scores["format"] != fmt or not texts or len(set(texts)) != len(texts)
            or len(scores["scores"]) != len(texts) or not all(map(math.isfinite, scores["scores"]))):
        raise ValueError("The BF16 validation scores do not match this preset")
    live = {text for case in capture["cases"] if case["id"].startswith("live-") and case["beam"] == args.beam
            for text in case["texts"] if text}
    if not live:
        raise ValueError("No live endpoint candidates in capture")
    missing = sorted(live.difference(texts))
    extra = dict(split="val", source=NBEST, model=model, format=fmt, texts=missing, scores=[])
    print(f"{len(live)} unique live strings, {len(live) - len(missing)} cached, {len(missing)} to score")
    if missing:
        import torch
        import transformers

        tok = transformers.AutoTokenizer.from_pretrained(model, local_files_only=True)
        lm = transformers.AutoModelForCausalLM.from_pretrained(
            model, dtype=torch.bfloat16, local_files_only=True).to(args.device).eval()
        extra.update(reference(lm, tok, missing, fmt, args.device))
        extra.update(torch=torch.__version__, transformers=transformers.__version__)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, data in [("candidates", dict(split="val", source=NBEST, texts=texts)), (fmt, scores),
                       ("live_scores", extra)]:
        (args.out / f"{name}.json").write_text(json.dumps(data, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
