#!/usr/bin/env python3
"""Independent CPU replay of the quantized model with the repository's live policy.

The dense, triangular encoder is computed once per validation recording. Each
arrival exposes only the corresponding KV prefix to PyTorch. The decoder runs
with the replay’s cache format and FP16 classification-logit boundary.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast
from transformers.modeling_outputs import BaseModelOutput

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from bench_coreml_v2d import POLICY, Replay, streaming
from export_sirloin_metal_pack import load_metal_checkpoint
from metal_parity import (
    TorchLogits,
    encode,
    fitted_reference,
    prepare,
    read_input,
)


@torch.inference_mode()
def run(args):
    report = json.loads(args.report.read_text())
    corpus = json.loads(args.corpus.read_text())
    manifest = json.loads((args.pack / "bundle_manifest.json").read_text())
    keys = ("val_index_sha256", "checkpoint_sha256", "quant", "arch_variant")
    if (
        not args.val_only
        or any(x.get("split") != "val" for x in (report, corpus, manifest))
        or report["arch_variant"] != "metal"
        or not report["completed"]
        or report["policy"] != POLICY
        or report["final_flush_bins"] != corpus["flush_bins"]
        or any(report[k] != manifest[k] for k in keys)
        or corpus["val_index_sha256"] != report["val_index_sha256"]
        or report["kernels"]["weight_sha256"] != manifest["metal"]["weight_sha256"]
        or report["kernels"].get("v2", {}).get("fp32_preprocess", False)
        != (manifest["day_affines"]["dtype"] == "<f4")
    ):
        raise ValueError("A matching completed validation-only Metal replay is required")
    modes = [(b, name) for b, name in ((1, "greedy"), (3, "beam3")) if name in report["modes"]]
    if not modes:
        raise ValueError("Expected a greedy or beam-3 streaming replay")
    rows = {(r["trial"], r["mode"]): r for r in report["trials"]}
    if len(rows) != len(report["trials"]):
        raise ValueError("Duplicate trial rows")
    fitted = bool((manifest.get("calibration") or {}).get("packed_bytes"))
    model, meta, provenance = load_metal_checkpoint(args.checkpoint_dir, with_training_index=fitted)
    if any(
        manifest[k] != provenance[k]
        for k in ("checkpoint_sha256", "val_index_sha256", "is_architecture_stub")
    ):
        raise ValueError("Checkpoint and validation export differ")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer.from_str(json.dumps(meta["tokenizer"])),
        clean_up_tokenization_spaces=corpus["config"]["clean_up_tokenization_spaces"],
    )
    tok = SimpleNamespace(prefix_tokens=meta["prefix_tokens"], decode=tokenizer.decode)
    v2 = report["kernels"].get("v2", {})
    cache = v2.get("kv_cache", "fp16")
    threshold = v2.get("ctc_threshold") if v2.get("ctc_gated", True) else None
    if threshold is not None and not 0 < threshold <= 1:
        raise ValueError("Invalid CTC gate threshold")
    if fitted:
        enc, dec, seeds, pos = fitted_reference(
            model,
            args.pack,
            provenance,
            {
                "fitted_weights": True,
                "quant": report["quant"],
                "weight_sha256": report["kernels"]["weight_sha256"],
                "kv_cache": cache,
            },
        )
    else:
        enc, dec, seeds, pos = prepare(
            model,
            report["quant"],
            cache,
            manifest["metal"].get("quant_overrides", {}),
            fp32_preprocess=manifest["day_affines"]["dtype"] == "<f4",
        )
    capacity = manifest["neural_capacity"]
    s = model.prefix_sink_bins
    if not corpus["trials"] or (args.trials is not None and not 1 <= args.trials <= len(corpus["trials"])):
        raise ValueError("Invalid trial count")
    discrepancies = []
    with args.out.open("x") as out:
        for trial in corpus["trials"][: args.trials]:
            index, day, length = trial["trial_id"], trial["day"], trial["bins"]
            bins = min(capacity, length + corpus["flush_bins"])
            raw = read_input(
                args.corpus,
                dict(
                    split="val",
                    trial=index,
                    day=day,
                    bins=bins,
                    **{k: manifest[k] for k in ("val_index_sha256", "checkpoint_sha256")},
                ),
                provenance,
                model.in_channels,
            )
            hidden, blank, full = encode(model, enc, seeds, raw, day, keep_history=True)
            logits = TorchLogits(dec, pos, full)
            logits.fp16_classification = True
            replay = Replay(
                model,
                tok,
                manifest,
                corpus["flush_bins"],
                report["max_tokens"],
                runtime=logits,
            )
            replay.encoded = BaseModelOutput(last_hidden_state=hidden[:, :1])
            row = {"trial": index}
            for beam, mode in modes:
                awake = threshold is None
                skipped = 0
                ref = rows[index, mode]
                if ref["day"] != day or ref["bins"] != length or ref["reference"] != trial["ref"]:
                    raise ValueError("Unpaired replay window")
                policy = streaming.make_policies([POLICY])[POLICY]
                for start in range(0, length, 16):
                    end = min(length, start + 16)
                    final = end == length
                    seen = bins if final else min(end, capacity // 16 * 16)
                    if not awake and not final:
                        window_blank = blank.flatten()[max(0, seen - 32) : seen]
                        awake = bool((1 - window_blank >= threshold).sum() >= 2)
                        if not awake:
                            skipped += 1
                            continue
                    first = max(0, ((seen + 15) // 16) * 16 - capacity)

                    def window(x, first=first, seen=seen):
                        if first:
                            return torch.cat((x[:, :, :s], x[:, :, s + first : s + seen]), 2)
                        return x[:, :, : s + seen]

                    logits.k, logits.v = map(window, full)
                    logits.cm = torch.zeros(1, 1, 1, logits.k.shape[2])
                    replay.update(policy, end, final, beam)
                ids = list(policy.display_ids)
                row[mode] = ids
                row[mode + "_skipped"] = skipped
                row[mode + "_equal"] = ids == ref["ids"]
                if not row[mode + "_equal"]:
                    discrepancies.append((index, mode))
            print(json.dumps(row), file=out, flush=True)
            print(index, *(row[mode + "_equal"] for _, mode in modes), flush=True)
    if discrepancies:
        raise SystemExit(f"Streaming token differences at {discrepancies}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-only", action="store_true", required=True)
    for arg in ["checkpoint-dir", "pack", "corpus", "report", "out"]:
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--trials", type=int)
    args = parser.parse_args()
    torch.set_num_threads(3)
    run(args)
