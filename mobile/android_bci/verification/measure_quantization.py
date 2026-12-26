"""Reproduce the matched four-thread CPU measurements in TABLET_BRINGUP.md."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from statistics import mean, median

from pack_io import read_json, validation, write_json
from parity_metrics import require
from replay_cases import load_pack
from replay_runner import Runner

# Synthetic, deliberately shared prefixes. These are not participant transcripts.
CANDIDATES = [
    "i would like some water please",
    "i would like some water right now",
    "i would like a glass of water please",
    "i would like to go outside today",
    "i would like to go outside now",
    "i would like to sit up in the chair",
    "i would like to sit up for a bit",
    "i want some water please",
    "i want to go outside today",
    "can you help me sit up please",
    "can you help me move my arm",
    "can you turn on the light please",
    "can you turn off the light please",
    "thank you very much for your help",
    "thank you for helping me today",
    "i am feeling much better today",
]


def synthetic(out):
    import make_android_fixtures as fixtures
    import torch

    torch.set_num_threads(4)
    with torch.inference_mode():
        model, tokens = fixtures.live.make_model("small", seed=42)
        raw = torch.randn(128, 512, generator=torch.Generator().manual_seed(42))
        corpus = fixtures._speech([fixtures._trial(out, 0, raw, 8, tokens)], 12)
        write_json(out / "small.json", corpus)
        provenance = fixtures._provenance(model, validation(corpus), "small", 42)
        models = {}
        for quant in ("w8", "w4", "mixed_w4_w6"):
            pack = out / ("small-" + quant)
            manifest = fixtures.live.metal.export_pack(
                model,
                tokens,
                provenance,
                pack,
                quant=quant,
                kv_cache="q8_cross_blocks",
                val_only=True,
                fp32_preprocess=True,
            )
            models[quant] = (pack, manifest["metal"])
    return models, validation(corpus)


def language(args):
    models, base = {}, None
    for key, root, bits in [("W4E8", args.qwen_w4e8, 4), ("W8", args.qwen_w8, 8)]:
        index = validation(read_json(root / "qwen35_manifest.json"))
        m, _ = load_pack("qwen35", root, index, val_only=args.val_only)
        tensors = m["tensors"]
        require(
            m["modelName"] == "Qwen/Qwen3.5-2B-Base"
            and m["schema"] == 2
            and not m.get("is_architecture_stub")
            and tensors["vocab"]["bits"] == 8
            and {v["bits"] for k, v in tensors.items() if k != "vocab"} - {0} == {bits},
            f"Expected a real linear 2B {key} pack",
        )
        identity = (index, m["revision"], m["tokenizerSHA256"])
        require(base is None or base == identity, "Use one Qwen revision, tokenizer and validation index")
        base = identity
        models[key] = (root, {"weight_bytes": m["weightBytes"], "weight_sha256": m["weightSHA256"]})
    write_json(
        args.out / "qwen.json",
        {
            "split": "val",
            "val_index_sha256": base[0],
            "is_architecture_stub": True,
            "format": "sentPeriod",
            "candidates": CANDIDATES,
        },
    )
    return models, base


def measure(runner, out, models, index, *, qwen):
    names = list(models)
    family = "qwen" if qwen else "small"
    reports = {key: [] for key in names}
    for i in range(6):
        first = i % len(names)
        for name in names[first:] + names[:first]:
            pack = models[name][0]
            flags = (
                ["--qwen35", pack, "--corpus", out / "qwen.json", "--incremental-qwen"]
                if qwen
                else [
                    "--sirloin",
                    pack,
                    "--corpus",
                    out / "small.json",
                    "--modes",
                    "greedy",
                    "--policy",
                    "confla3",
                    "--no-probes",
                ]
            )
            report = runner._run(flags, out / f"{family}-{name}-{i}.json")
            validation(report, index)
            if i:
                reports[name].append(report)
    results = {}
    for name, rows in reports.items():
        metrics = dict(models[name][1])
        if qwen:
            require(
                all(
                    row["scores"] == row["flat_scores"] == row["incremental_scores"]
                    and row["incremental_token_max_abs"] == 0
                    and row["scores"] == rows[0]["scores"]
                    for row in rows
                ),
                "Repeated or cached Qwen scores differ",
            )
            scores = rows[0]["scores"]
            times = {
                mode: [row["mode_timings"][mode]["chunk_ms"][0] for row in rows]
                for mode in ("trie", "flat", "incremental", "prefill")
            }
            metrics.update(
                winner=scores.index(max(scores)),
                median_ms={k: median(v) for k, v in times.items()},
                range_ms={k: [min(v), max(v)] for k, v in times.items()},
            )
        else:
            ref = reports["w8"][0]["trials"][0]["greedy"]
            hypotheses = [row["trials"][0]["greedy"] for row in rows]
            require(
                all(h["token_ids"] == ref["token_ids"] and h["stop"] == ref["stop"] for h in hypotheses),
                f"{name} changed the synthetic output",
            )
            metrics = {k: metrics[k] for k in ("weight_bytes", "weight_sha256")}
            times = [sum(row["chunk_ms"]) for row in rows]
            metrics.update(
                token_ids=ref["token_ids"],
                stop=ref["stop"],
                median_ms=median(times),
                range_ms=[min(times), max(times)],
                p50_ms=median(row["latency_ms"]["p50"] for row in rows),
                p95_ms=median(row["latency_ms"]["p95"] for row in rows),
                max_token_delta=max(
                    abs(a - b)
                    for hyp in hypotheses
                    for a, b in zip(hyp["token_logprobs"], ref["token_logprobs"], strict=True)
                ),
            )
        results[name] = metrics
    if qwen:
        delta = [abs(x - y) for x, y in zip(reports["W8"][0]["scores"], reports["W4E8"][0]["scores"], strict=True)]
        token_delta = [
            abs(x - y)
            for a, b in zip(reports["W8"][0]["token_scores"], reports["W4E8"][0]["token_scores"], strict=True)
            for x, y in zip(a, b, strict=True)
        ]
        results.update(max_sentence_delta=max(delta), mean_sentence_delta=mean(delta), max_token_delta=max(token_delta))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--val-only", action="store_true", required=True)
    for key in ("replay", "out", "qwen-w4e8", "qwen-w8"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    args.out.mkdir(parents=True)
    runner = Runner(args.replay, "cpu", val_only=args.val_only, runtime={"threads": 4})
    languages, identity = language(args)
    speech, index = synthetic(args.out)
    results = {
        "split": "val",
        "threads": 4,
        "binary_sha256": runner.binary_sha256,
        "warmups": 1,
        "repeats": 5,
        "small_index": index,
        "qwen_revision": identity[1],
        "qwen_index": identity[0],
    }
    results["small"] = measure(runner, args.out, speech, index, qwen=False)
    results["qwen"] = measure(runner, args.out, languages, identity[0], qwen=True)
    write_json(args.out / "summary.json", results)
    print(args.out / "summary.json")


if __name__ == "__main__":
    main()
