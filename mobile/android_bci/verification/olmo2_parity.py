"""Prepare or inspect local OLMo validation replay. Does not load neural data."""

import argparse
import json
from pathlib import Path
from statistics import correlation, mean

WEIGHTS = {
    "W8": "eb236cc95ba9d581e8fd52818445d5b566e509e75286628b318966d3da868f0c",
    "W4E8": "a41b79098b5495f25a71aa1e2a6ec009c917f1e3cfcecb09ecf3c7f80b3b2f2c",
}

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT.parent / "iphone_causal_bci/.inputs"
INDEX = "bc7c6edc8f21d94bc0191062d2f3bcfe5c10c4f7b05fab462b8f3aa3b2dc10f4"


def read(name):
    fixture = INPUTS / "olmo-verify" / name
    return [json.loads(line) for line in fixture.read_text().splitlines()]


def flat(rows):
    return [x for row in rows for x in row]


def percentile(values, q):
    values = sorted(values)
    p = (len(values) - 1) * q
    i = int(p)
    return values[i] + (values[i + 1] - values[i]) * (p - i)


def diff(a, b):
    return [abs(x - y) for x, y in zip(a, b, strict=True)]


def compare(label, a, b):
    d = diff(a, b)
    print(
        label, "MAE, median, p95, max, r",
        mean(d), percentile(d, 0.5), percentile(d, 0.95), max(d), correlation(a, b),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-only", action="store_true", required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "target/olmo")
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    batches = read("v32bench.jsonl")
    indices = [i * 712 // 50 for i in range(51)]
    val = read("v32.jsonl")[-713:]
    if batches != [val[i][:16] for i in indices] or any(len(b) != 16 for b in batches):
        raise ValueError("Expected the 51 frozen validation batches")
    texts = flat(batches)
    expected_ids = read("ids.jsonl")[-713:]
    lengths = [len(seq) - 1 for i in indices for seq in expected_ids[i]["ids"][:16]]
    if args.prepare:
        args.out.mkdir(parents=True, exist_ok=True)
        corpus = dict(split="val", val_index_sha256=INDEX, format="sentPeriod", candidates=texts)
        (args.out / "val51.json").write_text(json.dumps(corpus))
        return
    if json.loads((args.out / "val51.json").read_bytes())["candidates"] != texts:
        raise ValueError("The replay corpus differs from the frozen candidates")
    cache = ROOT.parents[1] / "results/paper1/wer2_wave6b_lm/lm_caches/olmo2_1b.json"
    bf = json.loads(cache.read_bytes())
    if not bf["val_only"] or bf["model_key"] != "olmo2_1b":
        raise ValueError("Expected OLMo-2 BF16 validation cache")
    for precision in ("W8", "W4E8"):
        model = "OLMo2-1B-" + precision
        stock = read(model + "-v32.jsonl")[-713:]
        metal = flat(stock[i]["scores"][:16] for i in indices)
        bench = flat(row["scores"] for row in read(model + "-v32bench.jsonl"))
        if metal != bench:
            raise ValueError("Metal validation and benchmark selections differ")
        print(precision, "Metal batch max", max(diff(metal, bench)))
        scores, tokens = [], []
        for backend in ("cpu", "vulkan"):
            stem = args.out / f"{backend}-{precision}"
            report = json.loads(stem.with_suffix(".json").read_bytes())
            if (
                report["split"] != "val"
                or report["val_index_sha256"] != INDEX
                or report["backend"] != backend
                or report["format"] != "sentPeriod"
                or report["weight_sha256"] != WEIGHTS[precision]
                or report["threads"] != 4
                or list(map(len, report["token_scores"])) != lengths
            ):
                raise ValueError("Wrong replay report")
            scores.append(report["scores"])
            tokens.append(flat(report["token_scores"]))
            if len(scores[-1]) != len(texts) or len(report["incremental_batches"]) != 51:
                raise ValueError("Incomplete replay")
            print(
                backend, len(tokens[-1]), "scored tokens, mean cache hits",
                mean(row["cache_hit_tokens"] for row in report["incremental_batches"][1:]),
            )
            if any(row["memo_hit"] or row["count"] != 16 for row in report["incremental_batches"]):
                raise ValueError("Expected independent turn-end calls")
            timing = report["mode_timings"]
            combined = [
                x + y
                for x, y in zip(
                    timing["prefill"]["chunk_ms"][1:],
                    timing["incremental"]["chunk_ms"][1:],
                    strict=True,
                )
            ]
            print("prefill + incremental", *(round(percentile(combined, q), 2) for q in (0.5, 0.95)))
            for mode in ("flat", "incremental"):
                paths = report[mode + "_token_scores"]
                if list(map(len, paths)) != list(map(len, report["token_scores"])):
                    raise ValueError("Token lengths changed")
                ds = max(diff(scores[-1], report[mode + "_scores"]))
                dt = max(diff(tokens[-1], flat(paths)))
                print(mode, "sentence/token max", ds, dt)
                if max(ds, dt) > 1e-5:
                    raise ValueError("Within-backend parity failure")
            for mode, timing in report["mode_timings"].items():
                ms = timing["chunk_ms"][1:]
                if len(ms) != 50:
                    raise ValueError("Expected 50 warm timings")
                print(mode, *(round(percentile(ms, q), 2) for q in (0.5, 0.95)))
            lines = stem.with_suffix(".time").read_text().splitlines()
            peak, = [int(line.split()[0]) for line in lines if "maximum resident set size" in line]
            print("Peak MiB", peak / 2**20)
            compare("vs Metal", scores[-1], metal)
            compare("vs BF16", scores[-1], [bf["text_scores"][s] for s in texts])
        compare("CPU vs Vulkan", *scores)
        compare("CPU vs Vulkan tokens", *tokens)


if __name__ == "__main__":
    main()
