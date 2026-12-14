"""Pool arrival timings and verify matching full-pack Studio runs.

Run on the JSONL files from ConversationMetalTests --val-only --audit.
The 36 long trials are a subset of validation. Source-only controls and
additional conversation timelines are excluded from the 771 pack totals.
"""
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, quantiles


def summarize(rows):
    """Use total edits / total words and the same linear percentiles as Studio."""
    n = sum(row["words"] for row in rows)
    ms = [v for row in rows for v in row["ms"]]
    counters = ("displayed", "released", "turns", "pending", "quietWakes", "listeningWakes",
                "quietWords", "quietLate", "quietEarly", "quietEdits", "quietRetracted",
                "listeningWords", "carryover", "caps", "rollovers", "refreshes")
    counts = {key: sum(row[key] for row in rows) for key in counters}
    scores = {key + "WER": 100 * counts[key] / n if n else None for key in ("displayed", "released")}

    def over_budget(speed):
        return sum(t > min(16, r["bins"] - i * 16) * 20 / speed
                   for r in rows for i, t in enumerate(r["ms"]))

    return {
        "takes": len(rows), "words": n, **counts, **scores,
        "early": sum(bool(r["earlyBins"]) for r in rows),
        "earlyStops": Counter(stop for r in rows for end, stop in zip(r["endBins"], r["stops"])
                              if end in r["earlyBins"]),
        "matchedTails": sum(r["tailMatched"] for r in rows) if rows[0]["group"] == "splice" else None,
        "multipleTurns": sum(r["turns"] + r["pending"] > 1 for r in rows),
        "empty": sum(bool(r["words"]) and not (r["turns"] or r["pending"]) for r in rows),
        "ends": Counter(end for r in rows for end in r["stops"]),
        "maxTokens": max(r["maxTokens"] for r in rows), "chunks": len(ms),
        "p50": median(ms), "p95": quantiles(ms, n=100, method="inclusive")[94],
        "maximum": max(ms), "over320": sum(t > 320 for t in ms),
        "overRecordingBudget": over_budget(1), "overFastBudget": over_budget(1.5),
    }


def runs(path, *, paired):
    with path.open() as stream:
        rows = [json.loads(line) for line in stream]
    if not paired:
        yield str(path), rows
        return
    if not rows or len(rows) % 2:
        raise ValueError(f"Missing a paired take in {path}")
    for i in range(0, len(rows), 2):
        a, b = rows[i:i+2]
        if ([a["beam"], b["beam"]] != ([1, 3] if i % 4 == 0 else [3, 1]) or
                any(a[k] != b[k] for k in ("id", "threshold", "extended"))):
            raise ValueError(f"Expected alternating, matched Greedy and Beam-3 takes in {path} at line {i+1}")
    for beam in (1, 3):
        yield f"{path}#beam{beam}", [r for r in rows if r["beam"] == beam]


def audit(path, rows, *, scenes_only):
    modes = {(r["checkpoint"], r["beam"], r["threshold"], r["extended"]) for r in rows}
    if len(modes) != 1 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"{path} contains empty, mixed or duplicate cases")
    digest, width, gate, extended = modes.pop()
    if (digest != "de1ec049977a1040403bc26a1a8bda082ed725f8d427dba1d3470174fa6bf49b" or
            width not in (1, 3) or gate not in (0.35, 0.0013289451599121096) or
            not isinstance(extended, bool)):
        raise ValueError(f"Unexpected Studio model or settings in {path}")
    expected = {"validation": 713, "attempt": 7, "silence": 42, "listening": 9,
                "sourcePause": 27, "preset": 4, "random": 100, "joinedSameDay": 18,
                "joinedMixed": 10, "endurance": 1}
    if scenes_only:
        del expected["validation"]
    elif any(r["group"] == "recordedRest" for r in rows):
        expected = {"recordedRest": 713, "isolatedRest": 7}
    elif any(r["group"] == "fullSentences" for r in rows):
        expected = {"fullSentences": 356, "splice": 36,
                    **{f"pause{n}": 41 for n in (75, 150, 250, 400, 500)}}
    elif any(r["group"] == "randomCoverage" for r in rows):
        expected = {"randomCoverage": len(rows)}
        seen = set()
        for r in rows:
            pair = {b.partition("/")[0] for b in r["blocks"] if b.startswith("val-")}
            if len(pair) != 2 or pair <= seen:
                raise ValueError(f"Expected a newly covered trial in {path}, {r['id']}")
            seen.update(pair)
        if len(seen) != 703 or not seen <= {f"val-{i}" for i in range(713)}:
            raise ValueError(f"Incomplete random coverage in {path}")
    if Counter(r["group"] for r in rows) != expected:
        raise ValueError(f"Incomplete or unexpected case groups in {path}")
    source = {r["id"].removeprefix("source-"): r for r in rows if r["group"] == "sourcePause"}
    group = defaultdict(list)
    pairing = []
    for r in rows:
        if (r["split"] != "val" or r["bins"] < 1 or len(r["ms"]) != (r["bins"] + 15) // 16 or
                sum(int(b.rsplit("/", 1)[1]) for b in r["blocks"]) != r["bins"] or
                not all(math.isfinite(t) and t >= 0 for t in r["ms"]) or
                not set(r["earlyBins"]) <= set(r["endBins"]) or
                any(not 0 < end <= r["bins"] for end in r["endBins"]) or
                not set(r["stops"]) <= {"EOS", "Quiet tail"} or
                sum(r[k] for k in ("quietLate", "quietEarly", "quietEdits", "quietRetracted")) != r["quietWords"] or
                len(r["wakeEvents"]) != r["quietWakes"] + r["listeningWakes"] or
                len(r["stops"]) != len(r["endBins"]) or r["turns"] != len(r["endBins"])):
            raise ValueError(f"Invalid case in {path}, {r['id']}")
        pairing.append(tuple(r[k] for k in ("checkpoint", "id", "group", "words", "bins", "blocks")))
        key = r["group"]
        group[key].append(r)
        if key == "validation" and r["bins"] > 1488:
            group["long"].append(r)
        if key in ("silence", "listening"):
            group["controls"].append(r)
            group["originalControls"].append(source.get(r["id"], r))
        if key in ("validation", "attempt", "silence", "listening"):
            group["controlsAndAttempts" if scenes_only else "pack"].append(r)
        if key in ("joinedSameDay", "joinedMixed", "endurance"):
            group["joined"].append(r)
    for name, rest_bins in (("validation", 0), ("recordedRest", 500)):
        if name in group and ({r["id"] for r in group[name]} != {f"val-{i}" for i in range(713)} or
                              sum(r["words"] for r in group[name]) != 4675 or
                              sum(r["bins"] - rest_bins > 1488 for r in group[name]) != 36):
            raise ValueError(f"Unexpected trial inventory for {name} in {path}")
    if "fullSentences" in group:
        sentences = group["fullSentences"]
        ids = [b.split("/")[0] for r in sentences for b in r["blocks"] if b.startswith("val-")]
        if (len(ids) != 713 or set(ids) != {f"val-{i}" for i in range(713)} or
                sum(r["words"] for r in sentences) != 4675):
            raise ValueError(f"Unpaired full-sentence coverage in {path}")
    if not source.keys() <= {r["id"] for r in group.get("silence", [])}:
        raise ValueError(f"Unpaired source pause in {path}")
    result = dict(checkpoint=digest, beam=width, threshold=gate, extended=extended,
                  groups={name: summarize(values) for name, values in group.items()})
    return pairing, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-only", action="store_true", required=True)
    parser.add_argument("--scenes-only", action="store_true", help="Expect runs with solo T15 sentences omitted")
    parser.add_argument("--paired-search", action="store_true", help="Expect alternating matched search pairs")
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    reference, results = None, {}
    for path in args.runs:
        for name, rows in runs(path, paired=args.paired_search):
            pairing, result = audit(name, rows, scenes_only=args.scenes_only)
            if reference is not None and pairing != reference:
                parser.error(f"Recording, cut, order or checkpoint mismatch in {name}")
            reference = pairing
            results[name] = result
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
