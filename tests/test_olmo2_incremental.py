"""OLMo-2 CPU oracles and validation-only replay of the Swift JSONL scorer.

Run pytest without weights. The CLI at the bottom also checks a real frozen
C_v32 replay, using only train labels to select the word penalty.
"""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "results/paper1"
WORK = PAPER / "wer2_causal_ecausal_v32crm_soup/_causal_work"
INDEX = "bc7c6edc8f21d94bc0191062d2f3bcfe5c10c4f7b05fab462b8f3aa3b2dc10f4"


def rms(x, w):
    return x * (np.mean(x * x, axis=-1, keepdims=True) + 1e-6) ** -0.5 * w


def rotary(x, pos):
    half = x.shape[-1] // 2
    phase = np.asarray(pos, dtype=x.dtype)[..., None, None] * np.power(
        np.array(500000, dtype=x.dtype), -np.arange(half, dtype=x.dtype) / half
    )
    a, b = np.split(x, 2, axis=-1)
    return np.concatenate((a * np.cos(phase) - b * np.sin(phase),
                           b * np.cos(phase) + a * np.sin(phase)), axis=-1)


def log_softmax(x):
    shifted = x - x.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


class TinyOlmo:
    """Untied head, full-projection QK norms and both post-residual branches."""

    def __init__(self, dtype):
        rng = np.random.default_rng(454)
        d, ff, vocab = 32, 64, 43

        def weight(*shape):
            return rng.normal(0, 0.12, shape).astype(dtype)

        self.embed, self.head, self.norm = weight(vocab, d), weight(d, vocab), 1 + weight(d)
        self.layers = [
            (weight(d, 3 * d), 1 + weight(d), 1 + weight(d), weight(d, d), weight(d),
             weight(d, ff), weight(d, ff), weight(ff, d), weight(d)) for _ in range(3)
        ]

    def flat(self, ids):
        """Independent dense, lower-triangular attention for one whole sentence."""
        x = self.embed[list(ids[:-1])]
        n = len(x)
        if not n:
            return np.empty(0, dtype=x.dtype)
        for proj, qw, kw, out, post, gate, up, down, ffpost in self.layers:
            q, k, v = np.split(x @ proj, 3, axis=-1)
            q = rotary(rms(q, qw).reshape(n, 4, 8), np.arange(n))
            k = rotary(rms(k, kw).reshape(n, 4, 8), np.arange(n))
            logits = np.einsum("thd,shd->hts", q, k) / math.sqrt(8)
            logits[:, np.triu_indices(n, 1)[0], np.triu_indices(n, 1)[1]] = -np.inf
            y = np.einsum("hts,shd->thd", np.exp(log_softmax(logits)), v.reshape(n, 4, 8))
            x += rms(y.reshape(n, -1) @ out, post)
            g = x @ gate
            x += rms(((g / (1 + np.exp(-g))) * (x @ up)) @ down, ffpost)
        return log_softmax(rms(x, self.norm) @ self.head)[np.arange(n), list(ids[1:])]

    def step(self, token, parent):
        """Evaluate exactly one new node. All ancestors remain immutable."""
        x = self.embed[token]
        kv = []
        depth = 0 if parent is None else len(parent[0][0][0])
        for layer, (proj, qw, kw, out, post, gate, up, down, ffpost) in enumerate(self.layers):
            q, k, v = np.split(x @ proj, 3)
            q = rotary(rms(q, qw).reshape(4, 8), depth)
            k = rotary(rms(k, kw).reshape(4, 8), depth)
            keys, values = ([], []) if parent is None else parent[0][layer]
            keys, values = keys + [k], values + [v.reshape(4, 8)]
            kv.append((keys, values))
            # Same reverse traversal and running softmax used on Metal.
            peak, mass, accum = -np.inf, 0, 0
            for key, value in zip(reversed(keys), reversed(values), strict=True):
                s = (q * key).sum(axis=-1, keepdims=True) / math.sqrt(8)
                mx = np.maximum(peak, s)
                a, b = np.exp(peak - mx), np.exp(s - mx)
                mass, accum, peak = mass * a + b, accum * a + value * b, mx
            x = x + rms((accum / mass).ravel() @ out, post)
            g = x @ gate
            x = x + rms((g / (1 + np.exp(-g)) * (x @ up)) @ down, ffpost)
        return kv, log_softmax(rms(x, self.norm) @ self.head)


class Prefix:
    def __init__(self, lm):
        self.lm = lm
        self.reset()

    def reset(self):
        self.ids, self.boundary, self.terms = (), None, []

    def run(self, paths, advance=0):
        if any(path[:len(self.ids)] != self.ids for path in paths):
            self.reset()
        n = len(self.ids)
        assert all(p[:advance] == paths[0][:advance] and advance < len(p) for p in paths)
        trie, results = {}, []
        for path in paths:
            parent, terms = self.boundary, self.terms.copy()
            if n and len(path) > n:
                terms.append(parent[1][path[n]])
            for i in range(n, len(path) - 1):
                key = path[:i + 1]
                if key not in trie:
                    trie[key] = self.lm.step(path[i], parent)
                parent = trie[key]
                terms.append(parent[1][path[i + 1]])
            results.append(np.asarray(terms))
        if advance > n:
            self.ids = paths[0][:advance]
            self.boundary = trie[self.ids]
            self.terms = list(results[0][:advance - 1])
        return results, n, len(trie)


@pytest.mark.parametrize("dtype,atol", [(np.float64, 1e-13), (np.float32, 1e-5)])
@pytest.mark.parametrize("length", [1, 4, 17, 67])
def test_trie_and_live_prefix(dtype, atol, length):
    lm = TinyOlmo(dtype)
    prefix = tuple(range(1, 11)) * 7
    prefix = prefix[:length]
    session = Prefix(lm)
    paths = [prefix + tail for tail in [(2,), (2, 3, 4), (5, 6), (2, 3, 4)]]
    prior = None
    for target in sorted({1, max(1, length // 2), length}):
        got, hit, nodes = session.run(paths, target)
        assert hit == (prior or 0)
        assert nodes == length - hit + 3
        for path, values in zip(paths, got, strict=True):
            assert values.dtype == dtype
            np.testing.assert_allclose(values, lm.flat(path), rtol=0, atol=atol)
        prior = target
    # Cached boundary can predict a single final token with zero new nodes.
    result, hit, nodes = session.run([paths[0]])
    assert (hit, nodes) == (length, 0)
    np.testing.assert_array_equal(result[0], got[0])
    # A shorter alternative, suffix removal, a new fork and a same-length rewrite.
    for path in [prefix, prefix + (6, 5, 4), (42,) + prefix[1:] + (7, 9)]:
        result, hit, _ = session.run([path])
        assert hit == (0 if path[0] == 42 else length)
        np.testing.assert_allclose(result[0], lm.flat(path), rtol=0, atol=atol)
    session.reset()
    assert session.run(paths)[1] == 0


@pytest.mark.parametrize("dtype,atol", [(np.float64, 1e-13), (np.float32, 1e-5)])
def test_real_width_qk_norm_and_full_rotary(dtype, atol):
    rng = np.random.default_rng(57)
    x = rng.normal(size=2048).astype(dtype)
    x[:128] *= 4
    gain = rng.uniform(0.1, 1.5, size=2048).astype(dtype)
    normalized = rms(x, gain).reshape(16, 128)
    assert not np.allclose(normalized, rms(x.reshape(16, 128), gain.reshape(16, 128)))
    rotated = rotary(normalized, 19)
    # Complex multiplication independently checks the half-split pairing.
    z = normalized[:, :64] + 1j * normalized[:, 64:]
    expected = z * np.exp(19j * 500000.0 ** (-np.arange(64) / 64))
    np.testing.assert_allclose(rotated, np.c_[expected.real, expected.imag], atol=atol, rtol=0)


def unpack_tile_rows(packed, cols, bits):
    """Invert the SIMD lane permutation independently of the linear reader."""
    tiles = packed.reshape(-1, 272 if bits == 8 else 160)
    codes = tiles[:, :32 * bits]
    if bits == 4:
        codes = np.stack((codes & 15, codes >> 4), axis=-1)
    raw = codes.reshape(-1, cols // 32, 2, 2, 4, 2, 4, 2)
    raw = raw.transpose(0, 3, 5, 7, 1, 6, 2, 4).reshape(-1, cols)
    if bits == 4:
        raw = raw[:, ::2] | (raw[:, 1::2] << 4)
    params = tiles[:, 32 * bits:].reshape(-1, cols // 32, 4, 8 // bits, 2, 2)
    return raw.ravel(), params.transpose(0, 2, 4, 1, 3, 5).ravel()


@pytest.mark.parametrize("bits", [4, 8])
def test_layout_roundtrip(bits, monkeypatch):
    import torch

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from export_olmo2_metal import pack

    # Non-square, multiple row and column blocks, and a constant quantization group.
    w = torch.randn((24, 96), generator=torch.Generator().manual_seed(71))
    w[0, :32] = 0.25
    codes, params = unpack_tile_rows(pack.pack_matrix(w, bits), w.shape[1], bits)
    np.testing.assert_array_equal(np.concatenate((codes, params)), pack.pack_linear(w, bits))


def test_day_sign_flip_counts_whole_days():
    # Two edits on the same day share one sign. A third day with a zero
    # difference doubles both exact counts, leaving the probability unchanged.
    assert sign_flip([1, 1, 2, 0], [0, 0, 0, 0], [1, 1, 2, 3]) == 0.5


def verify_packs(root):
    for precision in ["W8", "W4E8"]:
        blobs = []
        for suffix in ["", "-linear"]:
            directory = root / ("OLMo2-1B-" + precision + suffix)
            m = json.loads((directory / "olmo2_manifest.json").read_bytes())
            if m["schema"] != 2 or m["split"] != "val" or m["val_index_sha256"] != INDEX:
                raise ValueError("Wrong OLMo pack")
            blob = np.memmap(directory / "olmo2_weights.bin", dtype=np.uint8, mode="r")
            tok = (directory / "olmo2_tokenizer.json").read_bytes()
            if len(blob) != m["weightBytes"] or hashlib.sha256(blob).hexdigest() != m["weightSHA256"] or (
                hashlib.sha256(tok).hexdigest() != m["tokenizerSHA256"]
            ):
                raise ValueError("Bad pack checksum")
            blobs.append((m, blob))
        (simd, a), (linear, b) = blobs
        if (simd["layout"], linear["layout"]) != ("metal_simd", "linear") or simd["tensors"] != linear["tensors"]:
            raise ValueError("Incompatible tensor descriptors")
        for key, t in simd["tensors"].items():
            off, size, bits = t["offset"], t["bytes"], t["bits"]
            if not bits:
                np.testing.assert_array_equal(a[off:off + size], b[off:off + size])
                continue
            rows, cols = t["rows"], t["cols"]
            pc, pp = off, off + rows * cols * bits // 8
            stride = size // rows
            for r in range(0, rows, 1024):
                start, stop = off + stride * r, off + stride * min(rows, r + 1024)
                codes, params = unpack_tile_rows(a[start:stop], cols, bits)
                if not np.array_equal(codes, b[pc:pc + len(codes)]) or not np.array_equal(
                    params, b[pp:pp + len(params)]
                ):
                    raise ValueError(f"Layout discrepancy in {key} at row {r}")
                pc += len(codes)
                pp += len(params)
            if pp != off + size:
                raise ValueError("Wrong parameter plane size")
        print(precision, len(simd["tensors"]), "matching tensors")


def verify_live(outputs):
    errors = {}
    for name in ["OLMo2-1B-W8", "OLMo2-1B-W4E8", "Qwen35-2B-Base-W8"]:
        path = outputs / f"{name}-live.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        if len(rows) != 713 or {r["id"] for r in rows} != {f"val-{i}" for i in range(713)}:
            raise ValueError("Incomplete or duplicated validation stream")
        words = sum(r["words"] for r in rows)
        if words != 4675 or any(not r["ms"] for r in rows):
            raise ValueError("Incomplete live observations")
        ordered = sorted(rows, key=lambda r: int(r["id"].split("-")[1]))
        errors[name] = np.array([r["edits"] for r in ordered])
        edits = int(errors[name].sum())
        print(name, "displayed edits", edits, words, 100 * edits / words, "pending", sum(r["pending"] for r in rows))
        for field in ["ms", "lmMs"]:
            values = np.array([v for r in rows for v in r[field]])
            if not len(values) or not np.isfinite(values).all() or np.min(values) < 0:
                raise ValueError("Invalid timing trace")
            print(field, len(values), "p50/p95", np.percentile(values, [50, 95]), "max", values.max())
    _, cases = frozen_cases()
    days = [d for _, _, d in cases[-713:]]
    baseline = errors.pop("Qwen35-2B-Base-W8")
    for model, e in errors.items():
        print(model, "improved, worsened, p", sum(e < baseline), sum(e > baseline), sign_flip(e, baseline, days))


def verify_tokenization(snapshot, outputs, cases):
    import re

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    count = 0
    lines = (outputs / "ids.jsonl").read_text().splitlines()
    for line, (texts, _, _) in zip(lines, cases, strict=True):
        for t, ids in zip(texts, json.loads(line)["ids"], strict=True):
            body = re.sub(r"(?<![A-Za-z])i(?![A-Za-z])", "I", t.strip())
            if body[:1].isascii():
                body = body[:1].upper() + body[1:]
            expected = [100257] + tok.encode(body, add_special_tokens=False).ids
            if body:
                expected += tok.encode(".", add_special_tokens=False).ids
            if ids != expected:
                raise ValueError(f"Tokenizer discrepancy: {t!r}")
            count += 1
    print(count, "candidate tokenizations matched")


def frozen_cases():
    """Admit only C32 from the archive whose C checkpoint is v3.2."""
    meta = json.loads((WORK / "cohort.json").read_bytes())
    if not meta["val_only"] or meta["manifest"]["val_index_sha256"] != INDEX:
        raise ValueError("Expected the T15 validation cohort")
    cases = {}
    for shard in range(8):
        info = json.loads((WORK / f"model-{shard}.json").read_bytes())
        if info["models"]["C"] != "0c656a03497af458019f42b6c872f19f6fce0605e1d9cd4485fa8198199c0242":
            raise ValueError("Expected C_v32")
        for row in map(json.loads, (WORK / f"shard-{shard}.jsonl").read_text().splitlines()):
            key = row["split"], row["trial"]
            if key[0] not in ("train", "val") or key in cases or row["signature"] != info["signature"]:
                raise ValueError("Unexpected shard")
            groups = {}
            for i in row["beam"]["C32"]:
                text = row["texts"][i]
                if text:
                    groups.setdefault(text, {}).setdefault(tuple(row["paths"][i]), i)
            lp = row["lp"]
            acoustic = []
            for paths in groups.values():
                best = max(paths.values(), key=lp["C"].__getitem__)
                acoustic.append(np.logaddexp.reduce([lp["C"][i] for i in paths.values()]) - 0.22 * lp["bg"][best])
            cases[key] = (list(groups), np.asarray(acoustic), row["day"])
    order = [("train", i) for i in meta["calibration"]] + [("val", i) for i in range(713)]
    if set(order) != cases.keys() or len(order) != 1924 or len(meta["seen_ids"]) != 81:
        raise ValueError("Incomplete cohort")
    return meta, [cases[k] for k in order]


def sign_flip(errors, baseline, days):
    delta = Counter()
    for day, e, b in zip(days, errors, baseline, strict=True):
        delta[day] += int(e - b)
    observed = abs(sum(delta.values()))
    counts = {0: 1}
    for d in delta.values():
        updated = Counter()
        for total, n in counts.items():
            updated[total + d] += n
            updated[total - d] += n
        counts = updated
    return sum(n for total, n in counts.items() if abs(total) >= observed) / (1 << len(delta))


def evaluate(meta, cases, outputs):
    import editdistance

    qwen = PAPER / "wer2_causal_ecausal_w8/_phase0_work/w8.jsonl"
    stock = {r["key"]: r["lp"] for r in map(json.loads, qwen.read_text().splitlines())}
    cache = json.loads((PAPER / "wer2_wave6b_lm/lm_caches/olmo2_1b.json").read_bytes())
    if not cache["val_only"] or cache["sent_prefix_ids"] != [100257]:
        raise ValueError("Wrong OLMo reference")
    bf16 = cache["text_scores"]
    names = ["stock", "W8", "W4E8"]
    scores = [[np.array([stock[t] for t in texts]) for texts, _, _ in cases]]
    for name in names[1:]:
        rows = (outputs / f"OLMo2-1B-{name}-v32.jsonl").read_text().splitlines()
        scores.append([])
        for line, (texts, _, _) in zip(rows, cases, strict=True):
            row = np.asarray(json.loads(line)["scores"])
            if row.shape != (len(texts),) or not np.isfinite(row).all():
                raise ValueError("Missing/nonfinite Metal result")
            scores[-1].append(row)

    def errors(index, ref, tables, grid):
        texts, base, _ = cases[index]
        words = [t.split() for t in texts]
        costs = np.array([editdistance.eval(t, ref.split()) for t in words])
        dist = np.array([[editdistance.eval(a, b) for b in words] for a in words])
        penalty = np.outer(grid, list(map(len, words)))
        result = []
        for table in tables:
            logits = base + 0.6 * table[index] - penalty
            posterior = np.exp(logits - logits.max(axis=1, keepdims=True))
            risk = posterior @ dist
            # Stable posterior order breaks edit-risk ties.
            mbr = np.where(risk == risk.min(axis=1, keepdims=True), logits, -np.inf).argmax(axis=1)
            result.append([costs[logits.argmax(axis=1)], costs[mbr]])
        return np.array(result)

    # Minimize train MBR edits. Resolve ties by distance to the fixed setting,
    # then smaller penalty. Freeze before reading validation references.
    grid = np.arange(41) / 20
    train = sum(errors(i, meta["cal_labels"][str(trial)], scores, grid)
                for i, trial in enumerate(meta["calibration"]))
    selected = [min(range(len(grid)), key=lambda j: (cost[1, j], abs(j - 20), j)) for cost in train]
    print("Train MBR (fixed, selected, penalty)", [(int(c[1, 20]), int(c[1, j]), grid[j].item())
                                                  for c, j in zip(train, selected, strict=True)])
    wave = json.loads((PAPER / "wave4_accuracy_ablations.json").read_bytes())
    if not wave["val_only"] or wave["cohort"]["split"] != "val":
        raise ValueError("Wrong references")
    refs = [r["text"][0] for r in wave["ledger"]["trials"]]
    days = [d for _, _, d in cases[-713:]]
    unseen = ~np.isin(np.arange(713), meta["seen_ids"])
    counts = np.array([len(r.split()) for r in refs])
    if len(refs) != 713 or counts.sum() != 4675 or len(set(days)) != 41 or unseen.sum() != 632:
        raise ValueError("Wrong denominators")
    scores.append([None] * len(meta["calibration"]) +
                  [np.array([bf16[t] for t in texts]) for texts, _, _ in cases[-713:]])
    names.append("BF16")
    selected.append(20)
    result = np.stack([errors(i, ref, scores, grid[[20, *selected]])
                       for i, ref in enumerate(refs, len(meta["calibration"]))], axis=-1)
    print("Validation", counts.sum(), "unseen", counts[unseen].sum())
    for k, name in enumerate(names):
        for setting, col in [("fixed", 0), ("train", k + 1)]:
            if name == "BF16" and setting == "train":
                continue
            for rule, e in enumerate(result[k, :, col]):
                print(name, setting, ["MAP", "MBR"][rule], int(e.sum()), int(e[unseen].sum()),
                      sign_flip(e, result[0, rule, 0], days), sign_flip(e, result[0, rule, 1], days))
        if name in ("W8", "W4E8"):
            unique = {}
            for (texts, _, _), values in zip(cases[-713:], scores[k][-713:], strict=True):
                for t, v in zip(texts, values, strict=True):
                    if t in unique and unique[t] != v:
                        raise ValueError("Batch-dependent score")
                    unique[t] = v
            y = np.array([bf16[t] for t in unique])
            x = np.array(list(unique.values()))
            delta = x - y
            print(name, len(x), "signed, MAE, p50/95/99/max, r", delta.mean(), abs(delta).mean(),
                  np.percentile(abs(delta), [50, 95, 99, 100]), np.corrcoef(x, y)[0, 1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-only", required=True, action="store_true")
    parser.add_argument("--verify-packs", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--tokenizer-snapshot", type=Path)
    parser.add_argument("--emit", choices=["score", "bench"])
    parser.add_argument("--outputs", type=Path, default=ROOT / "mobile/iphone_causal_bci/.inputs/olmo-verify")
    args = parser.parse_args()
    if args.verify_packs:
        verify_packs(ROOT / "mobile/iphone_causal_bci/.inputs")
        raise SystemExit(0)
    if args.live:
        verify_live(args.outputs)
        raise SystemExit(0)
    metadata, cases = frozen_cases()
    if args.tokenizer_snapshot:
        verify_tokenization(args.tokenizer_snapshot, args.outputs, cases)
    elif args.emit:
        batches = [t for t, _, _ in cases]
        if args.emit == "bench":
            batches = [batches[-713 + i][:16] for i in np.linspace(0, 712, 51, dtype=int)]
        for batch in batches:
            print(json.dumps(batch))
    else:
        evaluate(metadata, cases, args.outputs)
