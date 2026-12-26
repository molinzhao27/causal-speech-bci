#!/usr/bin/env python3
"""Convert a local Qwen3.5 Metal pack to Android linear layout without requantizing.

Every output row block is read back and compared bit-for-bit with the iOS
dequantizer. Only a bounded panel of complete 8-row tiles is resident at once,
including both 248,320-row vocabulary matrices on Qwen3.5-9B.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(ROOT / "scripts"),
    str(ROOT / "mobile/iphone_causal_bci/Verification"),
    str(Path(__file__).resolve().parent),
]
import export_qwen35_metal as q35
from pack_io import check_hash, new_directory, read_json, verify_file, write_json
from qwen35_parity import unpack as unpack_metal

WEIGHTS = "qwen35_weights.bin"
TOKENIZER = "qwen35_tokenizer.json"
MANIFEST = "qwen35_manifest.json"
PANEL_ELEMENTS = 1 << 20


def panel_rows(cols, requested):
    """Bound even an oversized --chunk-rows to 1M weights, aligned to 8 rows."""
    return min(requested, max(8, PANEL_ELEMENTS // cols // 8 * 8))


def unswizzle(blob, bits, rows, cols):
    """Recover the original quantize() outputs, including signed zero and FP16 offsets."""
    tiles = np.frombuffer(blob, "u1").reshape(-1, {4: 160, 6: 224, 8: 272, 16: 512}[bits])
    meta = None
    if bits == 16:
        codes = tiles.view("<f2")
    else:
        raw = tiles[:, : bits * 32]
        if bits == 8:
            codes = raw
        else:
            lo = raw[:, :128]
            codes = np.stack((lo & 15, lo >> 4), -1).reshape(len(tiles), -1)
            if bits == 6:
                hi = raw[:, 128:, None] >> np.array([0, 2, 4, 6], np.uint8)
                codes |= ((hi & 3) << 4).reshape(len(tiles), -1)
        count = 1 if bits == 8 else 2
        meta = tiles[:, bits * 32 :].view("<f2").reshape(rows // 8, cols // 32, 4, count, 2)
        meta = meta.transpose(0, 2, 4, 1, 3).reshape(-1, count)
    codes = codes.reshape(rows // 8, cols // 32, 2, 2, 4, 2, 4, 2)
    return codes.transpose(0, 3, 5, 7, 1, 6, 2, 4).reshape(-1, 32), meta


def unpack_linear(blob, bits, rows, cols):
    """Independent coordinate-based reader for one complete schema-2 matrix."""
    if bits in (0, 16):
        return np.frombuffer(blob, "<f4" if bits == 0 else "<f2").reshape(rows, cols)
    if bits not in (4, 6, 8) or cols % 32:
        raise ValueError("Invalid Qwen3.5 matrix geometry")
    raw = np.frombuffer(blob, "u1")
    n = rows * cols * bits // 8
    if bits == 8:
        q = raw[:n].view("i1").reshape(-1, 32).astype("f4")
        return (q * raw[n:].view("<f2").reshape(-1, 1)).astype("<f2").reshape(rows, cols)
    groups = raw[:n].reshape(-1, 4 * bits)
    if bits == 4:
        q = np.empty((len(groups), 32), dtype="<f4")
        q[:, 0::2] = groups & 15
        q[:, 1::2] = groups >> 4
    else:
        # Read 16 adjacent bits including codes straddling two bytes at W6.
        # A sentinel byte handles the last one.
        offsets = np.arange(32) * bits
        lo = groups[:, offsets // 8].astype("u2")
        hi = np.pad(groups, ((0, 0), (0, 1)))[:, offsets // 8 + 1].astype("u2")
        q = (((lo | hi << 8) >> (offsets % 8).astype("u2")) & ((1 << bits) - 1)).astype("<f4")
    meta = raw[n:].view("<f2").reshape(-1, 2)
    q *= meta[:, :1]
    q += meta[:, 1:]
    return q.astype("<f2").reshape(rows, cols)


def _validate(entries, size):
    end = 0
    if not entries or "vocab" not in entries:
        raise ValueError("Missing Qwen3.5 tensors")
    for spec in sorted(entries.values(), key=lambda t: t["offset"]):
        start, length, r, c, b = (spec[k] for k in ("offset", "bytes", "rows", "cols", "bits"))
        if (
            any(type(x) is not int for x in (start, length, r, c, b))
            or b not in (0, *q35.BITS)
            or min(r, c) <= 0
            or start % 256
            or start < end
            or start + length > size
            or (b and (r % 8 or c % 32 or c > 65536))
        ):
            raise ValueError("Invalid or overlapping Qwen3.5 tensor range")
        expected = r * c * 4 if not b else r * c // 256 * {4: 160, 6: 224, 8: 272, 16: 512}[b]
        if expected != length:
            raise ValueError("Invalid Qwen3.5 tensor size")
        end = start + length


def validate_model(manifest):
    """Check a production pack before reading or staging multi-GB weights."""
    model = manifest["modelName"]
    cfg = q35.model_config(model)
    d, ff = cfg["hidden_size"], cfg["intermediate_size"]
    expected = {
        "hidden": d,
        "intermediate": ff,
        "vocabulary": q35.VOCAB,
        "layerTypes": cfg["layer_types"],
        "groupSize": 32,
    }
    if model in q35.LARGE_MODELS:
        expected.update(q35.head_metadata(cfg))
    for key, value in expected.items():
        if type(manifest.get(key)) is not type(value) or manifest[key] != value:
            raise ValueError(f"Wrong Qwen3.5 {key} for {model}")
    entries = manifest["tensors"]
    _validate(entries, manifest["weightBytes"])
    seen = set()

    def check(name, rows, cols, *, raw=False):
        entry = entries.get(name)
        if entry is None or (entry["rows"], entry["cols"], entry["bits"] == 0) != (rows, cols, raw):
            raise ValueError(f"Wrong Qwen3.5 tensor shape or precision for {name}")
        seen.add(name)

    check("vocab", q35.VOCAB, d)
    if not cfg["tie_word_embeddings"]:
        check("lm_head", q35.VOCAB, d)
    check("norm", 1, d, raw=True)
    k = cfg["linear_num_key_heads"] * cfg["linear_key_head_dim"]
    heads = cfg["linear_num_value_heads"]
    v = heads * cfg["linear_value_head_dim"]
    q = cfg["num_attention_heads"] * cfg["head_dim"]
    kv = cfg["num_key_value_heads"] * cfg["head_dim"]
    for i, kind in enumerate(cfg["layer_types"]):
        check(f"{i}.pre", 1, d, raw=True)
        check(f"{i}.post", 1, d, raw=True)
        if kind == "linear_attention":
            check(f"{i}.in", 2 * k + 2 * v, d)
            check(f"{i}.out", d, v)
            check(f"{i}.ab", 2 * heads, d, raw=True)
            check(f"{i}.conv", cfg["linear_conv_kernel_dim"], 2 * k + v, raw=True)
            check(f"{i}.gate", 1, 2 * heads + cfg["linear_value_head_dim"], raw=True)
        else:
            check(f"{i}.in", 2 * (q + kv), d)
            check(f"{i}.out", d, q)
            check(f"{i}.qk", 1, 2 * cfg["head_dim"], raw=True)
        check(f"{i}.ff", 2 * ff, d)
        check(f"{i}.down", d, ff)
    if seen != entries.keys():
        raise ValueError(f"Unexpected Qwen3.5 tensors: {sorted(entries.keys() - seen)}")


def _read(handle, offset, size):
    handle.seek(offset)
    block = handle.read(size)
    if len(block) != size:
        raise ValueError("Truncated Qwen3.5 pack")
    return block


def _blocks(source, entry, chunk_rows):
    r, c, bits = (entry[k] for k in ("rows", "cols", "bits"))
    stride = entry["bytes"] // r
    for start in range(0, r, chunk_rows):
        n = min(chunk_rows, r - start)
        data = _read(source, entry["offset"] + start * stride, n * stride)
        yield unswizzle(data, bits, n, c)


def _verify(source, target, entry, chunk_rows):
    base, rows, cols, bits = (entry[k] for k in ("offset", "rows", "cols", "bits"))
    stride = entry["bytes"] // rows
    codes = cols * bits // 8
    params = stride - codes
    for start in range(0, rows, chunk_rows):
        n = min(chunk_rows, rows - start)
        old = _read(source, base + start * stride, n * stride)
        data = _read(target, base + start * codes, n * codes)
        if params:
            data += _read(target, base + rows * codes + start * params, n * params)
        before = unpack_metal(old, bits, n, cols)
        after = unpack_linear(data, bits, n, cols)
        if not np.isfinite(after).all() or not np.array_equal(before.view("u2"), after.view("u2")):
            raise ValueError(f"Linear conversion failed bitwise verification at row {start}")


def convert(source, out, *, val_only, chunk_rows=128, val_index_sha256=None):
    if not val_only or chunk_rows <= 0 or chunk_rows % 8:
        raise ValueError("Use --val-only and a positive multiple of 8 rows")
    source = Path(source)
    old = read_json(source / MANIFEST)
    if (
        old.get("schema") != 1
        or old.get("layout", "metal_simd") != "metal_simd"
        or old.get("groupSize") != 32
        or old.get("split", "val") != "val"
    ):
        raise ValueError("Expected a schema=1 Metal validation pack")
    # Historical language-only packs predate the validation binding.
    index = check_hash(old.get("val_index_sha256", val_index_sha256 or q35.T15_VAL_INDEX_SHA256))
    if val_index_sha256 is not None and index != val_index_sha256:
        raise ValueError("Validation index mismatch")
    entries = old["tensors"]
    if old.get("modelName") in q35.SUPPORTED_MODELS:
        validate_model(old)
    else:
        # Small synthetic panels and historical anonymous layout fixtures.
        _validate(entries, old["weightBytes"])
    verify_file(source / TOKENIZER, old["tokenizerSHA256"])
    verify_file(source / WEIGHTS, old["weightSHA256"], old["weightBytes"])
    with new_directory(out) as root:
        shutil.copyfile(source / TOKENIZER, root / TOKENIZER)
        verify_file(root / TOKENIZER, old["tokenizerSHA256"])
        with (source / WEIGHTS).open("rb") as src, (root / WEIGHTS).open("w+b") as dst:
            writer = q35.Writer(dst, "linear")

            def copy_until(end):
                while dst.tell() < end:
                    writer.write(_read(src, dst.tell(), min(1 << 20, end - dst.tell())))

            for entry in sorted(entries.values(), key=lambda t: t["offset"]):
                copy_until(entry["offset"])
                end = entry["offset"] + entry["bytes"]
                if entry["bits"] == 0:
                    copy_until(end)
                    continue
                rows = panel_rows(entry["cols"], chunk_rows)
                writer.linear_blocks(_blocks(src, entry, rows), entry["bits"])
                if dst.tell() != end:
                    raise ValueError("Unexpected converted tensor size")
                _verify(src, dst, entry, rows)
                dst.seek(end)
            copy_until(old["weightBytes"])
        manifest = q35.linear_manifest(old, index)
        manifest["weightSHA256"] = writer.sha.hexdigest()
        verify_file(root / WEIGHTS, manifest["weightSHA256"], old["weightBytes"])
        write_json(root / MANIFEST, manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--val-only", required=True, action="store_true")
    parser.add_argument("--source", "--pack", "--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chunk-rows", type=int, default=128)
    parser.add_argument("--val-index-sha256", help="Override the T15 binding for an unbound legacy pack")
    args = parser.parse_args()
    manifest = convert(**vars(args))
    print(
        f"Verified {len(manifest['tensors'])} tensors, {manifest['weightBytes']:,} bytes, "
        f"SHA-256 {manifest['weightSHA256']}"
    )


if __name__ == "__main__":
    main()
