"""Resolve and validate replay inputs before either local execution or adb transfer."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pack_io import content_hash, member, read_json, sha256, validation, verify_file
from parity_metrics import require

KV_MODES = ("fp16", "q8_0", "q8_decoder", "q8_source", "q8_cross", "q8_cross_blocks", "q11_0")
MANIFESTS = {
    "sirloin": "bundle_manifest.json",
    "studio": "bundle_manifest.json",
    "fettuccine": "fettuccine_manifest.json",
    "qwen35": "qwen35_manifest.json",
}
PIPELINES = tuple(MANIFESTS)
NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]*")


def _input(root, name):
    path = member(root, name)
    require(
        path.is_file() and path == root.resolve() / name and ".." not in Path(name).parts,
        f"Missing file or indirect bundle member {name!r}",
    )
    return path


def _checked(root, name, digest, size=None):
    path = _input(root, name)
    verify_file(path, digest, size)
    return path


def load_pack(pipeline, root, index, *, val_only):
    require(val_only, "Expected --val-only")
    manifest_path = _input(root, MANIFESTS[pipeline])
    manifest = read_json(manifest_path)
    files = [manifest_path]
    if pipeline == "qwen35":
        # Original Apple language packs predate the validation binding. They
        # may only accompany an explicitly indexed validation corpus.
        if manifest.get("schema") != 1 or "split" in manifest or "val_index_sha256" in manifest:
            validation(manifest, index)
        require(
            (manifest["schema"], manifest.get("layout", "metal_simd")) in ((1, "metal_simd"), (2, "linear")),
            "Invalid Qwen schema or layout",
        )
        files.append(_checked(root, "qwen35_tokenizer.json", manifest["tokenizerSHA256"]))
        files.append(_checked(root, "qwen35_weights.bin", manifest["weightSHA256"], manifest["weightBytes"]))
    else:
        validation(manifest, index)
        offline = pipeline == "fettuccine"
        spec = manifest if offline else manifest["metal"]
        require(manifest["schema_version"] == (1 if offline else 3), "Unexpected speech pack schema")
        weights = "fettuccine_weights.bin" if offline else "metal_weights.bin"
        files.append(_checked(root, weights, spec["weight_sha256"], spec["weight_bytes"]))
        sidecars = {"tokenizer_meta.json", "fettuccine_sidecars.npz" if offline else "sink_states.npz"}
        if not offline or manifest["has_day_input"]:
            sidecars.add("day_affines.bin")
        require(set(spec["sidecar_sha256"]) == sidecars, "Unexpected sidecar set")
        for name in sorted(sidecars):
            files.append(_checked(root, name, spec["sidecar_sha256"][name]))
    return manifest, files


def recording(directory, trial, key, channels):
    """Read a declared trial only after validation split and index checks."""
    value = trial[key]
    shape = trial["num_bins"], channels
    require(type(shape[0]) is int and shape[0] > 0, "Expected positive recording length")
    path = None
    if isinstance(value, str):
        path = _input(directory, value)
        if key + "_sha256" in trial:
            verify_file(path, trial[key + "_sha256"])
        if path.suffix == ".npy":
            arr = np.load(path, allow_pickle=False, mmap_mode="r")
            require(arr.dtype in ("<f2", "<f4"), "Expected FP16 or FP32 recording")
        else:
            dtype = trial.get("dtype", "<f4")
            require(dtype in ("<f2", "<f4"), "Unsupported spike dtype")
            require(path.stat().st_size == shape[0] * channels * np.dtype(dtype).itemsize, "Wrong recording length")
            arr = np.memmap(path, mode="r", dtype=dtype, shape=shape)
    else:
        arr = np.asarray(value, dtype="<f4")
        if arr.ndim == 1:
            arr = arr.reshape(shape)
    require(arr.shape == shape and np.isfinite(arr).all(), "Invalid recording shape or values")
    return arr, path


def check_day(manifest, day, *, studio=False):
    if studio and type(day) is int and day == -1:
        return  # A Studio silence control may have no donor day.
    days = manifest.get("day_affines", {}).get("day_ids")
    require(type(day) is int and day >= 0 and (days is None or day in days), "Unknown recording day")
    if "adapter_day" in manifest:
        require(day == manifest["adapter_day"], "Daily adapter and recording day differ")


def corpus_files(path, corpus, pipeline, manifest):
    index = validation(corpus)
    files = [path]
    if pipeline == "qwen35":
        require(
            corpus["format"] in ("rawLower", "sentPeriod", "spokenPrompt")
            and isinstance(corpus["candidates"], list)
            and corpus["candidates"]
            and all(isinstance(s, str) for s in corpus["candidates"]),
            "Invalid Qwen candidates",
        )
    elif pipeline == "studio":
        require(corpus["file"] == "conversation_pack.bin" and corpus["clips"], "Invalid conversation pack")
        for clip in corpus["clips"]:
            check_day(manifest, clip["day"], studio=True)
            require(
                clip.get("split", "val") == "val" and clip.get("val_index_sha256", index) == index,
                "Non-validation Studio clip or index mismatch",
            )
        files.append(_checked(path.parent, corpus["file"], corpus["sha256"]))
    else:
        require(corpus["trials"] and not corpus.get("flush_bins", 0), "Expected unflushed validation trials")
        seen = set()
        live = pipeline == "sirloin"
        capacity = manifest["cache_size" if live else "max_target_positions"]
        budget = corpus.get("max_tokens", 48 if live else 96)
        require(type(budget) is int and 0 < budget <= capacity, "Invalid token budget")
        if pipeline == "sirloin":
            require(
                corpus["ilme_paths"] and corpus.get("ilme_bins", 64) == 64,
                "Expected 64-bin silence-conditioned ILME paths",
            )
            require(
                all(
                    isinstance(row, list)
                    and 0 < len(row) < capacity
                    and all(type(i) is int and 0 <= i < manifest["vocab_size"] for i in row)
                    for row in corpus["ilme_paths"]
                ),
                "Invalid silence-conditioned ILME paths",
            )
            first = min(manifest["day_affines"]["day_ids"])
            require(corpus.get("ilme_day", first) == first, "ILME requires min(day_ids)")
        for t in corpus["trials"]:
            require(
                t.get("split", "val") == "val" and t.get("val_index_sha256", index) == index,
                "Non-validation trial or index mismatch",
            )
            require(t["id"] not in seen and type(t["day"]) is int and t["day"] >= -1, "Invalid trial ID or day")
            seen.add(t["id"])
            check_day(manifest, t["day"])
            require(
                isinstance(t["decoder_input_ids"], list)
                and 0 < len(t["decoder_input_ids"]) <= capacity
                and all(type(i) is int and 0 <= i < manifest["vocab_size"] for i in t["decoder_input_ids"]),
                "Invalid forced decoder IDs",
            )
            raw, source = recording(path.parent, t, "spikes", manifest["in_channels"])
            if source is not None:
                files.append(source)
            if pipeline == "sirloin":
                cuts = t["future_cuts"]
                require(
                    cuts and len(set(cuts)) == len(cuts) and all(type(i) is int and 0 < i < len(raw) for i in cuts),
                    "Invalid future cuts",
                )
                if manifest["pass2_max_bins"]:
                    require(
                        0 < t["revision_bins"] <= min(len(raw), manifest["pass2_max_bins"]), "Invalid revision length"
                    )
                else:
                    require(not t.get("revision_bins"), "Pass 2 is unavailable for this SIRLOIN pack")
                future, source = recording(path.parent, t, "future_spikes", manifest["in_channels"])
                cut = max(cuts)
                require(
                    all(np.abs(a).max() <= np.finfo("f2").max for a in (raw, future)),
                    "Recording outside FP16 input range",
                )
                require(
                    not np.array_equal(raw[cut:].astype("<f2"), future[cut:].astype("<f2")),
                    "Future perturbation did not change the suffix",
                )
                if source is not None:
                    files.append(source)
    return list(dict.fromkeys(files))


@dataclass
class Case:
    name: str
    pipeline: str
    pack: Path
    manifest: dict
    pack_files: list[Path]
    path: Path
    corpus: dict
    inputs: list[Path]
    golden: dict
    npz: Path | None
    kv_cache: str | None = None

    @property
    def synthetic(self):
        return self.manifest.get("is_architecture_stub") is True

    @property
    def reference_source(self):
        return self.golden.get("reference_source", "golden")

    @property
    def pack_sha256(self):
        # load_pack has authenticated every payload against this manifest.
        return sha256(self.pack_files[0])

    @property
    def speech(self):
        return self.pipeline in ("sirloin", "fettuccine")


def load_case(name, pipeline, pack, corpus_path, golden_path, *, val_only, kv_cache=None, cache=None):
    require(val_only, "Expected --val-only")
    require(NAME.fullmatch(name) and pipeline in MANIFESTS, "Invalid case name or pipeline")
    require(kv_cache is None or (pipeline == "sirloin" and kv_cache in KV_MODES), "Invalid cache override")
    corpus = read_json(corpus_path)
    index = validation(corpus)
    golden = read_json(golden_path)
    validation(golden, index)
    require(golden.get("pipeline", pipeline) == pipeline, "Golden pipeline mismatch")
    cache = {} if cache is None else cache
    key = (pipeline, pack, index)
    if key not in cache:
        cache[key] = load_pack(pipeline, pack, index, val_only=val_only)
    manifest, files = cache[key]
    for field, path in (("manifest_sha256", files[0]), ("corpus_sha256", corpus_path)):
        if field in golden:
            verify_file(path, golden[field])
    if pipeline == "sirloin":
        selected = kv_cache or manifest["metal"].get("kv_cache", "fp16")
        require(golden.get("kv_cache", selected) == selected, "Golden KV cache mismatch")
    npz = None
    if "npz_sha256" in golden or pipeline in ("sirloin", "fettuccine"):
        npz = _checked(golden_path.parent, golden_path.with_suffix(".npz").name, golden["npz_sha256"])
    inputs = corpus_files(corpus_path, corpus, pipeline, manifest)
    return Case(name, pipeline, pack, manifest, files, corpus_path, corpus, inputs, golden, npz, kv_cache)


def load_cases(source, *, val_only, only=None, names=None):
    require(val_only, "Expected --val-only")
    path = Path(source).resolve()
    if path.is_dir():
        path /= "fixtures.json"
    root = path.parent
    data = read_json(path)
    index = validation(data)
    require(
        data["schema"] == 1 and data["cases"] and content_hash(data["cases"]) == index,
        "Invalid or corrupt fixture index",
    )
    cases, cache, seen = [], {}, set()
    for spec in data["cases"]:
        digest = validation(spec)
        name, pipeline = spec["name"], spec["pipeline"]
        require(name not in seen, "Duplicate case name")
        seen.add(name)
        if (only and pipeline not in only) or (names and name not in names):
            continue
        golden = _checked(root, spec["golden"], spec["golden_sha256"])
        case = load_case(
            name,
            pipeline,
            member(root, spec["pack"]),
            _input(root, spec["corpus"]),
            golden,
            kv_cache=spec.get("kv_cache"),
            val_only=val_only,
            cache=cache,
        )
        validation(case.corpus, digest)
        require(
            case.synthetic == data["is_architecture_stub"] == case.golden["is_architecture_stub"],
            "Inconsistent fixture provenance",
        )
        cases.append(case)
    require(
        cases
        and (not names or set(names) == {c.name for c in cases})
        and (not only or set(only) == {c.pipeline for c in cases}),
        "Incomplete or empty replay selection",
    )
    return cases
