#!/usr/bin/env python3
"""Build portable, deterministic, validation-only replay fixtures with PyTorch references.

    python make_android_fixtures.py --val-only --out /tmp/bci-fixtures
    python make_android_fixtures.py --val-only --geometry full --out /tmp/bci-full

The compact suite covers all model families. Full geometry adds Base and Small
and expands SIRLOIN to 96 cases, sharing a pack between cache variants. Use
--only and --geometry base or small to generate a narrower full-width suite.
Every recording is synthetic. No pretrained models, caches or downloads are used.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(Path(__file__).resolve().parent)]
import export_fettuccine_pack as fett
import qwen35_fixture as qwen
import sirloin_reference as live
import studio_fixture as studio
from pack_io import content_hash, new_directory, sha256, validation, write_json

PIPELINES = ("sirloin", "fettuccine", "qwen35", "studio")
GEOMETRIES = ("tiny", "base", "small", "full")
CONDITIONS = (
    "zero_shot",
    *(arm for arm in fett.fw.INPUT_ARMS if arm not in fett.fw.SEQUENTIAL_INPUT_ARMS),
    *fett.fw.LATENT_ARMS,
)
LENGTHS = (320, 1500, 1723)
INDEX = "fixtures.json"


def _save(root, name, pipeline, pack, corpus_path, corpus, golden, arrays, **options):
    """Bind both reference files and the corpus to a specific pack manifest."""
    val_index = validation(corpus)
    validation(golden, val_index)
    directory = corpus_path.parent
    directory.mkdir(parents=True, exist_ok=True)
    if pipeline != "studio":
        write_json(corpus_path, corpus)
    if not arrays or not all(a.size and np.isfinite(a).all() for a in arrays.values()):
        raise ValueError(f"Invalid PyTorch reference arrays for {name}")
    np.savez(directory / "golden.npz", **arrays)
    golden["npz_sha256"] = sha256(directory / "golden.npz")
    golden["corpus_sha256"] = sha256(corpus_path)
    manifest = {"fettuccine": fett.MANIFEST, "qwen35": qwen.MANIFEST}.get(pipeline, "bundle_manifest.json")
    golden["manifest_sha256"] = sha256(pack / manifest)
    golden["is_architecture_stub"] = True
    golden["pipeline"] = pipeline
    golden["reference_source"] = "synthetic_pytorch"
    reference = directory / "golden.json"
    write_json(reference, golden)
    return dict(
        name=name,
        pipeline=pipeline,
        pack=str(pack.relative_to(root)),
        corpus=str(corpus_path.relative_to(root)),
        golden=str(reference.relative_to(root)),
        golden_sha256=sha256(reference),
        split="val",
        val_index_sha256=val_index,
        **options,
    )


def _record(directory, key, samples):
    path = directory / (key + ".f32")
    samples.numpy().astype("<f4", copy=False).tofile(path)
    return {key: path.name, key + "_sha256": sha256(path)}


def _trial(directory, i, x, day, tokens):
    directory.mkdir(parents=True, exist_ok=True)
    paths = _record(directory, f"trial_{i}", x)
    return {
        "id": f"val-{i}",
        "day": day,
        "num_bins": len(x),
        "dtype": "<f4",
        "spikes": paths[f"trial_{i}"],
        "spikes_sha256": paths[f"trial_{i}_sha256"],
        "decoder_input_ids": tokens["prefix_tokens"] + [4, 5],
        "reference": "synthetic",
    }


def _speech(trials, max_tokens, **extra):
    index = content_hash([{k: t[k] for k in ("id", "day", "num_bins", "spikes_sha256")} for t in trials])
    return dict(
        split="val",
        val_index_sha256=index,
        is_architecture_stub=True,
        chunk_bins=16,
        bin_ms=20,
        flush_bins=0,
        max_tokens=max_tokens,
        trials=trials,
        **extra,
    )


def _provenance(model, index, arch, seed):
    return {
        "split": "val",
        "val_index_sha256": index,
        "is_architecture_stub": True,
        "fixture_arch": arch,
        "fixture_seed": seed,
        "checkpoint_sha256": fett.model_fingerprint(model, include_recalibration=False),
    }


def sirloin_variants(geometry):
    """Yield distinct weight configurations and the KV policies to exercise on each."""
    modes = live.metal.KV_MODES
    if geometry != "full":
        for i, (quant, kv) in enumerate(zip(("w8", "fp16", "w4", "w6", "mixed_w4_w6", "w8", "w8"), modes, strict=True)):
            yield (
                geometry,
                i,
                {
                    "channels": 512 if i in (0, 2, 5, 6) else 256,
                    "frontend": "frame_ln" if i in (1, 2, 4) else "frame_ln_stationary",
                    "entry": "double_gelu" if i in (1, 3, 5) else "single_gelu",
                    "tap": "encoder" if i in (1, 2, 5) else "adapter",
                    "center_tau": 9.5 if i in (1, 4, 5, 6) else 0.0,
                },
                quant,
                (kv,),
                i in (2, 4, 5, 6),
            )
        return
    # 3 architectures x 2 channel counts x 2 frontends x 2 entry modes x 4
    # KV modes. Rotate the other modes through the fourth cache slot.
    order = itertools.product(
        fett.SHAPES, (512, 256), ("frame_ln_stationary", "frame_ln"), ("single_gelu", "double_gelu")
    )
    for i, (arch, channels, frontend, entry) in enumerate(order):
        options = {
            "channels": channels,
            "frontend": frontend,
            "entry": entry,
            "tap": ("adapter", "encoder")[i % 2],
            "center_tau": 9.5 if i % 3 else 0.0,
        }
        quant = ("w8", "w4", "w6", "mixed_w4_w6", "fp16", "w8")[i % 6]
        caches = ("fp16", "q8_cross_blocks", "q11_0", ("q8_0", "q8_decoder", "q8_source", "q8_cross")[i % 4])
        yield arch, i, options, quant, caches, i % 2 == 0


@torch.inference_mode()
def _sirloin_pack(root, arch, number, kwargs, quant, caches, fp32, seed, max_tokens):
    seed += number
    model, tokens = live.make_model(arch, seed=seed, **kwargs)
    participant = "t15" if model.in_channels == 512 else "t12"
    label = f"{arch}-{participant}-{number:02d}-{quant}"
    pack = root / "sirloin" / label / "pack"
    rng = torch.Generator().manual_seed(seed)
    raw = torch.randn(159, model.in_channels, generator=rng)
    raw[9] = -100  # Test validity masking inside a live quantum, including EMA decay.
    alternate = torch.randn(raw.shape, generator=rng)
    first = pack.parent / caches[0]
    trial = _trial(first, 0, raw, 8, tokens)
    trial.update(_record(first, "future_spikes", alternate))
    trial.update(
        future_cuts=[16, 32, 64, 96, 112, 128, 144],
        revision_bins=min(len(raw), model.max_source_positions - model.prefix_sink_bins),
    )
    corpus = _speech(
        [trial], max_tokens, ilme_paths=live.ILME_PATHS, ilme_bins=64, ilme_day=min(model.day_input.day_ids)
    )
    index = validation(corpus)
    provenance = _provenance(model, index, arch, seed)
    overrides = {"enc.0.qkv": "w8", "dec.0.fc1": "w6"} if quant == "mixed_w4_w6" else None
    manifest = live.metal.export_pack(
        model,
        tokens,
        provenance,
        pack,
        quant=quant,
        kv_cache=caches[0],
        val_only=True,
        fp32_preprocess=fp32,
        quant_profile=overrides,
    )
    cases = []
    for kv, networks in live.cache_variants(model, manifest, caches, val_only=True):
        directory = pack.parent / kv
        if directory != first:
            _trial(directory, 0, raw, 8, tokens)
            _record(directory, "future_spikes", alternate)
        background = live.ilme(model, networks, tokens, corpus["ilme_paths"])
        report, arrays = live.probe(
            model, networks, tokens, trial, raw, max_tokens, future=alternate, background=background
        )
        golden = {"split": "val", "val_index_sha256": index, "kv_cache": kv, "trials": [report]}
        cases.append(
            _save(
                root,
                f"sirloin-{label}-{kv}",
                "sirloin",
                pack,
                directory / "corpus.json",
                corpus,
                golden,
                {"trial_0_" + k: v for k, v in arrays.items()},
                kv_cache=kv,
            )
        )
    return cases


@torch.inference_mode()
def fettuccine_reference(model, tokens, trials, rows, max_tokens):
    """The original model provides the oracle, independent of packed forward code."""
    day_ids = [row["day"] for row in rows]
    batch = model.encode(trials, day_ids=day_ids)
    ids = torch.tensor([row["decoder_input_ids"] for row in rows])
    logits = model.whisper(encoder_outputs=batch, decoder_input_ids=ids, use_cache=False).logits
    decoded = model.greedy(trials, tokens["prefix_tokens"], max_tokens, day_ids=day_ids)
    reports, arrays = [], {}
    for i, (row, prediction) in enumerate(zip(rows, decoded, strict=True)):
        arrays[f"trial_{i}_logits"] = logits[i].numpy()
        arrays[f"trial_{i}_encoder_hidden"] = batch.last_hidden_state[i].numpy()
        reports.append({"id": row["id"], "greedy": {"token_ids": prediction.tokens}})
    return reports, arrays


@torch.inference_mode()
def _fettuccine(root, arch, channels, condition, seed, max_tokens):
    participant = "t15" if channels == 512 else "t12"
    label = f"{arch}-{participant}-{condition}"
    directory = root / "fettuccine" / label
    pack = directory / "pack"
    model, tokens = fett.make_synthetic(arch, channels, condition, seed=seed, day_input=True)
    rng = torch.Generator().manual_seed(seed)
    samples = [torch.randn(n, channels, generator=rng) for n in LENGTHS]
    samples[0][17] = -100
    rows = [_trial(directory, i, x, 8, tokens) for i, x in enumerate(samples)]
    corpus = _speech(rows, max_tokens)
    index = validation(corpus)
    provenance = _provenance(model, index, arch, seed)
    if condition != "zero_shot":
        provenance.update(adapter_day=8, adapter_sha256=fett.model_fingerprint(model))
    # Use a common W8 backbone for every arm. A daily pre-adapter swap must
    # leave the quantized backbone and its validation index unchanged.
    fett.export_pack(model, tokens, provenance, pack, quant="w8", val_only=True)
    fett.quantized_reference(model, "w8")
    reports, arrays = fettuccine_reference(model, tokens, samples, rows, max_tokens)
    golden = {"split": "val", "val_index_sha256": index, "trials": reports}
    return _save(root, "fettuccine-" + label, "fettuccine", pack, directory / "corpus.json", corpus, golden, arrays)


def _qwen(root, seed):
    index = content_hash(qwen.CANDIDATES)
    weights = qwen.weights(seed)
    directory = root / "qwen35"
    packs = {}
    for layout in qwen.q35.LAYOUTS:
        path = directory / layout
        qwen.write_pack(path, weights, layout, index, val_only=True)
        packs[layout] = qwen.load_tiny(path, index, val_only=True)
    for key, w in packs["linear"].items():
        if not torch.equal(w, packs["metal_simd"][key]):
            raise ValueError("Qwen layout mismatch at " + key)
    tokenizer = qwen.Tokenizer(qwen.tokenizer_spec())
    cases = []
    for fmt in qwen.FORMATS:
        corpus = {
            "split": "val",
            "val_index_sha256": index,
            "is_architecture_stub": True,
            "format": fmt,
            "candidates": qwen.CANDIDATES,
        }
        golden = qwen.golden(packs["linear"], weights, tokenizer, fmt, qwen.CANDIDATES)
        golden.update(split="val", val_index_sha256=index)
        arrays = {k: np.asarray(golden[k], "<f8") for k in ("scores", "flat_scores", "bf16_scores")}
        for key in ("token_scores", "flat_token_scores", "bf16_token_scores"):
            arrays[key] = np.concatenate([np.asarray(row, "<f4") for row in golden[key]])
        arrays["offsets"] = np.cumsum([0] + list(map(len, golden["token_scores"])), dtype="<i8")
        for layout in packs:
            pack = directory / layout
            cases.append(
                _save(
                    root,
                    f"qwen35-{layout}-{fmt}",
                    "qwen35",
                    pack,
                    pack / fmt / "corpus.json",
                    corpus,
                    dict(golden),
                    arrays,
                )
            )
    return cases


def generate(out, *, val_only, seed=42, geometry="tiny", only=PIPELINES, max_tokens=5):
    if not val_only:
        raise ValueError("Expected --val-only")
    if (
        geometry not in GEOMETRIES
        or not only
        or not set(only) <= set(PIPELINES)
        or not 1 <= max_tokens <= 96
        or not 0 <= seed < 2**32
    ):
        raise ValueError("Invalid fixture configuration")
    cases = []
    with new_directory(out) as root:
        if "sirloin" in only:
            for variant in sirloin_variants(geometry):
                cases.extend(_sirloin_pack(root, *variant, seed, max_tokens))
        if "fettuccine" in only:
            architectures = fett.SHAPES if geometry == "full" else [geometry]
            for arch, channels, condition in itertools.product(architectures, (512, 256), CONDITIONS):
                cases.append(_fettuccine(root, arch, channels, condition, seed, max_tokens))
        if "qwen35" in only:
            cases.extend(_qwen(root, seed))
        if "studio" in only:
            directory = root / "studio"
            corpus, golden, arrays = studio.generate(directory, seed, val_only=True)
            cases.append(
                _save(
                    root,
                    "studio",
                    "studio",
                    directory / "pack",
                    directory / studio.demo.MANIFEST,
                    corpus,
                    golden,
                    arrays,
                )
            )
        index = {
            "schema": 1,
            "split": "val",
            "is_architecture_stub": True,
            "val_index_sha256": content_hash(cases),
            "geometry": geometry,
            "seed": seed,
            "cases": cases,
        }
        write_json(root / INDEX, index)
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--val-only", action="store_true", required=True)
    parser.add_argument("--out", type=Path, required=True)
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--geometry", "--arch", choices=GEOMETRIES, default="tiny")
    size.add_argument("--full-geometry", action="store_const", const="full", dest="geometry")
    parser.add_argument("--only", nargs="+", choices=PIPELINES, default=PIPELINES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(1 if args.geometry == "tiny" else min(torch.get_num_threads(), 4))
    index = generate(**vars(args))
    print(f"Generated {len(index['cases'])} validation cases at {args.out / INDEX}")


if __name__ == "__main__":
    main()
