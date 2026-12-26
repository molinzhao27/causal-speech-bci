"""Prepare a small, indexed selection from real T15 packs without modifying them."""

from __future__ import annotations

import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
from pack_io import member, read_json, sha256, validation, verify_file, write_json
from parity_metrics import require
from replay_cases import check_day, corpus_files, load_cases, load_pack, recording

FIXTURE_COUNTS = {"sirloin": 7, "fettuccine": 30, "qwen35": 6, "studio": 1}
FRAME_BYTES = 512 * 2


def fixture_archive(root, out):
    """Stage only files the native instrumentation suite uses, including its optional LM."""
    from qwen35_fixture import weights, write_pack

    cases = load_cases(root, val_only=True)
    require(
        Counter(case.pipeline for case in cases) == FIXTURE_COUNTS and all(case.synthetic for case in cases),
        "Expected the complete synthetic 44-case fixture suite",
    )
    entries = {row["name"]: row for row in read_json(root / "fixtures.json")["cases"]}
    files = {}
    for case in cases:
        rel = case.path.relative_to(root)
        if (
            case.pipeline == "studio"
            or rel.parts[:3] == ("sirloin", "tiny-t15-00-w8", "fp16")
            or (case.pipeline == "fettuccine" and rel.parts[1].startswith("tiny-t15-"))
        ):
            spec = entries[case.name]
            golden = member(root, spec["golden"])
            verify_file(golden, spec["golden_sha256"])
            for path in [*case.inputs, *case.pack_files, golden]:
                files[path.relative_to(root)] = path
    studio = next(case for case in cases if case.pipeline == "studio")
    lm = out / "instrumentation-qwen"
    write_pack(lm, weights(42), "linear", validation(studio.corpus), val_only=True)
    _, language_files = load_pack("qwen35", lm, validation(studio.corpus), val_only=True)
    for path in language_files:
        files[Path("studio/qwen") / path.name] = path
    archive = out / "instrumentation.tar"
    with tarfile.open(archive, "x", dereference=True) as tar:
        for name, file in files.items():
            require(
                file.is_file() and file.resolve().is_relative_to((lm if file in language_files else root).resolve()),
                "Synthetic instrumentation payload escaped its root",
            )
            tar.add(file, arcname=str(name), recursive=False)
    return archive


def qwen_precision(manifest, size):
    require(
        manifest["modelName"] == f"Qwen/Qwen3.5-{size}-Base"
        and manifest.get("schema") == 2
        and not manifest.get("is_architecture_stub"),
        f"Expected real linear Qwen3.5-{size}-Base. Convert the pack with convert_qwen35_linear.py",
    )
    bits = {v["bits"] for k, v in manifest["tensors"].items() if k != "vocab"} - {0}
    require(manifest["tensors"]["vocab"]["bits"] == 8, "Expected 8-bit tied Qwen vocabulary")
    if bits == {4}:
        return "W4E8"
    require(size == "0.8B" and bits == {8}, "Expected W4E8 for 2B, W4E8 or W8 for 0.8B")
    return "W8"


def load_models(args, index, offline_index):
    packs, manifests, info = {}, {}, {}
    for name, pipeline, size in (
        ("sirloin", "sirloin", None),
        ("fettuccine", "fettuccine", None),
        ("qwen08b", "qwen35", "0.8B"),
        ("qwen2b", "qwen35", "2B"),
    ):
        root = getattr(args, name).resolve(strict=True)
        manifest, files = load_pack(pipeline, root, offline_index if name == "fettuccine" else index, val_only=True)
        if size:
            precision = qwen_precision(manifest, size)
        else:
            require(
                manifest.get("is_architecture_stub") is False
                and manifest["d_model"] == 768
                and manifest["in_channels"] == 512,
                f"Expected real T15 Small {name}",
            )
            if name == "sirloin":
                require(
                    manifest["n_layers"] == 12 and manifest["pass2_max_bins"] >= 1488,
                    "A dual-mode Small SIRLOIN with Pass 2 support is required",
                )
                precision = manifest["quant"]
            else:
                require(
                    manifest["n_enc_layers"] == manifest["n_dec_layers"] == 12 and manifest["capacity_bins"] == 1500,
                    "Expected a 1,500-bin FETTUCCINE Small",
                )
                precision = manifest["quant_mode"]
        manifests[name] = manifest
        packs[name] = (root, files)
        info[name] = {
            "precision": precision,
            "manifest_sha256": sha256(files[0]),
            "weight_bytes": files[-1 if size else 1].stat().st_size,
            "weight_sha256": manifest["weightSHA256"] if size else manifest.get("metal", manifest)["weight_sha256"],
        }
    return packs, manifests, info


def _window(folder, name, spikes, day, identifier, index, *, revision=False):
    """Never attach whole-sentence references to cropped input windows."""
    data = folder / f"{name}.f32"
    spikes.astype("<f4", copy=False).tofile(data)
    row = {
        "id": identifier,
        "day": day,
        "spikes": data.name,
        "dtype": "<f4",
        "num_bins": len(spikes),
        "spikes_sha256": sha256(data),
    }
    if revision:
        row["revision_bins"] = len(spikes)
    write_json(folder / f"{name}.json", {"split": "val", "val_index_sha256": index, "trials": [row]})


def _offline_window(path, corpus, manifest, folder):
    index = validation(corpus)
    require(
        not corpus.get("is_architecture_stub") and not corpus.get("flush_bins"),
        "FETTUCCINE requires unflushed, real validation data",
    )
    for row in corpus["trials"]:
        require(
            row.get("split", "val") == "val" and row.get("val_index_sha256", index) == index,
            "Non-validation offline row or mismatched index",
        )
        check_day(manifest, row["day"])
    row = next((row for row in corpus["trials"] if row["num_bins"] >= 1500), None)
    require(row is not None, "FETTUCCINE needs at least one recording with 1,500 bins")
    require(
        isinstance(row["spikes"], str) and "spikes_sha256" in row, "Supply a hash-bound FETTUCCINE validation recording"
    )
    data, _ = recording(path.parent, row, "spikes", 512)
    _window(folder, "fettuccine", data[:1500], row["day"], row["id"], index)


def prepare(args, folder):
    """Bind all inputs and hash all sidecars before starting adb."""
    require(args.val_only, "Expected --val-only")
    path = args.studio_pack.resolve(strict=True)
    if path.is_dir():
        path /= "conversation_pack.json"
    studio = read_json(path)
    index = validation(studio)
    require(
        not studio.get("is_architecture_stub")
        and studio["participant"] == "T15"
        and studio["schema_version"] == 1
        and studio["channels"] == 512
        and studio["dtype"] == "<f2"
        and studio["bin_ms"] == 20
        and studio["chunk_bins"] == 16,
        "Expected a real T15 Studio pack",
    )
    offline = read_json(args.fettuccine_corpus) if args.fettuccine_corpus else None
    offline_index = validation(offline) if offline is not None else index
    packs, manifests, info = load_models(args, index, offline_index)
    _, binary = corpus_files(path, studio, "studio", manifests["sirloin"])
    total = 0
    ids = set()
    for row in studio["clips"]:
        require(
            type(row["bins"]) is int
            and row["bins"] > 0
            and row["offset_bins"] == total
            and isinstance(row["id"], str)
            and row["id"]
            and row["id"] not in ids,
            "Invalid Studio clip offsets or IDs",
        )
        ids.add(row["id"])
        total += row["bins"]
    require(binary.stat().st_size == total * FRAME_BYTES, "Studio length mismatch")
    frames = np.memmap(binary, dtype="<f2", mode="r", shape=(total, 512))

    def view(clip):
        start = clip["offset_bins"]
        data = frames[start : start + clip["bins"]]
        require(np.isfinite(data).all(), "Nonfinite Studio input")
        return data

    speech = [row for row in studio["clips"] if row["day"] >= 0 and row["kind"] == "speech"]
    count = len(speech) if args.speech_clips == "all" else int(args.speech_clips)
    require(0 < count <= len(speech), "Invalid count of whole validation speech clips")
    selection = speech[:count]
    paused = next((row for row in studio["clips"] if row["kind"] == "silence" and row["day"] >= 0), None)
    require(paused is not None, "Studio needs a recorded silence control for closed-gate timing")
    clips = studio["clips"] if args.speech_clips == "all" else [*selection, paused]
    folder.mkdir(parents=True)
    subset, rows = [], []
    with (folder / "conversation_pack.bin").open("xb") as out:
        for row in clips:
            subset.append(dict(row, offset_bins=out.tell() // FRAME_BYTES))
            view(row).tofile(out)
    write_json(folder / "conversation_pack.json", dict(studio, clips=subset, sha256=sha256(folder / studio["file"])))
    for i, row in enumerate(selection):
        file = folder / f"speech-{i}.f16"
        view(row).tofile(file)
        rows.append(
            {
                "id": row["id"],
                "day": row["day"],
                "num_bins": row["bins"],
                "spikes": file.name,
                "dtype": "<f2",
                "spikes_sha256": sha256(file),
                "reference": " ".join(word["text"] for word in row["words"]),
            }
        )
    write_json(folder / "turns.json", {"split": "val", "val_index_sha256": index, "trials": rows})
    # Keep the prefill probes bounded even on a full-cohort run. Use the
    # exporter fixture's two lexical IDs after the pack's own prompt.
    prefix = read_json(args.sirloin / "tokenizer_meta.json")["prefix_tokens"]
    probe_rows = [dict(row, decoder_input_ids=prefix + [4, 5]) for row in rows[:3]]
    write_json(folder / "draft.json", {"split": "val", "val_index_sha256": index, "trials": probe_rows})

    long = next((row for row in speech if row["bins"] >= 1488), None)
    require(long is not None, "Studio needs a speech recording of at least 1,488 bins")
    _window(folder, "pass2", view(long)[:1488], long["day"], long["id"], index, revision=True)
    if offline is not None:
        _offline_window(args.fettuccine_corpus, offline, manifests["fettuccine"], folder)
    else:
        for row in speech:
            if row["bins"] < 1500:
                continue
            try:
                check_day(manifests["fettuccine"], row["day"])
            except ValueError:
                continue
            _window(folder, "fettuccine", view(row)[:1500], row["day"], row["id"], index)
            break
        else:
            raise ValueError("Supply --fettuccine-corpus with a fitted day and at least 1,500 bins")
    generated = [
        "conversation_pack.json",
        "conversation_pack.bin",
        "turns.json",
        "draft.json",
        "fettuccine.json",
        "fettuccine.f32",
        "pass2.json",
        "pass2.f32",
        *(row["spikes"] for row in rows),
    ]
    inventory = {
        "split": "val",
        "val_index_sha256": index,
        "offline_index": offline_index,
        "models": info,
        "clips": [row["id"] for row in clips],
        "speech_count": count,
        "studio_sha256": studio["sha256"],
        "files": {name: sha256(folder / name) for name in generated},
    }
    return packs, inventory
