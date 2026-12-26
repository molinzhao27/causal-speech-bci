"""Build host-only oracle captures for validation packs, one trial at a time."""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(ROOT / "src"),
    str(ROOT / "scripts"),
    str(ROOT / "mobile/iphone_causal_bci/Verification"),
    str(Path(__file__).resolve().parent),
]
import export_fettuccine_pack as fett
import sirloin_reference as live
from pack_io import read_json, sha256, validation, write_json
from parity_metrics import require
from replay_cases import check_day, load_pack, recording


def _canonical_trial(source, i, corpus, manifest, tokens, folder, *, streaming):
    """Normalize either an iPhone Spikes/ entry or a bci_replay_rs trial."""
    row = dict(corpus["trials"][i])
    require(
        row.get("split", "val") == "val"
        and row.get("val_index_sha256", corpus["val_index_sha256"]) == corpus["val_index_sha256"],
        "Non-validation trial",
    )
    if "spikes_file" in row:
        trial_id = row["trial_id"]
        require(
            type(trial_id) is int and trial_id >= 0 and row["spikes_file"] == f"Spikes/trial_{trial_id}.bin",
            "Invalid iPhone validation trial ID or spike file",
        )
        row["spikes"] = row.pop("spikes_file")
        row["num_bins"] = row.pop("bins")
        row["id"] = f"val-{row.pop('trial_id')}"
        row["reference"] = row.pop("ref", "")
        row["dtype"] = {"fp16": "<f2", "fp32": "<f4"}[corpus.get("dtype", "fp16")]
    check_day(manifest, row["day"])
    raw = recording(source, row, "spikes", manifest["in_channels"])[0].astype("<f4")
    row.setdefault("decoder_input_ids", list(tokens["prefix_tokens"]))
    row.setdefault("reference", "")
    row.setdefault("id", f"val-{i}")
    alternative = None
    if streaming:
        n = len(raw)
        cap = manifest["neural_capacity"]
        cuts = (16, 32, 64, 128, 256, 512, cap, cap + 16)
        row.setdefault("future_cuts", sorted({v for v in cuts if v < n}) or [max(1, n // 2)])
        if manifest["pass2_max_bins"]:
            row.setdefault("revision_bins", min(n, manifest["pass2_max_bins"]))
        else:
            row.pop("revision_bins", None)
        if "future_spikes" in row:
            alternative = recording(source, row, "future_spikes", manifest["in_channels"])[0].astype("<f4")
        else:
            alternative = np.random.default_rng(i).standard_normal(raw.shape, dtype=np.float32)
        # Native forced probes require flush_bins=0. Materialize the iPhone
        # final zero tail before chunking so both oracles see the same last
        # quantum. Pass 2 still receives only the original recording.
        flush = corpus.get("flush_bins", 0)
        if flush:
            row.update(recorded_bins=n, num_bins=n + flush)
            raw = np.pad(raw, ((0, flush), (0, 0)))
            alternative = np.pad(alternative, ((0, flush), (0, 0)))
        row["future_spikes"] = f"future_{i}.f32"
        alternative.tofile(folder / row["future_spikes"])
        row["future_spikes_sha256"] = sha256(folder / row["future_spikes"])
        alternative = torch.from_numpy(alternative)
    row["spikes"] = f"trial_{i}.f32"
    raw.tofile(folder / row["spikes"])
    row["spikes_sha256"] = sha256(folder / row["spikes"])
    row["dtype"] = "<f4"
    return row, torch.from_numpy(raw), alternative


def _models(pipeline, checkpoint, pack, manifest, tokens, adapter, kv_cache, *, allow_pack_self_reference=False):
    if checkpoint is None:
        require(allow_pack_self_reference, "Supply --checkpoint-dir or explicitly --allow-pack-self-reference")
        if pipeline == "sirloin":
            return live.from_pack(pack, manifest, tokens, val_only=True, kv_cache=kv_cache)
        return fett.FettuccineSimulator(pack, val_only=True), None
    if pipeline == "sirloin":
        model, meta, provenance = live.ref.load_metal_checkpoint(checkpoint, with_training_index=True)
    else:
        model, meta, provenance = fett.load_checkpoint(checkpoint, val_only=True, adapter=adapter)
        require(
            model.condition == manifest["condition"]
            and provenance.get("adapter_sha256") == manifest.get("adapter_sha256"),
            "Checkpoint and fitted arm differ",
        )
    for key in ("checkpoint_sha256", "val_index_sha256", "is_architecture_stub"):
        require(provenance[key] == manifest[key], f"Checkpoint and pack differ on {key}")
    for key in ("prefix_tokens", "eos_id", "wait_id", "suppress_tokens", "begin_suppress_tokens"):
        require(meta[key] == tokens[key], f"Tokenizer mismatch on {key}")
    if pipeline == "sirloin":
        return model, live.prepare(model, manifest, pack=pack, provenance=provenance, val_only=True, kv_cache=kv_cache)
    return fett.quantized_reference(model, manifest["quant_mode"]), None


def _offline(model, tokens, row, x, max_tokens):
    ids = torch.tensor([row["decoder_input_ids"]])
    days = [row["day"]]
    if isinstance(model, fett.FettuccineSimulator):
        result = model.probe([x], ids, day_ids=days, max_tokens=max_tokens)
        prediction = result["greedy_ids"][0]
        h, logits = result["encoder_hidden"], result["logits"]
    else:
        encoded = model.encode([x], day_ids=days)
        h = encoded.last_hidden_state
        logits = model.whisper(encoder_outputs=encoded, decoder_input_ids=ids, use_cache=False).logits
        prediction = model.greedy([x], tokens["prefix_tokens"], max_tokens, day_ids=days)[0].tokens
    return {"id": row["id"], "greedy": {"token_ids": prediction}}, {
        "encoder_hidden": h[0].numpy(),
        "logits": logits[0].numpy(),
    }


def _language(manifest, corpus, checkpoint):
    import export_qwen35_metal as q35
    import qwen35_reference as qref
    from transformers import AutoModelForCausalLM, AutoTokenizer

    require(checkpoint is not None, "Qwen comparison requires --golden or a local BF16 checkpoint")
    config = read_json(checkpoint / "config.json")
    q35.validate_config(manifest["modelName"], config["text_config"])
    packed = q35.tokenizer_pack(checkpoint / "tokenizer.json")
    payload = json.dumps(packed, sort_keys=True, separators=(",", ":")).encode()
    require(hashlib.sha256(payload).hexdigest() == manifest["tokenizerSHA256"], "Qwen tokenizer mismatch")
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=torch.bfloat16, local_files_only=True).eval()
    result = qref.reference(model, tok, corpus["candidates"], corpus["format"], "cpu")
    return {
        "bf16_scores": result["scores"],
        "bf16_token_scores": result["tokens"],
        "candidates": corpus["candidates"],
        "format": corpus["format"],
    }


def _packed_language(pack, corpus):
    from qwen35_fixture import packed_reference

    manifest, _ = load_pack("qwen35", pack, validation(corpus), val_only=True)
    return packed_reference(pack, manifest, corpus, val_only=True)


def iphone_qwen_reference(pack, source, golden, folder, *, val_only):
    """Reuse the iPhone kit's pinned 713-trial N-best and local BF16 scores.

    The old language-only files have a source digest in place of a neural
    validation index. Reconstruct exactly the sorted strings scored by the
    Apple reference after authenticating the original N-best file.
    """
    import export_qwen35_metal as q35
    import qwen35_reference as qref

    require(
        val_only and source.name == "soup3_nbest_b16_val.json" and golden is not None,
        "The pinned T15 N-best requires --val-only and an iPhone BF16 --golden file",
    )
    ref = read_json(golden)
    manifest = read_json(pack / "qwen35_manifest.json")
    index = q35.T15_VAL_INDEX_SHA256
    require(
        ref.get("split") == "val"
        and ref.get("val_index_sha256", index) == index
        and ref.get("source") == qref.NBEST
        and ref.get("model") in q35.MODELS
        and ref["model"] == manifest["modelName"]
        and ref["format"] in qref.FORMATS,
        "Wrong iPhone BF16 validation source, model or format",
    )
    rows = qref.validation(source.parent)
    require(all(row.get("split", "val") == "val" for row in rows), "Invalid validation-only N-best")
    candidates = sorted({c["text"] for row in rows for key in ("b3", "b8", "b16") for c in row[key]})
    require(
        candidates and len(candidates) == len(ref["scores"]) == len(ref["tokens"]), "Incomplete iPhone BF16 reference"
    )
    ids = {text: i for i, text in enumerate(candidates)}
    trials = [
        {"trial": row["trial"], **{k: list(dict.fromkeys(ids[c["text"]] for c in row[k])) for k in ("b3", "b8", "b16")}}
        for row in rows
    ]
    corpus = {
        "split": "val",
        "val_index_sha256": index,
        "format": ref["format"],
        "candidates": candidates,
        "source": qref.NBEST,
        "trials": trials,
    }
    path, oracle = folder / "corpus.json", folder / "golden.json"
    write_json(path, corpus)
    write_json(
        oracle,
        dict(
            corpus,
            pipeline="qwen35",
            reference_source="iphone_bf16_and_packed_pytorch",
            manifest_sha256=sha256(pack / "qwen35_manifest.json"),
            corpus_sha256=sha256(path),
            **_packed_language(pack, corpus),
            bf16_scores=ref["scores"],
            bf16_token_scores=ref["tokens"],
        ),
    )
    return path, oracle


@torch.inference_mode()
def prepare_reference(
    pipeline, pack, path, checkpoint, folder, *, val_only, adapter=None, kv_cache=None, allow_pack_self_reference=False
):
    """Keep validation data in temporary storage and never open unrelated recordings."""
    require(val_only, "Expected --val-only")
    require(pipeline != "studio", "Studio comparison requires --golden from an independent Studio replay")
    if checkpoint is None:
        require(allow_pack_self_reference, "Supply --checkpoint-dir or explicitly --allow-pack-self-reference")
    original = read_json(path)
    index = validation(original)
    manifest, files = load_pack(pipeline, pack, index, val_only=val_only)
    golden = {"split": "val", "val_index_sha256": index, "manifest_sha256": sha256(files[0]), "pipeline": pipeline}
    golden["reference_source"] = "checkpoint" if checkpoint is not None else "pack_self_reference"
    golden_path = folder / "golden.json"
    if pipeline == "qwen35":
        golden.update(_language(manifest, original, checkpoint))
        golden.update(_packed_language(pack, original))
        golden["reference_source"] = "checkpoint_bf16_and_packed_pytorch"
        golden["corpus_sha256"] = sha256(path)
        write_json(golden_path, golden)
        return path, golden_path
    require(
        original["trials"] and all(row.get("split", "val") == "val" for row in original["trials"]),
        "Expected a nonempty validation corpus",
    )
    require(
        original.get("chunk_bins", 16) == 16 and original.get("bin_ms", 20) == 20,
        "Expected a 16-bin quantum and a 20 ms bin duration",
    )
    streaming = pipeline == "sirloin"
    flush = original.get("flush_bins", 0)
    require(
        type(flush) is int and 0 <= flush <= manifest.get("neural_capacity", 1500), "Invalid validation flush length"
    )
    require(
        streaming or not flush or all("spikes_file" in row for row in original["trials"]),
        "Offline validation expects the original unflushed trial",
    )
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    tokens = read_json(pack / "tokenizer_meta.json")
    model, networks = _models(
        pipeline,
        checkpoint,
        pack,
        manifest,
        tokens,
        adapter,
        kv_cache,
        allow_pack_self_reference=allow_pack_self_reference,
    )
    max_tokens = original.get("max_tokens", 48 if streaming else 96)
    require(
        type(max_tokens) is int
        and 0 < max_tokens <= (manifest["cache_size"] if streaming else manifest["max_target_positions"]),
        "Invalid token budget",
    )
    corpus = {"split": "val", "val_index_sha256": index, "flush_bins": 0, "max_tokens": max_tokens, "trials": []}
    golden["trials"] = []
    if streaming:
        max_tokens = min(max_tokens, manifest["cache_size"] - len(tokens["prefix_tokens"]))
        corpus["max_tokens"] = max_tokens
        golden["kv_cache"] = kv_cache or manifest["metal"].get("kv_cache", "fp16")
        excluded = set(tokens["suppress_tokens"]) | set(tokens["begin_suppress_tokens"])
        a, b, c = [i for i in range(tokens["eos_id"]) if i not in excluded][:3]
        paths = original.get("ilme_paths", [[a, b], [a, c], [b]])
        corpus.update(ilme_paths=paths, ilme_bins=64, ilme_day=min(manifest["day_affines"]["day_ids"]))
        background = live.ilme(model, networks, tokens, paths)
    npz = golden_path.with_suffix(".npz")
    # ZIP_STORED permits bounded, per-array reading even for an entire 713-trial
    # validation corpus. Only one trial's probes are retained during generation.
    with zipfile.ZipFile(npz, "w", allowZip64=True) as archive:
        for i in range(len(original["trials"])):
            row, x, future = _canonical_trial(path.parent, i, original, manifest, tokens, folder, streaming=streaming)
            corpus["trials"].append(row)
            if streaming:
                report, arrays = live.probe(
                    model, networks, tokens, row, x, max_tokens, future=future, background=background
                )
            else:
                report, arrays = _offline(model, tokens, row, x, max_tokens)
            golden["trials"].append(report)
            for key, values in arrays.items():
                with archive.open(f"trial_{i}_{key}.npy", "w", force_zip64=True) as file:
                    np.lib.format.write_array(file, np.ascontiguousarray(values), allow_pickle=False)
    normalized = folder / "corpus.json"
    write_json(normalized, corpus)
    golden.update(corpus_sha256=sha256(normalized), npz_sha256=sha256(npz))
    write_json(golden_path, golden)
    return normalized, golden_path
