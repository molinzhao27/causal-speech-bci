"""Verify the shipped Studio files, independently of the input directory."""
import argparse
import json
from pathlib import Path

from compare_metal import FILES, digest
from stage_validation import validation_signals


def verify_qwen(app, source):
    shipped = app / source.name
    if not source.exists():
        if shipped.exists():
            raise ValueError("Unexpected embedded Qwen3.5 pack")
        return
    manifest = "qwen35_manifest.json"
    files = {"qwen35_weights.bin": "weightSHA256", "qwen35_tokenizer.json": "tokenizerSHA256"}
    if not shipped.is_dir() or {p.name for p in shipped.iterdir()} != {*files, manifest}:
        raise ValueError("Unexpected Qwen3.5 bundle contents")
    if any(p.is_symlink() or not p.is_file() for p in shipped.iterdir()):
        raise ValueError("Expected regular Qwen3.5 resources")
    if digest(source / manifest) != digest(shipped / manifest):
        raise ValueError("Embedded Qwen3.5 manifest differs from input")
    info = json.loads((shipped / manifest).read_text())
    if (info["schema"] != 1 or info["modelName"] not in {"Qwen/Qwen3.5-0.8B-Base", "Qwen/Qwen3.5-2B-Base"}
            or (shipped / "qwen35_weights.bin").stat().st_size != info["weightBytes"]):
        raise ValueError("Unexpected embedded Qwen3.5 model")
    for filename, key in files.items():
        if digest(shipped / filename) != info[key]:
            raise ValueError(f"Embedded SHA-256 mismatch for {filename}")
    print(f"Verified optional {info['modelName']} · {info['weightBytes']} bytes")


def verify(app, pack, recordings):
    sidecars = set(FILES[1:])
    required = sidecars | {
        "metal_weights.bin", "bundle_manifest.json", "default.metallib",
        "conversation_pack.bin", "conversation_pack.json", "iphone_benchmark_bundle.json",
    }
    for filename in sorted(required):
        file = app / filename
        if not file.is_file() or file.is_symlink() or not file.stat().st_size:
            raise ValueError(f"Missing or empty embedded resource {filename}")
    for name, source in (("bundle_manifest.json", pack), ("conversation_pack.json", recordings)):
        if digest(app / name) != digest(source / name):
            raise ValueError(f"Embedded {name} differs from staged manifest")
    with (app / "default.metallib").open("rb") as stream:
        if stream.read(4) != b"MTLB":
            raise ValueError("Malformed default.metallib")

    model, clips, sample = [
        json.loads((app / name).read_text()) for name in
        ("bundle_manifest.json", "conversation_pack.json", "iphone_benchmark_bundle.json")
    ]
    if not all(m["split"] == "val" and m["val_index_sha256"] == model["val_index_sha256"]
               for m in (model, clips, sample)):
        raise ValueError("The model and all recordings must share the validation index")
    if (model["is_architecture_stub"] is not False or model["arch_variant"] != "metal"
            or model["in_channels"] != 512 or model["schema_version"] != 3
            or model.get("lookahead_bins", 0) != 0 or model["metal"]["lookahead_bins"] != 0
            or clips["participant"] != "T15" or clips["file"] != "conversation_pack.bin"):
        raise ValueError("Expected a trained T15 Metal bundle and T15 conversation pack")
    signals = validation_signals(model, sample, app)
    metal = model["metal"]
    if set(metal["sidecar_sha256"]) != sidecars:
        raise ValueError("Incorrect Metal sidecar set")
    if (app / "metal_weights.bin").stat().st_size != metal["weight_bytes"]:
        raise ValueError("Embedded Metal weight size mismatch")
    expected = {
        **metal["sidecar_sha256"],
        "metal_weights.bin": metal["weight_sha256"],
        "conversation_pack.bin": clips["sha256"],
    }
    for filename, checksum in sorted(expected.items()):
        if digest(app / filename) != checksum:
            raise ValueError(f"Embedded SHA-256 mismatch for {filename}")
        print(f"Verified {filename} SHA-256 {checksum}")
    print(f"Verified {len(required)} resources and {len(signals)} recordings for checkpoint {model['checkpoint_sha256'][:8]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-only", action="store_true", required=True)
    parser.add_argument("app", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("recordings", type=Path)
    parser.add_argument("--optional-lm", type=Path, action="append", default=[])
    args = parser.parse_args()
    try:
        verify(args.app, args.pack, args.recordings)
        for optional_lm in args.optional_lm:
            verify_qwen(args.app, optional_lm)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Studio verification failed. {error}\n")
