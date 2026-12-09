"""Materialize the Python benchmark's checkpoint-matched validation inputs for Swift."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import h5py

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from bit_experiments import coreml_ane_profiler as profiler, fettuccine_data as fd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-only", action="store_true", required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/t15_b2t25_cache.h5")
    parser.add_argument("--wer-trials", type=int, default=1,
                        help="First N eligible validation trials, 0 = the full checkpoint cohort")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.wer_trials < 0 or args.out.exists():
        parser.error("Specify a new output directory and a nonnegative trial count")
    manifest = json.loads((args.bundle / "bundle_manifest.json").read_text())
    info = fd.read_run_info(args.checkpoint_dir)
    if manifest["split"] != "val" or info["manifest"]["val_index_sha256"] != manifest["val_index_sha256"]:
        parser.error("Validation index mismatch")
    checkpoint, digest = fd.load_checkpoint(args.checkpoint_dir / "BEST.pt")
    if digest != manifest["checkpoint_sha256"] or checkpoint["manifest"] != info["manifest"]:
        parser.error("Bundle checkpoint mismatch")
    local = args.checkpoint_dir / "backbone"
    tok = fd.load_tokenizer(local if local.is_dir() else info["settings"]["hf_model"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp, h5py.File(args.data, "r") as cache:
        out = Path(tmp) / "corpus"
        (out / "Spikes").mkdir(parents=True)
        val, indices = profiler.historical_validation(cache, info["manifest"], manifest)
        rows = []
        for i in indices[:args.wer_trials or None]:
            raw = val.spikes(i).numpy()
            name = f"Spikes/trial_{i}.bin"
            raw.astype("<f4", copy=False).tofile(out / name)
            rows.append(dict(trial_id=i, day=int(val.days[i]), bins=len(raw), ref=val.reference(i), spikes_file=name))
        corpus = dict(split="val", val_index_sha256=val.signature(), dtype="fp32", chunk_bins=16, bin_ms=20,
                      flush_bins=round(info["settings"]["final_flush_pad_ms"] / 20),
                      config=dict(clean_up_tokenization_spaces=bool(tok.clean_up_tokenization_spaces)), trials=rows)
        (out / "iphone_benchmark_bundle.json").write_text(json.dumps(corpus))
        os.rename(out, args.out)
    print(f"Wrote {len(rows)}/{len(indices)} validation trials to {args.out}")


if __name__ == "__main__":
    main()
