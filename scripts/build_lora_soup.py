#!/usr/bin/env python3
"""Build an inference-only All-45 checkpoint from sibling causal Whisper runs.

--mode svd shares the immutable source backbone and retains the original ranks.
--mode fold writes a self-contained backbone and zeroes the adapter factors.
Use a fresh --out-dir. No recordings are needed for the optional fp64 probe.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import torch
from transformers import WhisperForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_wer2_causal import backbone_hash, check_run, cw, fd, has_weights, phase


def architecture(info):
    cfg = {**info.get("settings", {}), **info, **info.get("config", {})}
    fields = (
        "in_channels",
        "chunk_bins",
        "lookahead_bins",
        "stop_mode",
        "wait_token_id",
        "max_source_positions",
        "causal_unet",
        "adapt_augment",
    )
    return (
        cw.architecture_options(cfg),
        cfg.get("adapter_widths", cfg.get("widths")),
        {k: info.get(k) for k in fields},
    )


def parents(info):
    keys = ("init_from_ckpt_sha256", "init_from_teacher_sha256", "parent_sha256", "teacher_ckpt_sha256")
    provenance = {k: d[k] for d in (info.get("settings", {}), info, info.get("config", {})) for k in keys if d.get(k)}
    if not provenance or any(not isinstance(v, str) or len(v) != 64 for v in provenance.values()):
        raise ValueError("Missing parent checkpoint provenance")
    return provenance


def mean_delta(states, prefix):
    """Mean of products. Cross-worker B_i A_j terms must never enter the soup."""
    a, b = prefix + ".a.weight", prefix + ".b.weight"
    return sum(s[b].double() @ s[a].double() for s in states) / len(states)


def svd_factors(delta, rank):
    u, values, vh = torch.linalg.svd(delta.double(), full_matrices=False)
    root = values[:rank].sqrt()
    a, b = root[:, None] * vh[:rank], u[:, :rank] * root
    if rank > len(root):
        a = torch.nn.functional.pad(a, (0, 0, 0, rank - len(root)))
        b = torch.nn.functional.pad(b, (0, rank - len(root)))
    return a, b


@torch.no_grad()
def soup_state(states, *, mode, backbone=None):
    if not states or mode not in ("svd", "fold") or (mode == "fold") != (backbone is not None):
        raise ValueError("Only fold requires a private backbone")
    ref = states[0]
    for s in states:
        if s.keys() != ref.keys():
            raise ValueError("Different checkpoint keys")
        for name, v in s.items():
            if v.shape != ref[name].shape or v.dtype != ref[name].dtype or not torch.isfinite(v).all():
                raise ValueError(f"Shape, dtype or finiteness mismatch for {name}")
            if not v.is_floating_point() and not torch.equal(v, ref[name]):
                raise ValueError(f"Non-floating tensors differ for {name}")
    pairs = {k.removesuffix(".a.weight") for k in ref if k.endswith(".a.weight")}
    if not pairs or pairs != {k.removesuffix(".b.weight") for k in ref if k.endswith(".b.weight")}:
        raise ValueError("Incomplete LoRA pairs")
    out = {}
    for prefix in sorted(pairs):
        ka, kb = prefix + ".a.weight", prefix + ".b.weight"
        delta = mean_delta(states, prefix)
        if mode == "fold":
            weight = backbone.get_submodule(prefix.removeprefix("whisper.")).weight
            if weight.shape != delta.shape:
                raise ValueError(f"Incompatible backbone at {prefix}")
            weight.copy_(weight.double() + delta)
            out[ka], out[kb] = torch.zeros_like(ref[ka]), torch.zeros_like(ref[kb])
        else:
            a, b = svd_factors(delta, ref[ka].shape[0])
            out[ka], out[kb] = a.to(ref[ka]), b.to(ref[kb])
    for k, v in ref.items():
        if k in out:
            continue
        if not v.is_floating_point():
            out[k] = v.clone()
            continue
        total = torch.zeros_like(v, dtype=torch.double)
        for s in states:
            x = s[k].double()
            if k.startswith("day_input.") and k.endswith(".skew_raw"):
                x = 0.5 * (x - x.mT)
            total.add_(x)
        out[k] = (total / len(states)).to(v)
    if not all(torch.isfinite(t).all() for t in out.values()):
        raise ValueError("Nonfinite soup")
    return out


def verify_causality(model):
    """Exact full-output Jacobians on both sides of a chunk boundary, in bounded batches."""
    if model.lookahead_bins != 0 or model.unet_causal_mode not in cw.FRAME_CAUSAL_MODES or not model.adapter.causal:
        raise ValueError("Expected a frame-causal model")
    model.cpu().double().eval().requires_grad_(False)
    q = model.chunk_bins
    x = torch.randn(
        2 * q + 1,
        model.in_channels,
        dtype=torch.double,
        generator=torch.Generator().manual_seed(42),
        requires_grad=True,
    )
    h = model.encode([x, x[:1].detach()], day_ids=[0, 0], apply_jitter=False).last_hidden_state
    h = h[0, model.prefix_sink_bins : model.prefix_sink_bins + len(x)]
    basis = torch.eye(h.size(-1), dtype=torch.double)
    future, current = 0.0, []
    for t in (q - 1, q):
        sensitivity = 0.0
        for block in basis.split(16):
            (jac,) = torch.autograd.grad(h[t], x, grad_outputs=block, is_grads_batched=True, retain_graph=True)
            if not torch.isfinite(jac).all():
                raise ValueError("Nonfinite Jacobian")
            future = max(future, jac[:, t + 1 :].abs().max().item())
            sensitivity = max(sensitivity, jac[:, t].abs().max().item())
        current.append(sensitivity)
    with torch.no_grad():
        state = model.init_incremental_state(day_id=0, max_neural_bins=len(x))
        chunks = []
        for chunk in x.detach().split(q):
            hidden, _, state = model.encode_chunk_incremental(chunk[None], state, final=len(chunk) < q)
            chunks.append(hidden[0])
        error = (torch.cat(chunks) - h).abs().max().item()
    if future != 0.0 or min(current) <= 0.0 or not math.isfinite(error) or error > 1e-5:
        raise ValueError(f"Causality failure: future={future}, current={current}, parity={error}")
    return dict(future_grad_max=future, observed_grad_min=min(current), incremental_max_abs=error, frames=[q - 1, q])


def build(paths, out, mode, *, backbone_dir=None, verify=False):
    if len(paths) < 2 or out.exists():
        raise ValueError("Supply at least two checkpoints and an unused output directory")
    states, digests, sources = [], [], {}
    for path in paths:
        info = fd.read_run_info(path.parent)
        check_run(info)
        source = path.parent / "backbone"
        if not has_weights(source):
            source = backbone_dir or Path(info["settings"]["hf_model"])
        source = source.resolve(strict=True)
        if source not in sources:
            sources[source] = backbone_hash(source)
        signature = architecture(info), parents(info), sources[source], info["manifest"]
        if not states:
            expected, template, base = signature, info, source
        elif signature != expected:
            raise ValueError("Different architecture, parent, backbone or manifest")
        state, digest = fd.load_checkpoint(path)
        fd.verify_training_days(state["manifest"], info["manifest"])
        states.append(state["model"])
        digests.append(digest)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        run = Path(temp) / "soup"
        run.mkdir()
        dest = run / "backbone"
        backbone = None
        if mode == "fold":
            backbone = WhisperForConditionalGeneration.from_pretrained(base, local_files_only=True)
        weights = soup_state(states, mode=mode, backbone=backbone)
        del states
        if mode == "fold":
            backbone.save_pretrained(dest, safe_serialization=True)
            # Keep the exact tokenizer, special tokens and decoding constraints.
            for p in base.iterdir():
                if p.is_file() and p.suffix in (".json", ".txt", ".model") and not p.name.endswith(".index.json"):
                    shutil.copyfile(p, dest / p.name)
            del backbone
        else:
            dest.symlink_to(base, target_is_directory=True)
        provenance = dict(mode=mode, input_sha256=digests, parent=expected[1], source_backbone_sha256=expected[2])
        info = dict(
            template, soup=provenance, settings=dict(template["settings"], hf_model=str(out.resolve() / "backbone"))
        )
        phase.write_json(run / "run.json", info)
        fd.save_checkpoint(run / "FINAL_EMA.pt", dict(model=weights, manifest=info["manifest"], soup=provenance))
        restored, _ = cw.load_causal_model(run)
        state, digest = fd.load_checkpoint(run / "FINAL_EMA.pt")
        cw.restore(restored, state["model"])
        restored.configure("zero_shot", adapt_augment="off")
        report = dict(output_sha256=digest, **provenance)
        if verify:
            report["causality"] = verify_causality(restored)
        phase.write_json(run / "soup.json", report, pretty=True)
        run.rename(out)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val-only", action="store_true", required=True)
    p.add_argument("--checkpoints", "--inputs", nargs="+", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--backbone-dir", type=Path)
    p.add_argument("--mode", choices=("svd", "fold"), required=True)
    p.add_argument("--verify-causality", action="store_true")
    args = p.parse_args(argv)
    print(
        json.dumps(
            build(
                args.checkpoints,
                args.out_dir,
                args.mode,
                backbone_dir=args.backbone_dir,
                verify=args.verify_causality,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
