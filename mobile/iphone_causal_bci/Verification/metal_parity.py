#!/usr/bin/env python3
"""Compare Mac numerical probes against the original PyTorch layers and search.

This code never uses the Metal binary to construct its reference. The only
recordings come from the matching, validation-only replay corpus.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from transformers.modeling_outputs import BaseModelOutput

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from bench_coreml_v2d import RuntimeDecoder
from export_causal_v2d_ane import load_checkpoint
from make_metal_fixture import SHAPES, make_model, model_fingerprint

from bit_experiments import coreml_ane_quant as quant
from bit_experiments import coreml_ane_v2d as ane
from bit_experiments.coreml_ane_profiler import verify_pytorch_parity


def simulate(w, mode):
    """Materialize directly from the checkpoint, without the packer or its unpacker."""
    w = w.half().cpu()
    if mode == "fp16":
        return w.float()
    if mode == "w8":
        encoding = quant._Encoding("linear", 8, 0)
        return torch.from_numpy(quant._simulate(w.numpy(), encoding)[0]).float()
    levels = {"w4": 15, "w6": 63}[mode]
    shape = w.shape
    if w.ndim == 3:
        w = w.transpose(1, 2)
    width = w.shape[1:]
    w = w.flatten(1).float()
    n = w.shape[1]
    # Avoid letting tail padding affect the final group.
    z = torch.cat((w, w[:, -1:].expand(-1, -n % 32)), dim=1).view(len(w), -1, 32)
    lo, hi = z.amin(-1, keepdim=True), z.amax(-1, keepdim=True)
    step = ((hi - lo) / levels).half().float()
    codes = ((z - lo) / torch.where(step == 0, 1.0, step)).round().clamp(0, levels)
    result = (codes * step + lo).half().float().flatten(1)[:, :n].reshape(len(w), *width)
    return result.transpose(1, 2) if len(shape) == 3 else result


def prepare(model, mode):
    enc = ane.Encoder(model, False, "matmul4d").eval()
    dec = ane.Decoder(model, False, "matmul4d").eval()
    # The native exporter seeds sinks before weight quantization.
    seeds = {k: v.half().float() for k, v in enc.sinks().items()}
    positions = model.whisper.model.decoder.embed_positions.weight.half().float()
    for network in (enc, dec):
        for name, weight in network.named_parameters():
            if weight.ndim >= 2 and name.endswith("weight") and not name.startswith("ctc_head"):
                weight.copy_(simulate(weight, mode))
            else:
                weight.copy_(weight.half().float())
    enc.frontend.smooth.copy_(enc.frontend.smooth.half().float())
    for layer in dec.layers:
        for op in (layer.self_attn.k_proj, layer.self_attn.v_proj):
            op.register_forward_hook(lambda _m, _args, output: output.half().float())
    return enc, dec, seeds, positions


def encode(model, enc, seeds, raw, day, *, keep_history=False):
    n, _c = raw.shape
    s = model.prefix_sink_bins
    padded = (n + 15) // 16 * 16
    valid = (~(raw == -100).all(1)).float()
    raw = F.pad(raw.half().float(), (0, 0, 0, padded - n))[None]
    valid = F.pad(valid, (0, padded - n)).view(1, 1, 1, padded)
    affine = [x.half().float() for x in ane.day_affine(model, day)]
    # A single full-sequence causal reference with no host cache shuffling.
    neural = enc.frontend(raw, valid, *affine)[:, :n]
    pos = enc.embed_positions[s : s + n]
    # Past the table, both streaming runtimes extend the sinusoidal basis.
    if len(pos) < n:
        half = pos.shape[1] // 2
        freq = torch.exp(torch.arange(half) * (-math.log(10000.0) / max(1, half - 1)))
        phase = torch.arange(s + len(pos), s + n)[:, None] * freq
        pos = torch.cat((pos, torch.cat((phase.sin(), phase.cos()), dim=-1)))
    x = F.gelu(F.gelu(neural)) + (pos + enc.mode_embedding[0]).half().float()
    # The FIFO reserves a complete chunk before any query in that chunk.
    # Build a dense absolute-time mask, independent of the GPU ring layout.
    cap = model.max_source_positions - s
    row = torch.arange(n)[:, None]
    col = torch.arange(-s, n)[None, :]
    visible = (col < 0) | ((col <= row) & (col >= (row // 16 + 1) * 16 - cap))
    mask = (~visible).float()[None, None] * -10000.0
    for i, layer in enumerate(enc.layers):
        norm = layer.self_norm(x)
        k, v = layer.self_attn.kv(norm)
        k = torch.cat((seeds["enc_k_cache"][i : i + 1], k.half().float()), 2)
        v = torch.cat((seeds["enc_v_cache"][i : i + 1], v.half().float()), 2)
        x = layer.ffn(x + layer.self_attn(norm, k, v, mask))
    hidden = enc.norm(x)
    cross = [
        torch.cat((seeds["cross_" + key + "_cache"], v.half().float()), 2)
        for key, v in zip(("k", "v"), enc.cross(hidden))
    ]
    skip = max(0, padded - cap)
    if skip and not keep_history:
        cross = [torch.cat((v[:, :, :s], v[:, :, s + skip :]), 2) for v in cross]
    blank = enc.ctc_head(neural if enc.adapter_ctc else hidden).softmax(-1)[..., 0].half().float()
    return hidden, blank, cross


class TorchLogits:
    """Run the checkpoint's PyTorch decoder, including true three-parent reorders."""

    def __init__(self, dec, positions, cross):
        self.dec = dec
        self.positions = positions
        self.k, self.v = cross
        self.heads = self.k.shape[1]
        self.head_dim = self.k.shape[-1]
        self.cm = torch.zeros(1, 1, 1, self.k.shape[2])

    def prefill(self, ids):
        n = len(ids)
        slots = torch.zeros(len(self.dec.layers) * self.heads, 3, n, self.head_dim)
        mask = torch.full((n, n), -10000.0).triu(1)[None, None]
        logits, self.sk, self.sv = self.dec.decode(
            torch.tensor(ids),
            self.positions[:n][None],
            mask,
            self.cm,
            None,
            self.k,
            self.v,
            slots,
            slots,
            prefill=True,
            beams=1,
        )
        return logits[0, 0].numpy()

    def step(self, tokens, parents, position):
        assert position == self.sk.shape[2]
        mask = torch.zeros(1, 1, 1, position + 1)
        # The v2d reference drops the oldest FIFO slot. Prepend an unused
        # row for a compact cache that grows with this particular prompt.
        matrix = torch.eye(3)[parents] if len(tokens) == 3 else None
        pad = lambda a: F.pad(a, (0, 0, 1, 0))
        logits, self.sk, self.sv = self.dec.decode(
            torch.tensor(tokens),
            self.positions[position][None, None],
            mask,
            self.cm,
            matrix,
            self.k,
            self.v,
            pad(self.sk),
            pad(self.sv),
            prefill=False,
            beams=len(tokens),
        )
        return logits[0].numpy()

    def decode_step_b1(self, token, position):
        return self.step([token], None, position)[0].astype("f2")

    def decode_step_b3(self, tokens, parents, position):
        return self.step(tokens, parents, position).astype("f2")


def compare(a, b):
    if a.shape != b.shape:
        raise ValueError("Probe geometry mismatch")
    result = verify_pytorch_parity({"tensor": a}, {"tensor": b})["tensor"]
    delta = a.astype("f8") - b.astype("f8")
    result["rmse"] = float(np.sqrt((delta * delta).mean()))
    return result


class FullPrefixDecoder(RuntimeDecoder):
    """Independent arbitrary-width search without a KV reorder or a three-slot ABI."""

    def __call__(self, encoder_outputs, decoder_input_ids, past_key_values=None, use_cache=True):
        if past_key_values is not None:
            raise ValueError("Wide reference must replay every prefix")
        logits = torch.stack([self.prefill(ids) for ids in decoder_input_ids.tolist()])
        return SimpleNamespace(logits=logits, past_key_values=None)


def read_input(corpus, data, provenance, channels):
    ref = json.loads(corpus.read_text())
    if (
        data["split"] != "val"
        or ref["split"] != "val"
        or ref["val_index_sha256"] != data["val_index_sha256"]
        or any(data[k] != provenance[k] for k in ("val_index_sha256", "checkpoint_sha256"))
    ):
        raise ValueError("Validation probes and checkpoint must match")
    (trial,) = [t for t in ref["trials"] if t["trial_id"] == data["trial"]]
    if (
        trial["trial_id"] != data["trial"]
        or trial["day"] != data["day"]
        or trial["spikes_file"] != f"Spikes/trial_{data['trial']}.bin"
        or not 1 <= data["bins"] <= trial["bins"] + ref["flush_bins"]
    ):
        raise ValueError("Invalid probe trial")
    raw = np.fromfile(corpus.parent / trial["spikes_file"], {"fp16": "<f2", "fp32": "<f4"}[ref["dtype"]])
    raw = torch.from_numpy(raw.reshape(trial["bins"], channels)).float()
    return F.pad(raw, (0, 0, 0, ref["flush_bins"]))[: data["bins"]]


@torch.inference_mode()
def evaluate(model, provenance, corpus, probe, networks, *, wide=False):
    meta = json.loads((probe / "probe.json").read_text())
    raw = read_input(corpus, meta, provenance, model.in_channels)
    enc, dec, seeds, pos = networks
    hidden, blank, cross = encode(model, enc, seeds, raw, meta["day"])
    runtime = TorchLogits(dec, pos, cross)
    ids = meta["prefix"]
    rows = [runtime.prefill(ids)[None]]
    for i, (tokens, parents) in enumerate(zip(meta["tokens"], meta["parents"], strict=True)):
        rows.append(runtime.step(tokens, parents, len(ids) + i))
    reference = {
        "hidden": hidden.numpy().ravel(),
        "blank": blank.numpy().ravel(),
        "logits": np.concatenate(rows).ravel(),
    }
    result = {k: compare(v, np.fromfile(probe / (k + ".f32"), "<f4")) for k, v in reference.items()}
    # Search, independently of the Swift/Metal implementation.
    decoder = RuntimeDecoder(runtime, model)
    orig = runtime.prefill
    runtime.prefill = lambda x: orig(x).astype("f2")
    args = BaseModelOutput(last_hidden_state=hidden), ids, [[]], meta.get("max_tokens", 12)
    decoder.beams = 1
    greedy = decoder.streaming_greedy(*args, allow_empty_start=True, allow_wait=False).tokens[0]
    decoder.beams = 3
    beam = decoder.streaming_beam(*args, beam_size=3, length_penalty=0.2, allow_wait=False).tokens[0]
    result.update(
        greedy=greedy,
        beam3=beam,
        future_boundaries=meta["future_boundaries"],
        max_future_delta=meta["max_future_delta"],
        max_tail_score_delta=meta["max_tail_score_delta"],
    )
    result["greedy_equal"] = greedy == meta["beam_ids"]["1"]
    result["beam3_equal"] = beam == meta["beam_ids"]["3"]
    result["tokens_equal"] = result["greedy_equal"] and result["beam3_equal"]
    if wide and "8" in meta["beam_ids"]:
        wide_decoder = FullPrefixDecoder(runtime, model)
        ids8 = wide_decoder.streaming_beam(*args, beam_size=8, length_penalty=0.2, allow_wait=False).tokens[0]
        result["beam8_equal"] = ids8 == meta["beam_ids"]["8"]
    result["trial"] = meta["trial"]
    result["logit_count"] = reference["logits"].size
    return result


def jacobian(model, raw, day):
    """FP64 derivative of one causal encoder scalar with respect to *future* inputs."""
    m = model.double()
    x = raw[:32].double().requires_grad_()
    h = m.encode([x], day_ids=[day], apply_jitter=False).last_hidden_state[0, m.prefix_sink_bins :]
    largest = 0.0
    for t in (0, 7, 15, 16, 23, 30):
        (grad,) = torch.autograd.grad(h[t, :8].sum(), x, retain_graph=True)
        if not grad.isfinite().all() or not grad[: t + 1].abs().max().is_nonzero():
            raise AssertionError("Vacuous future-gradient probe")
        largest = max(largest, float(grad[t + 1 :].abs().max()))
    return largest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val-only", action="store_true", required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint-dir", type=Path)
    source.add_argument("--fixture-arch", choices=SHAPES)
    p.add_argument("--fixture-seed", type=int, default=42)
    p.add_argument(
        "--fixture-frontend", choices=["frame_ln", "frame_ln_stationary"], default="frame_ln_stationary"
    )
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--jacobian", action="store_true")
    p.add_argument(
        "--check-beam8",
        action="store_true",
        help="Also replay each captured beam-8 endpoint from scratch in PyTorch",
    )
    args = p.parse_args()
    torch.set_num_threads(3)
    probes = (
        [args.probe]
        if (args.probe / "probe.json").is_file()
        else sorted(p.parent for p in args.probe.glob("trial_*/probe.json"))
    )
    if not probes:
        raise ValueError("No completed validation probe")
    specs = [json.loads((p / "probe.json").read_text()) for p in probes]
    if args.check_beam8 and not any("8" in s["beam_ids"] for s in specs):
        raise ValueError("No beam-8 endpoint in probe")
    info = json.loads(args.corpus.read_text())
    if (
        info["split"] != "val"
        or any(s["split"] != "val" for s in specs)
        or len({s["trial"] for s in specs}) != len(specs)
        or len({s["quant"] for s in specs}) != 1
    ):
        raise ValueError("Expected a homogeneous validation cohort")
    if args.fixture_arch:
        if not all(s["is_architecture_stub"] for s in specs):
            raise ValueError("Fixtures must be labelled as architecture stubs")
        model, _ = make_model(args.fixture_arch, args.fixture_seed, args.fixture_frontend)
        # Only this generator's fixed validation input path is accepted.
        data = (args.corpus.parent / "Spikes" / "trial_0.bin").read_bytes()
        provenance = {
            "checkpoint_sha256": model_fingerprint(model),
            "val_index_sha256": hashlib.sha256(data).hexdigest(),
        }
    else:
        model, _, provenance = load_checkpoint(args.checkpoint_dir, metal=True)
    if args.jacobian:
        metadata = specs[0]
        raw = read_input(args.corpus, metadata, provenance, model.in_channels)
        if len(raw) < 32:
            raise ValueError("Jacobian verification requires at least 32 frames")
        delta = jacobian(model, raw, metadata["day"])
        print(json.dumps({"future_jacobian": delta, "boundaries": 6}))
        if delta != 0:
            raise SystemExit(1)
        return
    with torch.inference_mode():
        networks = prepare(model, specs[0]["quant"])
    failed = []
    for probe in probes:
        result = evaluate(model, provenance, args.corpus, probe, networks, wide=args.check_beam8)
        print(json.dumps(result, sort_keys=True), flush=True)
        if (
            not result["tokens_equal"]
            or result.get("beam8_equal") is False
            or result["max_future_delta"] != 0
            or result["blank"]["max_abs_diff"] > 0.002
            or result["hidden"]["max_abs_diff"] > 0.05
            or result["hidden"]["rmse"] > 0.005
            or result["logits"]["max_abs_diff"] > 0.05
            or result["logits"]["rmse"] > 0.005
            or result["logits"]["cosine_similarity"] < 0.99999
        ):
            failed.append(result["trial"])
    if failed:
        raise SystemExit(f"Numerical parity failed on trials {failed}")


if __name__ == "__main__":
    main()
