#!/usr/bin/env python3
"""Compare Mac numerical probes against the original PyTorch layers and search.

The ordinary reference quantizes the checkpoint independently. The optional
fitted reference reads the calibrated coefficients and independently executes
the PyTorch model. Both take recordings only from the matching validation corpus.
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
from export_sirloin_metal_pack import load_metal_checkpoint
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


def cache_values(x, compact, precision="q8_0"):
    """Per-head, per-position symmetric codes with a binary16 scale."""
    if not compact:
        return x.half().float()
    if precision == "q8_cross_blocks":
        if x.shape[-1] != 64:
            raise ValueError("Invalid grouped KV width")
        return cache_values(x.reshape(*x.shape[:-1], 2, 32), True).reshape_as(x)
    limit = 1023 if precision == "q11_0" else 127
    scale = (x.abs().amax(dim=-1, keepdim=True) / limit).half().float()
    codes = (x / torch.where(scale == 0, 1, scale)).round().clamp(-limit, limit)
    return (codes * scale).half().float()


def packed_name(name, stack):
    """Map independent PyTorch modules to the export's joint projection groups."""
    name = name.removesuffix(".weight")
    if name.startswith("vocabulary."):
        return "vocab"
    if name.startswith(("cross_k.", "cross_v.")):
        return "cross_kv"
    if name.startswith("frontend."):
        key = name.removeprefix("frontend.").removeprefix("adapter.")
        key = key.replace("bottleneck.", "mid.").replace(".convs.", ".")
        if key.startswith(("down.", "mid.", "refine.")) and key.endswith(".4"):
            key = key[:-1] + "1"
        return key
    _, layer, op = name.split(".", 2)
    key = {
        "self_attn.q_proj": "qkv",
        "self_attn.k_proj": "qkv",
        "self_attn.v_proj": "qkv",
        "self_attn.out_proj": "out",
        "cross_attn.q_proj": "cross_q",
        "cross_attn.out_proj": "cross_out",
        "fc1": "fc1",
        "fc2": "fc2",
    }[op]
    return f"{stack}.{layer}.{key}"


def prepare(model, mode, kv_cache="fp16", overrides=None, *, fp32_preprocess=False):
    # Share the folded coefficients with the direct bidirectional model call.
    ane.fold_lora_modules(model)

    enc = ane.Encoder(model, False, "matmul4d").eval()
    dec = ane.Decoder(model, False, "matmul4d").eval()
    # The native exporter seeds sinks before weight quantization.
    seeds = {k: v.half().float() for k, v in enc.sinks().items()}
    positions = model.whisper.model.decoder.embed_positions.weight.half().float()
    for network in (enc, dec):
        for name, weight in network.named_parameters():
            if weight.ndim >= 2 and name.endswith("weight") and not name.startswith("ctc_head"):
                key = packed_name(name, "enc" if network is enc else "dec")
                precision = mode
                if mode == "mixed_w4_w6":
                    precision = "w4" if key.endswith((".fc1", ".fc2")) else "w6"
                if overrides and key in overrides:
                    precision = {16: "fp16", 8: "w8", 6: "w6", 4: "w4"}[overrides[key]]
                weight.copy_(simulate(weight, precision))
            else:
                weight.copy_(weight.half().float())
    return apply_boundaries(model, (enc, dec, seeds, positions), kv_cache, fp32_preprocess)


def apply_boundaries(model, networks, kv_cache, fp32_preprocess):
    """Apply the same seed and decoder-self boundaries for both reference sources."""
    enc, dec, seeds, positions = networks
    if kv_cache not in ("fp16", "q8_0", "q8_decoder", "q8_source", "q8_cross", "q11_0", "q8_cross_blocks"):
        raise ValueError("Unknown cache precision")
    if (
        kv_cache in ("q11_0", "q8_cross_blocks")
        and model.whisper.config.d_model != 64 * model.whisper.config.encoder_attention_heads
    ):
        raise ValueError("Q11 and grouped cross KV require 64-wide attention heads")
    enc.kv_cache = kv_cache
    for key, value in seeds.items():
        compact = kv_cache in ("q8_0", "q8_source", "q11_0") if key.startswith("enc_") else kv_cache != "fp16"
        seeds[key] = cache_values(value, compact, kv_cache)
    enc.fp32_preprocess = fp32_preprocess
    if not fp32_preprocess:
        enc.frontend.smooth.copy_(enc.frontend.smooth.half().float())

    def self_boundary(_m, _args, output):
        heads = model.whisper.config.decoder_attention_heads
        rows = output.reshape(*output.shape[:-1], heads, -1)
        return cache_values(rows, kv_cache in ("q8_0", "q8_decoder", "q11_0"), kv_cache).reshape_as(output)

    for layer in dec.layers:
        for op in (layer.self_attn.k_proj, layer.self_attn.v_proj):
            op.register_forward_hook(self_boundary)
    return enc, dec, seeds, positions


def fitted_reference(model, path, provenance, probe):
    """Check provenance before the calibration module reads any fitted coefficients."""
    manifest = json.loads((path / "bundle_manifest.json").read_text())
    cal = manifest.get("calibration") or {}
    if (
        manifest.get("split") != "val"
        or manifest.get("arch_variant") != "metal"
        or not probe.get("fitted_weights")
        or probe.get("fp32_preprocess")
        or manifest["day_affines"]["dtype"] != "<f2"
        or cal.get("split") != "train"
        or not cal.get("packed_bytes")
        or not cal.get("train_index_sha256")
        or cal["train_index_sha256"] != provenance.get("train_index_sha256")
        or any(manifest.get(k) != provenance[k] for k in ("checkpoint_sha256", "val_index_sha256"))
        or manifest["metal"]["weight_sha256"] != probe["weight_sha256"]
        or manifest["quant"] != probe["quant"]
    ):
        raise ValueError("Expected the matching training-calibrated Metal validation pack")
    # This optional reader checks the weight and sidecar digests, day
    # transforms, positions, tensor coverage and model geometry independently.
    from bit_experiments.sirloin_quant_calib import packed_networks

    networks = packed_networks(model, path, provenance)
    return apply_boundaries(model, networks, probe.get("kv_cache", "fp16"), False)


def day_parameters(model, enc, day):
    affine = ane.day_affine(model, day)
    return affine if enc.fp32_preprocess else [x.half().float() for x in affine]


def encode(model, enc, seeds, raw, day, *, keep_history=False, blank_winners=False):
    n, _c = raw.shape
    s = model.prefix_sink_bins
    padded = (n + 15) // 16 * 16
    valid = (~(raw == -100).all(1)).float()
    raw = F.pad(raw.half().float(), (0, 0, 0, padded - n))[None]
    valid = F.pad(valid, (0, padded - n)).view(1, 1, 1, padded)
    affine = day_parameters(model, enc, day)
    # A single full-sequence causal reference with no host cache shuffling.
    neural = enc.frontend(raw, valid, *affine)[:, :n]
    pos = enc.embed_positions[s : s + n]
    # Past the table, both streaming runtimes extend the sinusoidal basis.
    if len(pos) < n:
        half = pos.shape[1] // 2
        freq = torch.exp(torch.arange(half) * (-math.log(10000.0) / max(1, half - 1)))
        phase = torch.arange(s + len(pos), s + n)[:, None] * freq
        pos = torch.cat((pos, torch.cat((phase.sin(), phase.cos()), dim=-1)))
    entry = F.gelu(neural) if enc.single_gelu else F.gelu(F.gelu(neural))
    x = entry + (pos + enc.mode_embedding[0]).half().float()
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
        k = torch.cat(
            (
                seeds["enc_k_cache"][i : i + 1],
                cache_values(k, enc.kv_cache in ("q8_0", "q8_source", "q11_0"), enc.kv_cache),
            ),
            2,
        )
        v = torch.cat(
            (
                seeds["enc_v_cache"][i : i + 1],
                cache_values(v, enc.kv_cache in ("q8_0", "q8_source", "q11_0"), enc.kv_cache),
            ),
            2,
        )
        x = layer.ffn(x + layer.self_attn(norm, k, v, mask))
    hidden = enc.norm(x)
    cross = [
        torch.cat(
            (seeds["cross_" + key + "_cache"], cache_values(v, enc.kv_cache != "fp16", enc.kv_cache)),
            2,
        )
        for key, v in zip(("k", "v"), enc.cross(hidden))
    ]
    skip = max(0, padded - cap)
    if skip and not keep_history:
        cross = [torch.cat((v[:, :, :s], v[:, :, s + skip :]), 2) for v in cross]
    ctc = enc.ctc_head(neural if enc.adapter_ctc else hidden)
    blank = ctc.softmax(-1)[..., 0].half().float()
    if blank_winners:
        return hidden, blank, cross, ctc.argmax(dim=-1) == 0
    return hidden, blank, cross


def revision_reference(model, enc, raw, day):
    """Check the dense bidirectional network and the unmodified model entry point."""
    n = len(raw)
    s = model.prefix_sink_bins
    if n < 1 or n + s > len(enc.embed_positions):
        raise ValueError("Revision exceeds the position table after reserving prefix sinks")
    padded = (n + 15) // 16 * 16
    valid = F.pad((~(raw == -100).all(1)).float(), (0, padded - n)).view(1, 1, 1, padded)
    rounded = raw.half().float()
    spikes = F.pad(rounded, (0, 0, 0, padded - n))[None]
    affine = day_parameters(model, enc, day)
    # The U-Net may need a whole 16-bin block, while the position table
    # has room for exactly the arrived rows plus the sink prefix. At full
    # capacity, trim only frontend padding before the position lookup.
    trim = None
    if padded + s > len(enc.embed_positions):
        trim = enc.frontend.register_forward_hook(lambda _module, _args, x: x[:, :n])
    try:
        mask = torch.zeros(1, 1, 1, (n if trim is not None else padded) + s)
        mask[..., n + s :] = -10000.0
        k, v, hidden = enc(spikes, valid, *affine, mask)
    finally:
        if trim is not None:
            trim.remove()

    def direct():
        return model.encode(
            [rounded], day_ids=[day], apply_jitter=False, bidirectional=True
        ).last_hidden_state

    # The FP32 pack uses the original day transform and smoothing module.
    # A legacy pack also needs a second call matching the two binary16 input
    # transformations. The rest of both models remains native PyTorch.
    original = direct()
    cross = [cache_values(t[:, :, : n + s], enc.kv_cache != "fp16", enc.kv_cache) for t in (k, v)]
    if enc.fp32_preprocess:
        return hidden[:, : n + s], original, original, cross
    gaussian = model.augment.grid
    gaussian = (-gaussian.square() / (2 * model.augment.eval_smooth_sd**2)).exp()
    gaussian = (gaussian / gaussian.sum()).half().float()
    weight, bias = model.day_input.export_effective_affine(day)
    weight, bias = weight.half().float(), bias.half().float()

    def smooth(_module, args, output):
        (x,) = args
        pad = x.eq(-100).all(-1, keepdim=True)
        signal = F.pad(x.masked_fill(pad, 0).transpose(1, 2), (6, 0))
        taps = gaussian.expand(x.shape[-1], 1, -1)
        result = F.conv1d(signal, taps, groups=x.shape[-1]).transpose(1, 2).masked_fill(pad, -100)
        return (result, *output[1:]) if isinstance(output, tuple) else result

    def align(_module, args, _output):
        return F.linear(args[0], weight, bias)

    smoothing = model.augment.register_forward_hook(smooth)
    alignment = model.day_input.register_forward_hook(align)
    try:
        deployed = direct()
    finally:
        smoothing.remove()
        alignment.remove()
    return hidden[:, : n + s], deployed, original, cross


class TorchLogits:
    """Run the checkpoint's PyTorch decoder, including true three-parent reorders."""

    def __init__(self, dec, positions, cross):
        self.dec = dec
        self.positions = positions
        self.k, self.v = cross
        self.heads = self.k.shape[1]
        self.head_dim = self.k.shape[-1]
        self.cm = torch.zeros(1, 1, 1, self.k.shape[2])
        self.fp16_classification = False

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
        values = logits[0, 0].numpy()
        return values.astype("f2") if self.fp16_classification else values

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
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite parity probe")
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
    path = corpus.parent / trial["spikes_file"]
    if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError("Missing or redirected validation signal")
    raw = np.fromfile(path, {"fp16": "<f2", "fp32": "<f4"}[ref.get("dtype", "fp16")])
    raw = torch.from_numpy(raw.reshape(trial["bins"], channels)).float()
    return F.pad(raw, (0, 0, 0, ref["flush_bins"]))[: data["bins"]]


def greedy_margin(runtime, prefix, reference, actual, eos):
    """Measure the FP16 score gap at the first divergent greedy decision.

    Replay only the common path in PyTorch. Both scores come from the same
    classification row, so the log softmax denominator cancels. This
    diagnostic never changes whether an ID comparison passed.
    """
    if reference == actual:
        raise ValueError("Expected different greedy outputs")
    row = runtime.prefill(prefix)
    for i, (wanted, got) in enumerate(zip([*reference, eos], [*actual, eos])):
        if wanted != got:
            if not 0 <= wanted < len(row) or not 0 <= got < len(row):
                raise ValueError("Greedy decision outside the vocabulary")
            scores = np.asarray(row, dtype=np.float16)
            gap = float(scores[wanted]) - float(scores[got])
            if not np.isfinite(gap):
                raise ValueError("Nonfinite greedy decision margin")
            return gap
        if wanted == eos:
            break
        row = runtime.decode_step_b1(wanted, len(prefix) + i)
    raise ValueError("No distinct decision before EOS")


@torch.inference_mode()
def check_future_coverage(meta, vocab_size):
    """Older probes measured features only. Require complete rows for the new prefix check."""
    if "future_logits_compared" not in meta:
        return
    rows = meta["future_boundaries"]
    count = meta["future_logits_compared"]
    width = vocab_size if meta["arch_variant"] == "metal" else 0
    if (
        type(rows) is not int
        or type(count) is not int
        or rows < 0
        or count != rows * width
        or (count and not meta.get("future_kv_bytes_compared"))
    ):
        raise ValueError("Incomplete future-input prompt comparison")


def evaluate(model, provenance, corpus, probe, networks, *, wide=False):
    meta = json.loads((probe / "probe.json").read_text())
    raw = read_input(corpus, meta, provenance, model.in_channels)
    enc, dec, seeds, pos = networks
    hidden, blank, cross, top = encode(model, enc, seeds, raw, meta["day"], blank_winners=True)
    runtime = TorchLogits(dec, pos, cross)
    ids = meta["prefix"]
    rows = [runtime.prefill(ids)[None]]
    check_future_coverage(meta, rows[0].shape[-1])
    for i, (tokens, parents) in enumerate(zip(meta["tokens"], meta["parents"], strict=True)):
        rows.append(runtime.step(tokens, parents, len(ids) + i))
    reference = {
        "hidden": hidden.numpy().ravel(),
        "blank": blank.numpy().ravel(),
        "logits": np.concatenate(rows).ravel(),
    }
    result = {k: compare(v, np.fromfile(probe / (k + ".f32"), "<f4")) for k, v in reference.items()}
    observed = np.fromfile(probe / "blank.f32", "<f4")
    result["blank_equal"] = int((observed == reference["blank"]).sum())
    result["blank_count"] = observed.size
    result["wake_threshold_delta"] = int(((1 - observed >= 0.35) != (1 - reference["blank"] >= 0.35)).sum())
    result["blank_threshold_delta"] = int(((observed >= 0.5) != (reference["blank"] >= 0.5)).sum())
    if "blank_id" in meta:
        winners = np.fromfile(probe / "blank_top.u8", dtype="u1")
        if meta["blank_id"] != 0 or len(winners) != top.numel() or np.any(winners > 1):
            raise ValueError("Invalid blank classification probe")
        result["blank_winner_delta"] = int((top.numpy().ravel() != winners).sum())
    if meta.get("revision_bins"):
        length = meta["revision_bins"]
        if not 1 <= length <= len(raw):
            raise ValueError("Invalid revision window")
        ref, direct, original, revised_cross = revision_reference(model, enc, raw[:length], meta["day"])
        revision = TorchLogits(dec, pos, revised_cross)
        forced = [revision.prefill(ids)[None]]
        for i, (tokens, parents) in enumerate(zip(meta["tokens"], meta["parents"], strict=True)):
            forced.append(revision.step(tokens, parents, len(ids) + i))
        actual_h = np.fromfile(probe / "revision_hidden.f32", "<f4")
        actual_l = np.fromfile(probe / "revision_logits.f32", "<f4")
        result["revision_hidden"] = compare(ref.numpy().ravel(), actual_h)
        result["revision_direct"] = compare(direct.numpy().ravel(), actual_h)
        result["revision_original_preprocessing"] = compare(original.numpy().ravel(), actual_h)
        result["revision_logits"] = compare(np.concatenate(forced).ravel(), actual_l)
        revision.fp16_classification = True
        ar = RuntimeDecoder(revision, model)
        ar.beams = meta.get("revision_beam", 1)
        args = (BaseModelOutput(last_hidden_state=ref), ids, [[]], meta["max_tokens"])
        if ar.beams == 1:
            predicted = ar.streaming_greedy(*args, allow_empty_start=True, allow_wait=False).tokens[0]
        elif ar.beams == 3:
            predicted = ar.streaming_beam(*args, beam_size=3, length_penalty=0.2, allow_wait=False).tokens[0]
        else:
            raise ValueError("Unsupported revision beam")
        result["revision_equal"] = predicted == meta["revision_ids"]
        if ar.beams == 1 and not result["revision_equal"]:
            result["revision_greedy_margin"] = greedy_margin(
                revision, ids, predicted, meta["revision_ids"], ar.config.eos_token_id
            )
    # Search, independently of the Swift/Metal implementation.
    decoder = RuntimeDecoder(runtime, model)
    runtime.fp16_classification = True
    args = (
        BaseModelOutput(last_hidden_state=hidden),
        ids,
        [[]],
        meta.get("max_tokens", 12),
    )
    decoder.beams = 1
    greedy = decoder.streaming_greedy(*args, allow_empty_start=True, allow_wait=False).tokens[0]
    decoder.beams = 3
    beam = decoder.streaming_beam(*args, beam_size=3, length_penalty=0.2, allow_wait=False).tokens[0]
    result.update(
        greedy=greedy,
        beam3=beam,
        future_boundaries=meta["future_boundaries"],
        future_responses=meta.get("future_responses"),
        future_kv_bytes_compared=meta.get("future_kv_bytes_compared"),
        future_logits_compared=meta.get("future_logits_compared"),
        max_future_delta=meta["max_future_delta"],
        max_tail_score_delta=meta["max_tail_score_delta"],
    )
    result["greedy_equal"] = greedy == meta["beam_ids"]["1"]
    if not result["greedy_equal"]:
        result["greedy_margin"] = greedy_margin(
            runtime, ids, greedy, meta["beam_ids"]["1"], decoder.config.eos_token_id
        )
    result["beam3_equal"] = beam == meta["beam_ids"]["3"]
    result["tokens_equal"] = result["greedy_equal"] and result["beam3_equal"]
    if wide and "8" in meta["beam_ids"]:
        wide_decoder = FullPrefixDecoder(runtime, model)
        ids8 = wide_decoder.streaming_beam(*args, beam_size=8, length_penalty=0.2, allow_wait=False).tokens[0]
        result["beam8_equal"] = ids8 == meta["beam_ids"]["8"]
    result["trial"] = meta["trial"]
    result["logit_count"] = reference["logits"].size
    return result


def jacobian(model, raw, day, *, full=False, progress=None):
    """Check FP64 derivatives at every cut of two arrivals, optionally for every output."""
    if len(raw) < 32:
        raise ValueError("Jacobian verification requires at least 32 frames")
    m = model.double()
    x = raw[:32].double().requires_grad_()
    h = m.encode([x], day_ids=[day], apply_jitter=False).last_hidden_state[0, m.prefix_sink_bins :]
    if len(h) < 32 or h.dtype != torch.float64:
        raise AssertionError("Missing full-resolution FP64 encoder output")
    if full:
        # Each unit vector selects one output coordinate. Stream the rows in
        # small batches, without materializing a 32 x D x 32 x C Jacobian.
        largest = 0.0
        tile = 16
        basis = torch.eye(tile, device=h.device, dtype=h.dtype)
        for t in range(31):
            observed = 0.0
            for start in range(0, h.size(-1), tile):
                end = min(start + tile, h.size(-1))
                n = end - start
                (grad,) = torch.autograd.grad(
                    h[t, start:end],
                    x,
                    grad_outputs=basis[:n, :n],
                    retain_graph=t != 30 or end != h.size(-1),
                    is_grads_batched=True,
                )
                if not grad.isfinite().all():
                    raise AssertionError("Nonfinite encoder derivative")
                observed = max(observed, float(grad[:, : t + 1].abs().max()))
                largest = max(largest, float(grad[:, t + 1 :].abs().max()))
            if observed == 0:
                raise AssertionError("Vacuous future-gradient probe")
            if progress is not None:
                progress(t + 1, h.size(-1), largest)
        return largest
    # Weight all hidden features independently. A plain sum can be constant
    # after layer normalization. Do not advance the caller's random stream.
    rng = torch.Generator(device=h.device).manual_seed(42)
    directions = torch.randn((31, h.size(-1)), generator=rng, device=h.device, dtype=h.dtype)
    largest = 0.0
    for t in range(31):
        (grad,) = torch.autograd.grad(h[t].dot(directions[t]), x, retain_graph=t < 30)
        if not grad.isfinite().all() or not grad[: t + 1].abs().max().is_nonzero():
            raise AssertionError("Vacuous future-gradient probe")
        largest = max(largest, float(grad[t + 1 :].abs().max()))
    return largest


CHECKED = ("hidden", "logits", "revision_hidden", "revision_direct", "revision_logits")


def failures(row):
    """Do not let a good cohort mean conceal one failed endpoint."""
    issues = []
    for key in CHECKED:
        if key not in row:
            continue
        item = row[key]
        if not item["max_abs_diff"] <= 0.05:
            issues.append(f"{key}.max_abs")
        if not item["rmse"] <= 0.005:
            issues.append(f"{key}.rmse")
        if not item["cosine_similarity"] >= 0.99999:
            issues.append(f"{key}.cosine")
    if not row["blank"]["max_abs_diff"] <= 0.002:
        issues.append("blank.max_abs")
    if row.get("blank_winner_delta"):
        issues.append("blank.winner")
    for name in ("greedy", "beam3", "beam8", "revision"):
        if row.get(name + "_equal") is False:
            issues.append(name + ".ids")
    if row["max_future_delta"] != 0:
        issues.append("future")
    return issues


def aggregate(rows):
    """Public maxima and match counts only. Never write tokens, trial IDs or recordings."""
    from collections import Counter

    if not rows or len({r["trial"] for r in rows}) != len(rows):
        raise ValueError("Expected distinct validation probe rows")
    failed = [failures(row) for row in rows]
    # Count recordings once within each group. Separate the requested
    # absolute/cosine and CTC winner checks from the additional RMSE,
    # probability and exact token checks. None of the checks are waived.
    live = {"blank.winner"}
    revision = set()
    for key in CHECKED:
        group = revision if key.startswith("revision_") else live
        group.update((key + ".max_abs", key + ".cosine"))
    by_group = {
        "live_tensor_limits_or_blank_winner": sum(bool(live.intersection(items)) for items in failed),
        "revision_tensor_limits": sum(bool(revision.intersection(items)) for items in failed),
        "tensor_limits_or_blank_winner": sum(bool((live | revision).intersection(items)) for items in failed),
        "search_ids": sum(any(k.endswith(".ids") for k in items) for items in failed),
        "rmse_only": sum(bool(items) and all(k.endswith(".rmse") for k in items) for items in failed),
    }
    result = {
        "split": "val",
        "endpoints": len(rows),
        "failed_endpoints": sum(bool(items) for items in failed),
        "failed_by_check": dict(Counter(k for items in failed for k in items)),
        "failed_endpoints_by_group": by_group,
        "max_future_delta": max(r["max_future_delta"] for r in rows),
        "max_tail_score_delta": max(r["max_tail_score_delta"] for r in rows),
        "perturbed_recordings": sum(r["future_boundaries"] > 0 for r in rows),
    }
    for key in (
        "future_boundaries",
        "future_responses",
        "future_kv_bytes_compared",
        "future_logits_compared",
        "blank_equal",
        "blank_count",
        "blank_threshold_delta",
        "blank_winner_delta",
        "wake_threshold_delta",
        "logit_count",
    ):
        if all(r.get(key) is not None for r in rows):
            result[key] = sum(r[key] for r in rows)
    for key in ("greedy_equal", "beam3_equal", "beam8_equal", "revision_equal"):
        matches = [r[key] for r in rows if key in r]
        if matches:
            result[key] = {"count": len(matches), "matched": sum(matches)}
    for key in ("greedy_margin", "revision_greedy_margin"):
        gaps = [r[key] for r in rows if key in r]
        if gaps:
            result[key] = {"count": len(gaps), "ties": gaps.count(0.0), "min": min(gaps), "max": max(gaps)}
    for key in (*CHECKED, "blank", "revision_original_preprocessing"):
        items = [r[key] for r in rows if key in r]
        if items:
            result[key] = {
                "count": len(items),
                "max_abs": max(item["max_abs_diff"] for item in items),
                "max_endpoint_rmse": max(item["rmse"] for item in items),
                "min_endpoint_cosine": min(item["cosine_similarity"] for item in items),
            }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val-only", action="store_true", required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint-dir", type=Path)
    source.add_argument("--fixture-arch", choices=SHAPES)
    p.add_argument("--fixture-seed", type=int, default=42)
    p.add_argument(
        "--fixture-frontend",
        choices=["frame_ln", "frame_ln_stationary"],
        default="frame_ln_stationary",
    )
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument(
        "--fitted-pack", type=Path, help="Check a train-calibrated probe using the exact fitted coefficients"
    )
    derivative = p.add_mutually_exclusive_group()
    derivative.add_argument("--jacobian", action="store_true", help="Check one seeded projection per cut")
    derivative.add_argument(
        "--full-jacobian", action="store_true", help="Check every hidden coordinate at all 31 cuts in FP64"
    )
    p.add_argument("--summary", type=Path, help="Write aggregate validation metrics without IDs or text")
    p.add_argument(
        "--check-beam8",
        action="store_true",
        help="Also replay each captured beam-8 endpoint from scratch in PyTorch",
    )
    args = p.parse_args()
    gradients = args.jacobian or args.full_jacobian
    if args.summary and args.summary.exists():
        p.error("--summary needs a new path")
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
    if len({s.get("revision_beam", 1) for s in specs if s.get("revision_bins")}) > 1:
        raise ValueError("Mixed revision search modes")
    info = json.loads(args.corpus.read_text())
    if (
        info["split"] != "val"
        or any(s["split"] != "val" for s in specs)
        or len({s["trial"] for s in specs}) != len(specs)
        or len({s["quant"] for s in specs}) != 1
        or len({s["arch_variant"] for s in specs}) != 1
    ):
        raise ValueError("Expected a homogeneous validation cohort")
    entry = specs[0].get("neural_entry_mode", "double_gelu")
    if args.fitted_pack and (gradients or args.fixture_arch):
        p.error("--fitted-pack requires a checkpoint and a numerical probe")
    if not gradients and bool(specs[0].get("fitted_weights")) != bool(args.fitted_pack):
        raise ValueError("Supply --fitted-pack exactly for a training-calibrated probe")
    for key in (
        "fitted_weights",
        "kv_cache",
        "quant_overrides",
        "neural_entry_mode",
        "weight_sha256",
        "in_channels",
        "fp32_preprocess",
    ):
        if any(spec.get(key) != specs[0].get(key) for spec in specs):
            raise ValueError("Inconsistent verification precision or weights")
    if args.fixture_arch:
        if not all(s["is_architecture_stub"] for s in specs):
            raise ValueError("Fixtures must be labelled as architecture stubs")
        model, _ = make_model(
            args.fixture_arch, args.fixture_seed, args.fixture_frontend, entry, specs[0].get("in_channels")
        )
        # Only this generator's fixed validation input path is accepted.
        data = (args.corpus.parent / "Spikes" / "trial_0.bin").read_bytes()
        provenance = {
            "checkpoint_sha256": model_fingerprint(model),
            "val_index_sha256": hashlib.sha256(data).hexdigest(),
        }
    else:
        model, _, provenance = load_metal_checkpoint(
            args.checkpoint_dir, with_training_index=bool(args.fitted_pack)
        )
    if model.neural_entry_mode != entry:
        raise ValueError("Probe and checkpoint neural entry modes differ")
    if gradients:
        metadata = specs[0]
        raw = read_input(args.corpus, metadata, provenance, model.in_channels)
        if len(raw) < 32:
            raise ValueError("Jacobian verification requires at least 32 frames")
        check = {"boundaries": 31}

        def progress(cuts, hidden, largest):
            check.update(
                hidden_width=hidden,
                input_channels=raw.size(1),
                future_entries=sum(range(32)) * hidden * raw.size(1),
            )
            print(f"FP64 cuts {cuts}/31, maximum {largest:.8f}", file=sys.stderr, flush=True)

        delta = jacobian(model, raw, metadata["day"], full=args.full_jacobian, progress=progress)
        if not args.full_jacobian:
            check["projection_seed"] = 42
        result = {"future_jacobian": delta, **check}
        if args.summary:
            # A gradient check is on the original encoder, independently of
            # the weight and cache precisions used to capture the probe.
            with args.summary.open("x") as out:
                json.dump(
                    {
                        "split": "val",
                        "checkpoint_sha256": provenance["checkpoint_sha256"],
                        "val_index_sha256": provenance["val_index_sha256"],
                        "neural_entry_mode": entry,
                        "in_channels": model.in_channels,
                        "full": args.full_jacobian,
                        **result,
                    },
                    out,
                    sort_keys=True,
                    indent=2,
                    allow_nan=False,
                )
                out.write("\n")
        print(json.dumps(result))
        if delta != 0:
            raise SystemExit(1)
        return
    with torch.inference_mode():
        if args.fitted_pack:
            networks = fitted_reference(model, args.fitted_pack, provenance, specs[0])
        else:
            networks = prepare(
                model,
                specs[0]["quant"],
                specs[0].get("kv_cache", "fp16"),
                specs[0].get("quant_overrides", {}),
                fp32_preprocess=specs[0].get("fp32_preprocess", False),
            )
    failed, rows = [], []
    for probe in probes:
        result = evaluate(model, provenance, args.corpus, probe, networks, wide=args.check_beam8)
        print(json.dumps(result, sort_keys=True), flush=True)
        rows.append(result)
        if failures(result):
            failed.append(result["trial"])
    if args.summary:
        summary = aggregate(rows)
        for key in (
            "quant",
            "arch_variant",
            "checkpoint_sha256",
            "val_index_sha256",
            "neural_entry_mode",
            "weight_sha256",
            "fitted_weights",
            "kv_cache",
            "revision_beam",
            "fp32_preprocess",
            "in_channels",
        ):
            if key in specs[0]:
                summary[key] = specs[0][key]
        with args.summary.open("x") as out:
            json.dump(summary, out, sort_keys=True, indent=2, allow_nan=False)
            out.write("\n")
    if failed:
        raise SystemExit(f"Numerical parity failed on trials {failed}")


if __name__ == "__main__":
    main()
