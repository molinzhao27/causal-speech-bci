#!/usr/bin/env python3
"""Export Gate 1 and the historical T15 whole-sentence comparator for on-device replay."""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import WhisperForConditionalGeneration, WhisperTokenizerFast
try:
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
except ImportError:
    def bytes_to_unicode():
        # GPT-2 keeps printable Latin-1 bytes and assigns the rest from U+0100.
        printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
        mapping = {byte: chr(byte) for byte in printable}
        for i, byte in enumerate(b for b in range(256) if b not in printable):
            mapping[byte] = chr(256 + i)
        return mapping

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from bit_experiments import causal_fettuccine_whisper as cw
from bit_experiments import fettuccine_data as fd
from bit_experiments.fettuccine_whisper import FettuccineWhisper, LoRAProjection
from bit_experiments.fettuccine_streaming import StreamingPolicyState
from bit_experiments.textmetrics import normalize, word_errors

KIT = ROOT / "mobile/iphone_causal_bci"
SHOWCASE = (303, 430, 33, 537)
# Frozen historical-val sample. After the four showcases, each nine-day band
# contributes a short and a long (>=1024 bins) trial from distinct sessions.
# Retain trial 4 for its draft-alignment regression. Seed 106, preselected on
# Gate 1 corpus WER proximity and coverage of the largest encoder bucket.
STRATIFIED = (568, 449, 9, 527, 441, 530, 4, 309)
CACHE_SIZE = 100
MAX_TOKENS = 96
BUCKET_BINS = 128


def bucket_length(valid, limit):
    return min(limit, ((valid + BUCKET_BINS - 1) // BUCKET_BINS) * BUCKET_BINS)


@torch.no_grad()
def merge_lora(model):
    """LoRAProjection trains with alpha/r = 1 and no residual bias."""
    for parent in list(model.whisper.model.encoder.modules()):
        for name, proj in list(parent.named_children()):
            if isinstance(proj, LoRAProjection):
                proj.base.weight.add_(proj.b.weight @ proj.a.weight)
                setattr(parent, name, proj.base)
    return model


def load_models(directory, offline_path):
    info = json.loads((directory / "run.json").read_text())
    if (
        info["lookahead_bins"],
        info["chunk_bins"],
        info["stop_mode"],
        info["in_channels"],
        info["causal_unet"],
        info["wait_token_id"],
    ) != (0, 16, "nocaptions", 512, True, 50361):
        raise ValueError("Expected the 512-channel, zero-lookahead Gate 1 checkpoint")
    local = directory / "backbone"
    src = local if local.is_dir() else info["settings"]["hf_model"]

    def pretrained(cls):
        try:
            return cls.from_pretrained(src, local_files_only=True)
        except OSError:
            if local.is_dir():
                raise
            return cls.from_pretrained(src)

    backbone = pretrained(WhisperForConditionalGeneration)
    tok = fd.load_tokenizer(src) if local.is_dir() else pretrained(WhisperTokenizerFast)
    offline = FettuccineWhisper(copy.deepcopy(backbone))
    causal = cw.CausalFettuccineWhisper(
        backbone,
        stop_mode=info["stop_mode"],
        max_source_positions=info["max_source_positions"],
        widths=info.get("widths", cw.WIDTHS),
        **cw.architecture_options(info.get("config", info)),
    )
    hashes = {}
    for model, path, restore, key in [
        (causal, directory / "BEST.pt", cw.restore, "causal"),
        (offline, offline_path, fd.restore, "offline"),
    ]:
        ckpt, hashes[key] = fd.load_checkpoint(path)
        if (
            ckpt["manifest"]["past"] != list(range(34))
            or ckpt["manifest"]["val_index_sha256"] != info["manifest"]["val_index_sha256"]
        ):
            raise ValueError(f"Unexpected historical validation manifest in {path}")
        if key == "causal" and ckpt.get("config") != info.get("config"):
            raise ValueError("Causal checkpoint configuration differs from run.json")
        restore(model, ckpt["model"])
        model.configure("zero_shot", "off")
        model.eval().requires_grad_(False)
    return causal, offline, tok, info, hashes


class ExportGroupNorm(nn.Module):
    """Normalize each time point separately with an explicit fp32 normalization island."""

    def __init__(self, norm):
        super().__init__()
        self.groups = norm.num_groups
        self.width = norm.num_channels // norm.num_groups
        self.eps = norm.eps
        self.weight = norm.weight
        self.bias = norm.bias

    def forward(self, x):
        t = x.transpose(1, 2)
        grouped = t.reshape(1, -1, self.groups, self.width)
        y = F.layer_norm(grouped.float(), (self.width,), eps=self.eps).reshape_as(t)
        return (y * self.weight + self.bias).transpose(1, 2)


def heads(x, attn):
    return x.reshape(1, -1, attn.num_heads, attn.head_dim).transpose(1, 2)


def attention(x, attn, k, v, mask=None):
    q = heads(attn.q_proj(x), attn)
    scores = (q * attn.scaling) @ k.transpose(-1, -2)
    if mask is not None:
        scores = scores + mask
    y = (scores.softmax(-1) @ v).transpose(1, 2).reshape_as(x)
    return attn.out_proj(y)


class ExportEncoder(nn.Module):
    """Batch one. Causal input is quantum-padded, offline input is capacity-padded."""

    def __init__(self, model, causal):
        super().__init__()
        self.causal = causal
        self.sink_bins = model.prefix_sink_bins if causal else 0
        if self.sink_bins:
            self.register_buffer("prefix_sink", model.prefix_sink.detach().clone())
        self.adapter = copy.deepcopy(model.adapter)
        if causal:
            for block in self.adapter.modules():
                for name, child in list(block.named_children()):
                    if isinstance(child, cw.ChannelGroupNorm):
                        setattr(block, name, ExportGroupNorm(child))
        self.enc = model.whisper.model.encoder
        self.cross = nn.ModuleList([layer.encoder_attn for layer in model.whisper.model.decoder.layers])
        grid = model.augment.grid
        kernel = (-grid.square() / (2 * model.augment.eval_smooth_sd**2)).softmax(0)
        self.register_buffer("smooth", kernel.expand(model.in_channels, 1, -1).contiguous())

    def forward(self, spikes, valid_bins):
        t = spikes.shape[1]
        if self.causal and not torch.jit.is_tracing() and t % 16:
            raise ValueError("Causal encoder length must be a multiple of 16")
        idx = torch.arange(t)
        valid = (idx < valid_bins).reshape(1, -1, 1)
        raw = spikes.float().masked_fill(torch.logical_or(~valid, (spikes == -100).all(-1, keepdim=True)), 0)
        padded = F.pad(raw.transpose(1, 2), (6, 0 if self.causal else 6))
        raw = F.conv1d(padded, self.smooth, groups=self.smooth.shape[0]).transpose(1, 2)
        raw = raw.masked_fill(torch.logical_or(~valid, (spikes == -100).all(-1, keepdim=True)), 0)
        x = self.adapter(raw).transpose(1, 2)
        x = F.gelu(self.enc.conv2(F.gelu(self.enc.conv1(x)))).transpose(1, 2)
        if self.sink_bins:
            x = torch.cat((self.prefix_sink, x), dim=1)
        x = x + self.enc.embed_positions.weight[:t + self.sink_bins]
        mask = None
        if self.causal:
            positions = torch.arange(t + self.sink_bins)
            q_end = ((positions[:, None] - self.sink_bins) // 16 + 1) * 16 + self.sink_bins
            q_end = torch.where(positions[:, None] < self.sink_bins, self.sink_bins, q_end)
            allowed = (positions[None, :] < q_end) & (positions < valid_bins + self.sink_bins)
            mask = (~allowed).float() * -10000.0
        for layer in self.enc.layers:
            y = layer.self_attn_layer_norm(x)
            attn = layer.self_attn
            x = x + attention(y, attn, heads(attn.k_proj(y), attn), heads(attn.v_proj(y), attn), mask)
            x = x + layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(x))))
        hidden = self.enc.layer_norm(x)
        if self.sink_bins:
            hidden = hidden.masked_fill((positions >= valid_bins + self.sink_bins)[None, :, None], 0.0)
        kv = [heads(proj(hidden), a) for a in self.cross for proj in (a.k_proj, a.v_proj)]
        return hidden, torch.cat(kv, dim=0)


class IncrementalEncoderStep(nn.Module):
    """Static cache reads and contiguous chunk writes performed by the caller."""

    def __init__(self, model, capacity):
        super().__init__()
        self.model = model
        self.initial = model.init_incremental_state(max_neural_bins=capacity)
        for block in model.adapter.modules():
            for name, child in list(block.named_children()):
                if isinstance(child, cw.ChannelGroupNorm):
                    setattr(block, name, ExportGroupNorm(child))
        self.cross = nn.ModuleList([layer.encoder_attn for layer in model.whisper.model.decoder.layers])
        self.sink = model.prefix_sink_bins
        grid = model.augment.grid
        kernel = (-grid.square() / (2 * model.augment.eval_smooth_sd**2)).softmax(0)
        self.register_buffer("smooth", kernel.expand(model.in_channels, 1, -1).contiguous())
        if self.sink:
            self.register_buffer("sink_k", self.initial.enc_k_cache[:, :, :self.sink].clone())
            self.register_buffer("sink_v", self.initial.enc_v_cache[:, :, :self.sink].clone())
            self.register_buffer("sink_cross", self.cross_kv(self.initial.sink_hidden).detach())

    def cross_kv(self, hidden):
        return torch.cat([heads(proj(hidden), a) for a in self.cross for proj in (a.k_proj, a.v_proj)])

    def frontend(self, raw, frame_valid, smooth_halo, halos):
        model = self.model
        if model.condition == "closed_form_shift_scale":
            raw = model.pre_adapter(raw)
        signal = torch.cat((smooth_halo, (raw * frame_valid).transpose(1, 2)), dim=2)
        raw = F.conv1d(signal, self.smooth, groups=model.in_channels).transpose(1, 2) * frame_valid
        if model.condition != "closed_form_shift_scale":
            raw = model.pre_adapter(raw) * frame_valid
        updated = []

        def pair(block, x):
            for layer in block:
                if isinstance(layer, (cw.CausalConv1d, cw.BlockCausalConv1d)):
                    halo = halos[len(updated)]
                    joined = torch.cat((halo, x), dim=2)
                    updated.append(joined[:, :, -halo.shape[2]:].contiguous())
                    if isinstance(layer, cw.BlockCausalConv1d):
                        # Each call starts on a block boundary at this resolution.
                        right = F.pad(x, (0, 1))[:, :, 1:]
                        edge = (torch.arange(x.shape[2], device=x.device)+1) % layer.block_bins == 0
                        taps = torch.cat((joined[:, :, :-1], x, right.masked_fill(edge, 0)), dim=1)
                        w = layer.weight.transpose(1, 2).reshape(layer.out_channels, -1, 1)
                        x = F.conv1d(taps, w, layer.bias)
                    else:
                        x = F.conv1d(joined, layer.weight, layer.bias)
                else:
                    x = layer(x)
            return x

        h = raw.transpose(1, 2)
        skips = []
        for block in self.model.adapter.down:
            h = pair(block, h)
            skips.append(h)
            h = F.max_pool1d(h, 2)
        h = pair(self.model.adapter.bottleneck, h)
        for up, refine, skip in zip(self.model.adapter.up, self.model.adapter.refine, reversed(skips)):
            h = pair(refine, torch.cat((skip, up(h)), dim=1))
        neural = self.model.adapter.project(h)
        encoder = self.model.whisper.model.encoder
        x = F.gelu(encoder.conv2(F.gelu(encoder.conv1(neural)))).transpose(1, 2)
        return x, neural.transpose(1, 2), signal[:, :, -smooth_halo.shape[2]:].contiguous(), tuple(updated)

    def forward(self, chunk_spikes, frame_valid, pos_embed, attn_mask, smooth_halo, enc_k_cache, enc_v_cache, *halos):
        x, neural, smooth, updated = self.frontend(chunk_spikes, frame_valid, smooth_halo, halos)
        x = x + pos_embed
        keys, values = [], []
        encoder = self.model.whisper.model.encoder
        for i, layer in enumerate(encoder.layers):
            a = layer.self_attn
            y = layer.self_attn_layer_norm(x)
            k, v = heads(a.k_proj(y), a), heads(a.v_proj(y), a)
            keys.append(k)
            values.append(v)
            old_k, old_v = enc_k_cache[i:i+1], enc_v_cache[i:i+1]
            if self.sink:
                old_k = torch.cat((self.sink_k[i:i+1], old_k[:, :, self.sink:]), 2)
                old_v = torch.cat((self.sink_v[i:i+1], old_v[:, :, self.sink:]), 2)
            x = x + attention(y, a, torch.cat((old_k, k), 2), torch.cat((old_v, v), 2), attn_mask)
            x = x + layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(x))))
        hidden = encoder.layer_norm(x)
        k, v = torch.cat(keys), torch.cat(values)
        logits = self.model.ctc_head(neural if self.model.ctc_tap == "adapter" else hidden)
        cross = self.cross_kv(hidden)
        if self.sink:
            cross = torch.cat((self.sink_cross, cross), 2)
        return hidden, logits.softmax(-1)[:, :, cw.CTC_BLANK_ID], k, v, cross, smooth, *updated


def step_features(model, chunk, cache_length, offset, valid):
    bins = model.chunk_bins
    start = model.prefix_sink_bins + offset
    positions = model.whisper.model.encoder.embed_positions.weight[start:start + bins]
    mask = torch.full((1, 1, bins, cache_length + bins), -10000.0)
    mask[..., :start] = 0
    mask[..., cache_length:cache_length + valid] = 0
    frame_valid = (~chunk.eq(-100).all(-1, keepdim=True)).float()
    return dict(chunk_spikes=chunk, frame_valid=frame_valid,
                pos_embed=positions.unsqueeze(0), attn_mask=mask)


@torch.no_grad()
def export_incremental(model, out, capacity=1488):
    import coremltools as ct
    step = IncrementalEncoderStep(merge_lora(copy.deepcopy(model)), capacity).eval()
    state = step.initial
    chunk = torch.zeros(1, model.chunk_bins, model.in_channels)
    features = step_features(model, chunk, state.enc_k_cache.shape[2], 0, model.chunk_bins)
    examples = [*features.values(), state.smooth_halo, torch.zeros_like(state.enc_k_cache),
                torch.zeros_like(state.enc_v_cache), *state.unet_halos]
    halo_names = [f"unet_halo_{i}" for i in range(len(state.unet_halos))]
    names = [*features, "smooth_halo", "enc_k_cache", "enc_v_cache", *halo_names]
    outputs = ["chunk_hidden", "ctc_blank_prob", "new_k", "new_v", "chunk_cross_kv",
               "next_smooth_halo", *["next_" + name for name in halo_names]]
    convert(step, examples, [ct.TensorType(name=n, shape=tuple(t.shape),
            dtype=np.int32 if t.dtype == torch.int32 else np.float16) for n, t in zip(names, examples)],
            [ct.TensorType(name=n, dtype=np.float16) for n in outputs], out / "CausalEncoderStep.mlpackage")


@torch.inference_mode()
def verify_incremental_mac(model, path, units="CPU_ONLY"):
    import coremltools as ct

    ml = ct.models.MLModel(str(path), compute_units=getattr(ct.ComputeUnit, units))
    spec = ml.get_spec()
    inputs = {d.name: np.zeros(tuple(d.type.multiArrayType.shape), np.float16)
              for d in spec.description.input}
    capacity = inputs["enc_k_cache"].shape[2] - model.prefix_sink_bins
    generator = torch.Generator().manual_seed(42)
    if capacity < 384:
        raise ValueError("Verification requires 384 neural bins")
    state = model.init_incremental_state(max_neural_bins=capacity)
    errors = []
    blank_errors = []
    for offset in range(0, 384, 16):
        chunk = torch.randn(1, 16, model.in_channels, generator=generator).half().float()
        inputs.update({k: v.numpy().astype(np.float16) for k, v in step_features(
            model, chunk, inputs["enc_k_cache"].shape[2], offset, 16).items()})
        result = ml.predict(inputs)
        hidden, logits, state = model.encode_chunk_incremental(chunk, state)
        errors.append(float(np.max(np.abs(result["chunk_hidden"] - hidden.numpy()))))
        prob = logits.softmax(-1)[:, :, cw.CTC_BLANK_ID].numpy()
        blank_errors.append(float(np.max(np.abs(result["ctc_blank_prob"] - prob))))
        start = offset + model.prefix_sink_bins
        for name in ("k", "v"):
            inputs[f"enc_{name}_cache"][:, :, start:start+16] = result["new_" + name]
        for name in inputs:
            if "next_" + name in result:
                inputs[name] = result["next_" + name]
    report = {"chunks": len(errors), "max_abs_hidden": max(errors), "max_abs_blank": max(blank_errors),
              "compute_units": units}
    plan = ct.models.compute_plan.MLComputePlan.load_from_path(
        ml.get_compiled_model_path(), compute_units=getattr(ct.ComputeUnit, units))
    counts = {"ane": 0, "gpu": 0, "cpu": 0, "unassigned": 0}
    device_names = {"MLNeuralEngineComputeDevice": "ane", "MLGPUComputeDevice": "gpu",
                    "MLCPUComputeDevice": "cpu"}
    for op in plan.model_structure.program.functions["main"].block.operations:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        name = device_names[type(usage.preferred_compute_device).__name__] if usage else "unassigned"
        counts[name] += 1
    report["preferred_operation_counts"] = counts
    print(json.dumps(report))
    if not np.isfinite(errors + blank_errors).all():
        raise ValueError("Nonfinite incremental Core ML output")
    if max(errors) >= 0.15:
        raise ValueError(f"Incremental hidden error {max(errors):.6f} exceeds tolerance")
    return report


class DecoderStep(nn.Module):
    """Run prompt, committed prefix and generated tokens through the same cached step."""

    def __init__(self, model, capacity=CACHE_SIZE):
        super().__init__()
        self.dec = model.whisper.model.decoder
        self.output = model.whisper.proj_out
        self.register_buffer("slots", torch.arange(capacity))

    def forward(self, token, position, cache, cross_kv, valid_bins):
        x = self.dec.embed_tokens(token).unsqueeze(0) + self.dec.embed_positions.weight[position.long()]
        write = (self.slots == position).reshape(1, 1, -1, 1)
        self_mask = (self.slots > position).float() * -10000.0
        cross_mask = (torch.arange(cross_kv.shape[2]) >= valid_bins).float() * -10000.0
        new_cache = []
        for i, layer in enumerate(self.dec.layers):
            a = layer.self_attn
            y = layer.self_attn_layer_norm(x)
            k = torch.where(write, heads(a.k_proj(y), a), cache[2 * i : 2 * i + 1])
            v = torch.where(write, heads(a.v_proj(y), a), cache[2 * i + 1 : 2 * i + 2])
            new_cache.extend((k, v))
            x = x + attention(y, a, k, v, self_mask)
            x = x + attention(
                layer.encoder_attn_layer_norm(x),
                layer.encoder_attn,
                cross_kv[2 * i : 2 * i + 1],
                cross_kv[2 * i + 1 : 2 * i + 2],
                cross_mask,
            )
            x = x + layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(x))))
        return self.output(self.dec.layer_norm(x)).flatten(), torch.cat(new_cache, dim=0)


def convert(module, examples, inputs, outputs, path):
    import coremltools as ct

    module.eval()
    traced = torch.jit.trace(module, tuple(examples), check_trace=False)
    pipeline = ct.PassPipeline.DEFAULT
    if any(isinstance(child, ExportGroupNorm) for child in module.modules()):
        # Keep the reductions for channel-group statistics in fp32 even after MIL lowering.
        pipeline.set_options("common::add_fp16_cast", {"skip_ops_by_type": "layer_norm"})
    precision = ct.precision.FLOAT16
    if isinstance(module, DecoderStep):
        # Keep the shared lexical table and cache storage compact. FP16 arithmetic
        # inside the transformer changes near-tied greedy decisions on CPU Only.
        vocab_size = module.output.out_features

        def lexical_table(op):
            return op.op_type == "gather" or (op.op_type == "linear" and op.outputs[0].shape[-1] == vocab_size)

        precision = ct.transform.FP16ComputePrecision(op_selector=lexical_table)
    converted = ct.convert(
        traced,
        pass_pipeline=pipeline,
        inputs=inputs,
        outputs=outputs,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS17,
        compute_precision=precision,
        skip_model_load=True,
    )
    if isinstance(module, IncrementalEncoderStep):
        positions = module.model.whisper.model.encoder.embed_positions.weight.detach().cpu().numpy()
        converted.user_defined_metadata["position_table_f16"] = base64.b64encode(
            positions.astype("<f2").tobytes()).decode("ascii")
    converted.save(str(path))


def export_models(causal, offline, out, max_bins):
    import coremltools as ct

    def tensor(name, shape=None, dtype=np.float16):
        return ct.TensorType(name=name, shape=shape, dtype=dtype)

    if causal.neural_capacity is not None:
        max_bins = min(max_bins, causal.neural_capacity)
    dim = ct.RangeDim(lower_bound=16, upper_bound=max_bins, default=32)
    valid = tensor("valid_bins", (1,), np.int32)
    cfg = causal.whisper.config
    h = cfg.decoder_attention_heads
    d = cfg.d_model // h
    layers = 2 * cfg.decoder_layers
    for model, is_causal, name in [(causal, True, "CausalEncoder"), (offline, False, "OfflineEncoder")]:
        length = 32 if is_causal else model.whisper.config.max_source_positions
        n = dim if is_causal else length
        convert(
            ExportEncoder(merge_lora(copy.deepcopy(model)), is_causal),
            [torch.randn(1, length, model.in_channels), torch.tensor([length], dtype=torch.int32)],
            [tensor("spikes", (1, n, model.in_channels)), valid],
            [tensor("encoder_hidden"), tensor("cross_kv")],
            out / f"{name}.mlpackage",
        )
    cache = (layers, h, CACHE_SIZE, d)
    context = ct.RangeDim(
        lower_bound=16, upper_bound=max(max_bins + causal.prefix_sink_bins, offline.whisper.config.max_source_positions), default=32
    )
    convert(
        DecoderStep(causal),
        [
            torch.tensor([1], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.zeros(cache),
            torch.randn(layers, h, 32, d),
            torch.tensor([32], dtype=torch.int32),
        ],
        [
            tensor("token", (1,), np.int32),
            tensor("position", (1,), np.int32),
            tensor("cache", cache),
            tensor("cross_kv", (layers, h, context, d)),
            valid,
        ],
        [tensor("logits", dtype=np.float32), tensor("new_cache", dtype=np.float16)],
        out / "WhisperDecoderStep.mlpackage",
    )


def vocab_config(tok, model, out):
    by_id = sorted(tok.get_vocab().items(), key=lambda p: p[1])
    inverse = {u: b for b, u in bytes_to_unicode().items()}
    # Individual tokens can split UTF-8 scalars. Join raw bytes before decoding.
    raw = [
        base64.b64encode(bytes(inverse[ch] for ch in token)).decode() if i < tok.eos_token_id else ""
        for token, i in by_id
    ]
    (out / "token_bytes.json").write_text(json.dumps(raw, separators=(",", ":")))
    cfg = model.whisper.generation_config
    result = dict(
        clean_up_tokenization_spaces=tok.clean_up_tokenization_spaces,
        prefix_tokens=tok.prefix_tokens,
        eos_id=tok.eos_token_id,
        wait_id=model.wait_token_id,
        suppress_tokens=cfg.suppress_tokens,
        begin_suppress_tokens=cfg.begin_suppress_tokens,
    )
    if model.prefix_sink_bins:
        result["prefix_sink_bins"] = model.prefix_sink_bins
    return result


def trial_rows(cache, info, demo_path, align_path, count, max_bins, flush):
    demo = {r["trial_id"]: r for r in json.loads(demo_path.read_text())["trials"]}
    intervals = {}
    if align_path:
        from build_historical_t15_alignments import load_and_verify_alignments

        loaded, _ = load_and_verify_alignments(align_path, info["manifest"])
        intervals = loaded["val"]
    with h5py.File(cache, "r") as f:
        val = fd.CacheSplit(f, "val")
        if (val.in_channels, val.dataset, val.signature()) != (
            512,
            "brandman_2024_text",
            info["manifest"]["val_index_sha256"],
        ):
            raise ValueError("T15 validation manifest mismatch")
        ids = val.indices(range(34))
        if not set((*SHOWCASE, *STRATIFIED)).issubset(ids):
            raise ValueError("Bundled IDs must be historical val")
        selected = []
        for i in dict.fromkeys((*SHOWCASE, *STRATIFIED, *ids)):
            bins = int(val.offsets[i + 1] - val.offsets[i])
            if bins > 1500 or ((bins + flush + 15) // 16) * 16 > max_bins:
                if i in SHOWCASE[:count]:
                    raise ValueError(f"Showcase trial {i} exceeds model capacity")
                continue
            ref = normalize(val.reference(i))
            if i in demo and (demo[i]["ref"], demo[i]["duration_ms"], demo[i]["day"]) != (
                ref,
                bins * 20,
                int(val.days[i]),
            ):
                raise ValueError(f"Showcase metadata mismatch for {i}")
            times = demo.get(i, {}).get("word_intervals_ms", intervals.get(i))
            if times and (
                len(times) != len(ref.split()) or any(not 0 <= a <= b <= bins * 20 for a, b in times)
            ):
                raise ValueError(f"Invalid word intervals for {i}")
            selected.append(
                (
                    dict(
                        trial_id=i,
                        day=int(val.days[i]),
                        bins=bins,
                        ref=ref,
                        word_intervals_ms=times,
                        spikes_file=f"Spikes/trial_{i}.bin",
                    ),
                    val.spikes(i),
                )
            )
            if len(selected) == count:
                return selected
        raise ValueError(f"Only {len(selected)} eligible trials")


def model_digests(out):
    # ML package manifest UUIDs can change across exports. Fingerprint the graph
    # and its external weights together, in path order, for timing comparisons.
    result = {}
    names = ["CausalEncoder", "OfflineEncoder", "WhisperDecoderStep"]
    if (out / "CausalEncoderStep.mlpackage").exists():
        names.append("CausalEncoderStep")
    for name in names:
        payload = out / (name + ".mlpackage") / "Data/com.apple.CoreML"
        digest = hashlib.sha256()
        for member in ("model.mlmodel", "weights/weight.bin"):
            with (payload / member).open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    digest.update(block)
        result[name] = digest.hexdigest()
    return result


@torch.inference_mode()
def build_bundle(args, causal, offline, tok, info, hashes):
    out = args.out
    flush = int(info["settings"]["final_flush_pad_ms"] / 20)
    (out / "Spikes").mkdir(exist_ok=True)
    config = vocab_config(tok, causal, out)
    trials = []
    for row, raw in trial_rows(
        args.cache, info, args.demo, args.alignments, args.trials, args.max_bins, flush
    ):
        raw.numpy().astype("<f2").tofile(out / row["spikes_file"])
        x = raw.half().float()
        states = {p: StreamingPolicyState(p, "la" if p == "la3" else p, 3) for p in ("la3", "unconstrained")}
        refs = {p: [] for p in states}
        for edge in range(16, len(x) + 16, 16):
            end = min(edge, len(x))
            final = end == len(x)
            arrived = F.pad(x, (0, 0, 0, flush)) if final else x[:end]
            enc = causal.encode([arrived], apply_jitter=False)
            decodes = {}
            for p, state in states.items():
                committed = state.committed_ids
                if committed not in decodes:
                    decodes[committed] = causal.streaming_greedy(
                        enc,
                        tok.prefix_tokens,
                        [committed],
                        MAX_TOKENS,
                        allow_empty_start=True,
                        allow_wait=not final,
                    )
                dec = decodes[committed]
                state.step(tok, dec.tokens[0], dec.logprobs[0], end * 20, final)
                refs[p].append(dec.tokens[0])
        refs["offline"] = [offline.greedy([x], tok.prefix_tokens, MAX_TOKENS)[0].tokens]
        row["reference_tokens"] = refs
        row["reference_chunk_text"] = {p: tok.batch_decode(v, skip_special_tokens=True) for p, v in refs.items()}
        final_text = {p: tok.decode(v[-1], skip_special_tokens=True) for p, v in refs.items()}
        row["reference_text"] = final_text
        row["reference_wer"] = {
            p: word_errors(row["ref"], s)[0] / len(row["ref"].split()) for p, s in final_text.items()
        }
        trials.append(row)
        print("Reference", row["trial_id"], final_text, flush=True)
    bundle = dict(
        schema_version=2,
        model_package_sha256=model_digests(out),
        split="val",
        max_day=33,
        chunk_bins=16,
        bin_ms=20,
        flush_bins=flush,
        max_bins=args.max_bins,
        bucket_bins=BUCKET_BINS,
        offline_bins=offline.whisper.config.max_source_positions,
        cache_size=CACHE_SIZE,
        max_tokens=MAX_TOKENS,
        backbone=info["settings"]["hf_model"],
        val_index_sha256=info["manifest"]["val_index_sha256"],
        checkpoint_sha256=hashes,
        config=config,
        trials=trials,
    )
    (out / "iphone_benchmark_bundle.json").write_text(json.dumps(bundle, indent=2))
    return bundle


def encoded_input(x, valid, length, *, offline=False):
    if not offline and length % 16:
        raise ValueError("Causal encoder length must be a multiple of 16")
    if not 0 < len(x) <= valid <= length:
        raise ValueError("Invalid encoder padding")
    spikes = np.zeros((1, length, x.shape[-1]), dtype=np.float16)
    spikes[0, : len(x)] = x
    return dict(spikes=spikes, valid_bins=np.array([valid], dtype=np.int32))


def greedy_coreml(step, kv, valid, cfg, committed, *, final, offline=False):
    layers, heads_n, _, dim = kv.shape
    cache = np.zeros((layers, heads_n, CACHE_SIZE, dim), np.float16)
    ids = [*cfg["prefix_tokens"], *committed]
    result = list(committed)
    wait = not final and not offline
    if not offline:
        valid += cfg.get("prefix_sink_bins", 0)
    eos, wait_id = cfg["eos_id"], cfg["wait_id"]
    bans = set(cfg["suppress_tokens"])
    begin = set(cfg["begin_suppress_tokens"])
    if not offline:
        bans.discard(eos)
        begin.discard(eos)
    if wait:
        bans.discard(wait_id)
        begin.discard(wait_id)
    pos = 0
    while len(result) < MAX_TOKENS:
        out = step.predict(
            dict(
                token=np.array([ids[pos]], np.int32),
                position=np.array([pos], np.int32),
                cache=cache,
                cross_kv=kv,
                valid_bins=np.array([valid], np.int32),
            )
        )
        cache = out["new_cache"]
        pos += 1
        if pos < len(ids):
            continue
        logits = out["logits"].astype(np.float32, copy=True)
        wait_score = logits[wait_id]
        logits[eos + 1 :] = -np.inf
        if wait:
            logits[wait_id] = wait_score
        logits[list(bans)] = -np.inf
        if not result:
            logits[list(begin)] = -np.inf
        nxt = int(logits.argmax())
        if nxt in (eos, wait_id):
            break
        ids.append(nxt)
        result.append(nxt)
    return result


def stats(values):
    return {k: float(np.percentile(values, p)) for k, p in (("p50", 50), ("p95", 95), ("p99", 99))}


@torch.inference_mode()
def verify_mac(out, bundle, causal, offline, tok, units="CPU_AND_GPU"):
    import coremltools as ct
    import platform

    enc, off, step = [
        ct.models.MLModel(str(out / f"{name}.mlpackage"), compute_units=getattr(ct.ComputeUnit, units))
        for name in ("CausalEncoder", "OfflineEncoder", "WhisperDecoderStep")
    ]
    trials = bundle["trials"]
    cfg = bundle["config"]
    times, comparisons, parity = [], [], []
    started = time.perf_counter()
    sizes = set()
    for row in trials:
        for edge in range(16, row["bins"] + 16, 16):
            n = min(edge, row["bins"])
            valid = n + (bundle["flush_bins"] if n == row["bins"] else 0)
            sizes.add(bucket_length(valid, bundle["max_bins"]))
    zeros = np.zeros((1, 512), dtype=np.float16)
    for size in sorted(sizes):
        warm = enc.predict(encoded_input(zeros, 1, size))
        greedy_coreml(step, warm["cross_kv"], 1, cfg, [], final=False)
    warm = off.predict(encoded_input(zeros, 1, bundle["offline_bins"], offline=True))
    greedy_coreml(step, warm["cross_kv"], bundle["offline_bins"], cfg, [], final=True, offline=True)
    warmup_ms = (time.perf_counter() - started) * 1000
    worst_future = 0.0

    def compare_hidden(actual, expected, index, n, mode):
        a = torch.from_numpy(actual[:, :n].astype(np.float64))
        b = expected[:, :n].double()
        comparisons.append(
            dict(
                trial=index,
                bins=n,
                mode=mode,
                max_abs_diff=float((a - b).abs().max()),
                cosine_sim=float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0)),
            )
        )

    for row in trials:
        x = np.fromfile(out / row["spikes_file"], "<f2").reshape(-1, 512)
        # Include two live arrivals and the terminal flush in each numerical comparison.
        edges = sorted({16, min(320, len(x)), len(x)})
        policy = StreamingPolicyState("la3", "la", 3)
        for edge in range(16, len(x) + 16, 16):
            end = min(edge, len(x))
            final = end == len(x)
            valid = end + (bundle["flush_bins"] if final else 0)
            t = time.perf_counter()
            inp = encoded_input(x[:end], valid, bucket_length(valid, bundle["max_bins"]))
            pred = enc.predict(inp)
            encoded = time.perf_counter()
            ids = greedy_coreml(step, pred["cross_kv"], valid, cfg, [], final=final)
            done = time.perf_counter()
            times.append(
                dict(
                    trial=row["trial_id"],
                    bins=end,
                    encode_ms=(encoded - t) * 1000,
                    decode_ms=(done - encoded) * 1000,
                    total_ms=(done - t) * 1000,
                )
            )
            if end in edges:
                model_ref = F.pad(torch.from_numpy(x[:end].astype(np.float32)), (0, 0, 0, valid - end))
                expected = causal.encode([model_ref], apply_jitter=False).last_hidden_state
                compare_hidden(pred["encoder_hidden"], expected, row["trial_id"], valid, "causal")
            la_ids = (
                greedy_coreml(step, pred["cross_kv"], valid, cfg, policy.committed_ids, final=final)
                if policy.committed_ids
                else ids
            )
            policy.step(tok, la_ids, [0.0] * len(la_ids), end * 20, final)
            index = (end - 1) // 16
            target_ids = row["reference_tokens"]["la3"][index]
            la_text = tok.decode(la_ids, skip_special_tokens=True)
            target_text = tok.decode(target_ids, skip_special_tokens=True)
            parity.append(
                dict(
                    trial=row["trial_id"],
                    mode="la3",
                    bins=end,
                    final=final,
                    tokens_match=la_ids == target_ids,
                    text_match=la_text == target_text,
                    text=la_text,
                    target=target_text,
                    ref=row["ref"],
                )
            )
            idx = (end - 1) // 16
            ref_ids = row["reference_tokens"]["unconstrained"][idx]
            text = tok.decode(ids, skip_special_tokens=True)
            target = tok.decode(ref_ids, skip_special_tokens=True)
            parity.append(
                dict(
                    trial=row["trial_id"],
                    mode="unconstrained",
                    bins=end,
                    final=final,
                    tokens_match=ids == ref_ids,
                    text_match=text == target,
                    text=text,
                    target=target,
                    ref=row["ref"],
                )
            )
            if end == min(320, len(x)) and end > 16:
                for boundary in (16, 32, 128, 256):
                    if boundary >= end:
                        continue
                    perturbed = inp["spikes"].copy()
                    perturbed[:, boundary:] = np.random.default_rng(42).normal(size=perturbed[:, boundary:].shape)
                    alternate = enc.predict(dict(inp, spikes=perturbed))
                    diff = pred["encoder_hidden"][:, :boundary].astype(np.float32) - alternate["encoder_hidden"][:, :boundary]
                    worst_future = max(worst_future, float(np.abs(diff).max()))
        cap = bundle["offline_bins"]
        pred = off.predict(encoded_input(x, len(x), cap, offline=True))
        compare_hidden(
            pred["encoder_hidden"],
            offline.encode([torch.from_numpy(x.astype(np.float32))]).last_hidden_state,
            row["trial_id"],
            cap,
            "offline",
        )
        ids = greedy_coreml(step, pred["cross_kv"], cap, cfg, [], final=True, offline=True)
        text = tok.decode(ids, skip_special_tokens=True)
        parity.append(
            dict(
                trial=row["trial_id"],
                mode="offline",
                bins=len(x),
                final=True,
                tokens_match=ids == row["reference_tokens"]["offline"][-1],
                text_match=text == row["reference_text"]["offline"],
                text=text,
                target=row["reference_text"]["offline"],
                ref=row["ref"],
            )
        )
        print("Verified trial", row["trial_id"], times[-1], flush=True)
    wer_diff = {}
    for mode in ("la3", "unconstrained", "offline"):
        rows = [r for r in parity if r["final"] and r["mode"] == mode]
        words = sum(len(r["ref"].split()) for r in rows)
        wer_diff[mode] = (
            100
            * abs(
                sum(word_errors(r["ref"], r["text"])[0] - word_errors(r["ref"], r["target"])[0] for r in rows)
            )
            / words
        )
    report = dict(
        machine=platform.uname().machine,
        macos=platform.mac_ver()[0],
        compute_units_allowed=units,
        warmup_ms=warmup_ms,
        prefix_sampling="All 320 ms arrivals and terminal flush, unconstrained decoder; prewarmed prefix buckets",
        checkpoints=bundle["checkpoint_sha256"],
        model_package_sha256=bundle["model_package_sha256"],
        perturbation_boundaries_bins=[16, 32, 128, 256],
        timing_ms={key: stats([r[key] for r in times]) for key in ("encode_ms", "decode_ms", "total_ms")},
        min_cosine_sim=min(r["cosine_sim"] for r in comparisons),
        max_abs_diff=max(r["max_abs_diff"] for r in comparisons),
        causality_max_abs_diff=worst_future,
        final_wer_diff_pp=wer_diff,
        comparisons=comparisons,
        parity=parity,
        chunks=times,
    )
    report["passed"] = bool(
        report["min_cosine_sim"] > 0.999 and worst_future == 0 and all(v == 0 for v in wer_diff.values())
        and all(r["tokens_match"] and r["text_match"] for r in parity)
    )
    report["exact_partial_tokens"] = sum(r["tokens_match"] for r in parity if not r["final"])
    report["partial_count"] = sum(not r["final"] for r in parity)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("comparisons", "chunks", "parity")}, indent=2
        )
    )
    (out.parent / "mac_verification.json").write_text(json.dumps(report, indent=2))
    if not report["passed"]:
        raise RuntimeError("Mac verification failed; see mac_verification.json")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--val-only", required=True, action="store_true")
    p.add_argument(
        "--checkpoint-dir", type=Path, default=ROOT / "checkpoints/gate1_causal_nocaptions_l0_ep400_s42"
    )
    p.add_argument(
        "--offline-checkpoint",
        type=Path,
        default=KIT / ".inputs/OfflineBEST.pt",
    )
    p.add_argument("--cache", type=Path, default=ROOT / "data/processed/t15_b2t25_cache.h5")
    p.add_argument("--demo", type=Path, default=ROOT / "results/paper1/gate1_full/demo_traces.json")
    default_align = KIT / ".inputs/t15_past33_gru_align.npz"
    p.add_argument("--alignments", type=Path, default=default_align if default_align.is_file() else None)
    p.add_argument("--out", type=Path, default=KIT / "Resources")
    p.add_argument("--max-bins", type=int, default=1520)
    p.add_argument("--trials", type=int, default=12)
    p.add_argument("--bundle-only", action="store_true", help="Refresh recordings and PyTorch references with existing models")
    p.add_argument("--verify-mac-coreml", action="store_true")
    p.add_argument(
        "--verify-existing", action="store_true", help="Recheck the already exported bundle and models"
    )
    p.add_argument(
        "--compute-units", choices=["ALL", "CPU_AND_GPU", "CPU_AND_NE", "CPU_ONLY"], default="CPU_AND_GPU"
    )
    p.add_argument("--export-incremental-encoder", action="store_true", help="Export the fixed-shape encoder step only")
    args = p.parse_args()
    if args.max_bins % 16 or not 32 <= args.max_bins <= 2560 or args.trials < 1:
        p.error("Use a multiple of 16 in [32,2560] and at least one trial")
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    causal, offline, tok, info, hashes = load_models(args.checkpoint_dir, args.offline_checkpoint)
    if args.export_incremental_encoder:
        export_incremental(causal, args.out, min(1488, args.max_bins))
        if args.verify_mac_coreml:
            verify_incremental_mac(causal, args.out / "CausalEncoderStep.mlpackage", args.compute_units)
        return
    if causal.neural_capacity is not None:
        args.max_bins = min(args.max_bins, causal.neural_capacity // 16 * 16)
    if args.verify_existing:
        bundle = json.loads((args.out / "iphone_benchmark_bundle.json").read_text())
        if (bundle.get("schema_version"), bundle.get("split"), bundle.get("max_day")) != (2, "val", 33):
            raise ValueError("Expected a historical T15 validation bundle")
        with h5py.File(args.cache, "r") as cache:
            val = fd.CacheSplit(cache, "val")
            historical = set(val.indices(range(34)))
            if val.signature() != bundle["val_index_sha256"] or any(
                row["trial_id"] not in historical or val.days[row["trial_id"]] != row["day"]
                for row in bundle["trials"]
            ):
                raise ValueError("Unexpected historical validation trials")
        if bundle["checkpoint_sha256"] != hashes or bundle["model_package_sha256"] != model_digests(args.out):
            raise ValueError("Bundle/checkpoint mismatch")
    else:
        if not args.bundle_only:
            with torch.no_grad():
                export_models(causal, offline, args.out, args.max_bins)
        bundle = build_bundle(args, causal, offline, tok, info, hashes)
    if args.verify_mac_coreml or args.verify_existing:
        verify_mac(args.out, bundle, causal, offline, tok, args.compute_units)


if __name__ == "__main__":
    main()
