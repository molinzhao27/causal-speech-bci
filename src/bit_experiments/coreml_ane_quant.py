"""iOS 18 weight compression for the fixed-shape Whisper exporter and its CPU audit."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from functools import partial
import json
import math
from pathlib import Path

import numpy as np
import torch

from . import coreml_ane_v2d as ane


@dataclass(frozen=True)
class _Policy:
    trunk: str
    bits: int
    group: int = 32
    mixed: bool = False
    channel_w8: bool = False
    legacy: bool = False
    vocab_only: bool = False


_POLICIES = {
    "fp16": _Policy("fp16", 16),
    "w8": _Policy("linear", 8, channel_w8=True),
    "w6_lut": _Policy("lut", 6, group=32),
    "w6_mixed": _Policy("lut", 6, group=32, mixed=True, channel_w8=True),
    "w4_linear": _Policy("linear", 4, channel_w8=True),
    "w4_lut": _Policy("lut", 4, group=32),
    "w4_mixed": _Policy("lut", 4, group=32, mixed=True, channel_w8=True),
}
_PROTECTED = ("smooth", "day_input", "prefix_sink", "mode_embedding", "embed_positions", "ctc_head")
_SENSITIVE = ("frontend_down_0_", "frontend_project_", "vocabulary_")


def _policy(quant):
    if quant not in _POLICIES:
        raise ValueError(f"Unknown weight compression {quant!r}")
    return _POLICIES[quant]


def quant_metadata(quant):
    """JSON-serializable recipe for a bundle manifest."""
    p = _policy(quant)
    result = dict(mode=quant, activation_dtype="float16", deployment_target="iOS18",
                  trunk=p.trunk, bits=p.bits,
                  fp16=["smooth", "day affine", "prefix sinks", "mode and position embeddings",
                        "normalization scales and biases", "biases"])
    if p.trunk == "linear" or p.mixed:
        gran = "per_channel" if p.channel_w8 else "per_block"
        result["linear"] = dict(mode="linear_symmetric", granularity=gran,
                                output_axis=0, block_size=None if p.channel_w8 else 32)
    if p.trunk == "lut":
        result["lut"] = dict(algorithm="deterministic scalar Lloyd on sorted binary16 values",
                             granularity="per_grouped_channel", group_size=p.group, channel_axis=0,
                             fallback_group_size=1, num_kmeans_workers=1,
                             enable_per_channel_scale=False)
    if p.mixed:
        result["mixed_w8"] = ["frontend.down.0", "frontend.project", "tied vocabulary"]
    result["fp16"].append("ctc_head")
    return result


@dataclass(frozen=True)
class _Encoding:
    kind: str
    bits: int
    # For linear: input channels per output-row block, 0 for per-channel,
    # -1 for legacy per-tensor. For LUT: number of output rows per palette.
    group: int
    channel_scale: bool = False


def _encoding(name, shape, p):
    name = name.replace(".", "_")
    if (p.trunk == "fp16" or "weight" not in name or len(shape) < 2
            or sum(x > 1 for x in shape) < 2 or any(tag in name for tag in _PROTECTED)
            or (p.vocab_only and "vocabulary_" not in name)):
        return None
    # Core ML stores tensors with fewer than ten elements as literals. The
    # legacy export additionally imposed a 64-element minimum on weights.
    if math.prod(shape) < (64 if p.legacy else 10):
        return None
    kind, bits = p.trunk, p.bits
    if p.mixed:
        if p.legacy:
            # The old first (linear) conversion folded /16 into the remaining
            # ConvPair weights. Their source names disappeared before the LUT pass.
            if "_convs_" in name and "frontend_down_0_" not in name:
                return None
            sensitive = ("frontend_down_0_", "ctc_head_", "vocabulary_")
        else:
            if "ctc_head" in name:
                return None
            sensitive = _SENSITIVE
        if any(tag in name for tag in sensitive):
            kind, bits = "linear", 8
    if kind == "linear":
        group = 0 if p.channel_w8 or shape[1] % 32 else 32
        return _Encoding(kind, bits, -1 if p.legacy else group)
    group = p.group if shape[0] % p.group == 0 else 1
    # Apple ANE Conv2d executes pure constexpr_lut_to_dense (per_grouped_channel,
    # group_size=32, axis=0) at 100% ANE; enable_per_channel_scale pushes Conv2d to CPU.
    return _Encoding(kind, bits, shape[0] if p.legacy else group, False)


def _group_palette(weight, bits):
    """Scalar k-means with deterministic initialization and exact 1-D Lloyd updates.

    On sorted values, prefix sums and binary searches give every cluster mean
    without allocating an elements-by-centers distance matrix. Fit each group
    independently, then assign indices against the actual rounded FP16 palette.
    """
    values = np.sort(weight.ravel().astype(np.float32))
    k = 1 << bits
    prefix = np.r_[0., values.cumsum(dtype=np.float64)]
    # Companded bins keep resolution around the median even when a matrix
    # contains isolated outliers. Allocate initial centers by the scalar
    # high-rate density f^(1/3), assigning them only to observed values.
    mid = values[len(values) // 2]
    span = max(float(values[3*len(values)//4] - values[len(values)//4]), 1e-7)
    limits = np.arcsinh((np.array([values[0], values[-1]], np.float64) - mid) / span)
    edges = mid + span * np.sinh(np.linspace(*limits, 257))
    starts = values.searchsorted(edges[1:-1])
    bounds = np.r_[0, starts, len(values)]
    counts = np.diff(bounds)
    occupied = counts > 0
    mass = np.cbrt(counts[occupied] * np.diff(edges)[occupied]**2)
    if not mass.any():
        return np.full(k, values[0], weight.dtype), np.zeros(values.size, np.uint8)
    cdf = np.r_[0., mass.cumsum()]
    targets = (np.arange(k) + .5) * cdf[-1] / k
    bins = cdf[1:].searchsorted(targets)
    sizes = counts[occupied][bins]
    fraction = (targets - cdf[bins]) / mass[bins]
    ranks = bounds[:-1][occupied][bins] + np.minimum((fraction * sizes).astype(int), sizes - 1)
    centers = values[ranks].astype(np.float64)
    for _ in range(48):
        cuts = np.r_[0, values.searchsorted((centers[1:] + centers[:-1]) * .5, side="right"), len(values)]
        size = np.diff(cuts)
        updated = np.divide(np.diff(prefix[cuts]), size, out=centers.copy(), where=size > 0)
        if np.array_equal(updated.astype(np.float16), centers.astype(np.float16)):
            centers = updated
            break
        centers = updated
    palette = centers.clip(values[0], values[-1]).astype(weight.dtype)
    c = palette.astype(np.float32)
    indices = np.searchsorted((c[1:] + c[:-1]) * .5, weight.ravel()).astype(np.uint8)
    return palette, indices


def _op_config(enc):
    import coremltools.optimize.coreml as opt

    if enc.kind == "lut":
        return opt.OpPalettizerConfig(mode="custom", lut_function=partial(_group_palette, bits=enc.bits),
                                      granularity="per_grouped_channel", channel_axis=0, group_size=enc.group,
                                      enable_per_channel_scale=enc.channel_scale,
                                      num_kmeans_workers=1, weight_threshold=0)
    if enc.group == 0:
        return opt.OpLinearQuantizerConfig(mode="linear_symmetric", dtype=f"int{enc.bits}",
                                           granularity="per_channel", weight_threshold=0)
    return opt.OpLinearQuantizerConfig(mode="linear_symmetric", dtype=f"int{enc.bits}",
                                       granularity="per_block", block_size=32, weight_threshold=0)


def _compress(model, policy):
    import coremltools as ct
    import coremltools.optimize.coreml as opt
    from coremltools.converters.mil.frontend.milproto.load import load

    spec = model.get_spec()
    if spec.specificationVersion != 9 or set(spec.mlProgram.functions) != {"main"}:
        raise ValueError("Expected an iOS 18 unifunction ML Program")
    ops = next(iter(spec.mlProgram.functions["main"].block_specializations.values())).operations
    configs = {}
    expected = set()
    for op in ops:
        if op.type != "const":
            continue
        value = op.outputs[0]
        shape = tuple(d.constant.size for d in value.type.tensorType.dimensions)
        enc = _encoding(value.name, shape, policy)
        if enc is None:
            continue
        key = "palettize_weights" if enc.kind == "lut" else "linear_quantize_weights"
        if key not in configs:
            configs[key] = opt.OptimizationConfig(global_config=None)
        configs[key].set_op_name(value.name, _op_config(enc))
        expected.add(value.name)
    if not configs:
        return model

    # Apply both stock optimization passes before lowering once. Two calls to
    # optimize.coreml would run the default graph pipeline between the passes,
    # fold conv/scale and lose names of the remaining ConvPair matrices.
    pipeline = ct.PassPipeline(pass_names=[])
    for key, config in configs.items():
        name = f"compression::{key}"
        pipeline.append_pass(name)
        pipeline.set_options(name, {"config": config})
    program = load(spec, spec.specificationVersion, model.weights_dir)
    result = ct.convert(program, source="milinternal", convert_to="mlprogram",
                        minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16,
                        compute_units=model.compute_unit, skip_model_load=True, pass_pipeline=pipeline)
    block = next(iter(result.get_spec().mlProgram.functions["main"].block_specializations.values()))
    compressed = {op.outputs[0].name.rsplit("_", 1)[0] for op in block.operations
                  if op.type in ("constexpr_lut_to_dense", "constexpr_blockwise_shift_scale")}
    if missing := expected - compressed:
        raise ValueError(f"Core ML skipped requested weights: {sorted(missing)}")
    result.user_defined_metadata.update(dict(model.user_defined_metadata))
    return result


def compress_function_v2(model, quant):
    """Compress an exported unifunction before its normal save_multifunction step."""
    policy = _policy(quant)
    return model if quant == "fp16" else _compress(model, policy)


def _simulate(weight, encoding, legacy=False):
    """Decode the packed-weight representation in FP16 before CPU FP32 inference."""
    w = np.ascontiguousarray(weight, dtype=np.float16)
    if encoding is None:
        return w, w.nbytes
    e = encoding
    packed_bytes = (w.size * e.bits + 7) // 8
    if e.kind == "lut":
        scale = None
        if e.channel_scale:
            scale = np.abs(w).max(axis=0, keepdims=True)
            scale[scale == 0] = 1
            w = w / scale
        result = np.empty_like(w)
        fitter = ane._scalar_kmeans if legacy else _group_palette
        for row in range(0, len(w), e.group):
            block = w[row:row+e.group]
            lut, indices = fitter(block, e.bits)
            result[row:row+e.group] = lut[indices].reshape(block.shape)
        if scale is not None:
            result *= scale
            packed_bytes += scale.nbytes
        return result, packed_bytes + 2 * (1 << e.bits) * (len(w) // e.group)
    if e.group == -1:
        groups = w.reshape(1, -1)
    else:
        width = (e.group or w.shape[1]) * math.prod(w.shape[2:])
        groups = w.reshape(-1, width)
    # Match coremltools 9 symmetric rounding, including scale precision.
    bound = 2 ** (e.bits - 1) - 1
    maximum = np.abs(groups).max(axis=1, keepdims=True)
    scales = (maximum + maximum) / (2 * bound)
    codes = np.rint(np.divide(groups, scales, out=np.zeros_like(groups), where=scales != 0))
    dense = (codes.clip(-bound, bound) * scales).astype(np.float16)
    return dense.reshape(w.shape), packed_bytes + scales.size * 2


def _audit_policies():
    return {
        "old_w8": _Policy("linear", 8, legacy=True),
        "old_w6_lut": _Policy("lut", 6, legacy=True),
        "old_w4_mixed": _Policy("lut", 4, mixed=True, legacy=True),
        "w8_channel": replace(_policy("w8"), channel_w8=True),
        "w8": _policy("w8"),
        "w6_lut": _policy("w6_lut"),
        "w6_mixed": _policy("w6_mixed"),
        "w4_linear": _policy("w4_linear"),
        "w4_lut_g32": _Policy("lut", 4, group=32),
        "w4_lut": _policy("w4_lut"),
        "w4_lut_g8": _Policy("lut", 4, group=8),
        "w4_mixed_lut": _Policy("lut", 4, group=16, mixed=True),
        "w4_mixed_lut_g32": _Policy("lut", 4, group=32, mixed=True),
        "w4_mixed_linear": _Policy("linear", 4, mixed=True),
        "vocab_w8": _Policy("linear", 8, vocab_only=True),
        "vocab_w6": _Policy("lut", 6, vocab_only=True),
    }


def _outputs(enc, dec, trial, day_affine, seeds, prompt, dec_positions):
    """Replay the live encoder at its native 16-bin quantum and the full Pass 2 clip."""
    import torch.nn.functional as F

    n = len(trial)
    padded = math.ceil(n / 16) * 16
    width = padded + 4  # no eviction on this clip; unused masked slots need no storage
    sh = torch.zeros(enc.frontend.smooth_state_shape)
    halos = torch.zeros(enc.frontend.unet_state_shape)
    k, v = [F.pad(seeds[key], (0, 0, 0, padded)) for key in ("enc_k_cache", "enc_v_cache")]
    ck, cv = [seeds[key] for key in ("cross_k_cache", "cross_v_cache")]
    slots = torch.arange(width)
    valid = (~(trial == -100).all(dim=1)).float()
    raw = ane._bc(F.pad(trial, (0, 0, 0, padded - n))[None])
    valid = F.pad(valid, (0, padded - n)).view(1, 1, 1, -1)
    hidden = []
    for start in range(0, n, 16):
        end = min(n - start, 16)
        pos = enc.embed_positions[start+4:start+20] + enc.mode_embedding[0]
        visible = ((slots < 4) | ((slots >= width-16-start) & (slots < width-16+end)
                                  & (slots <= width-16+torch.arange(16)[:, None])))
        mask = (~visible).float()[None, None] * -10000
        sl = slice(start, start + 16)
        kc, vc, _, h, sh, halos, k, v = enc.stream(raw[..., sl], ane._bc(pos[None]), valid[..., sl],
                                                  *day_affine, mask, sh, halos, k, v)
        hidden.append(h[:, :end])
        ck, cv = torch.cat((ck, kc[:, :, :end]), 2), torch.cat((cv, vc[:, :, :end]), 2)

    def logits(kcross, vcross):
        length = len(prompt)
        cache = torch.zeros(len(dec.layers) * dec.layers[0].self_attn.heads, 3, length, kcross.shape[-1])
        self_mask = torch.full((length, length), -10000.).triu(1)[None, None]
        out, _, _ = dec.decode(prompt, ane._bc(dec_positions[None, :length]), self_mask,
                               torch.zeros(1, 1, 1, kcross.shape[2]), None, kcross, vcross,
                               cache, cache, prefill=True, beams=1)
        return out.numpy()

    mask = (torch.arange(width) >= n+4).float()[None, None, None] * -10000
    pk, pv, ph = enc(raw, valid, *day_affine, mask)
    return dict(hidden=torch.cat(hidden, 1).numpy(), logits=logits(ck, cv),
                pass2_hidden=ph[:, :n+4].numpy(), pass2_logits=logits(pk[:, :, :n+4], pv[:, :, :n+4]))


@torch.inference_mode()
def audit_trial_130(checkpoint, cache, *, val_only, on_result=None):
    """Matched weight-only simulation on all 332 bins. Reads only validation neural input."""
    import h5py
    from . import causal_fettuccine_whisper as cw
    from . import fettuccine_data as fd
    from .coreml_ane_profiler import verify_pytorch_parity

    if not val_only:
        raise ValueError("Validation-only audit requires val_only=True")
    checkpoint = Path(checkpoint)
    info = fd.read_run_info(checkpoint.parent)
    saved, sha = fd.load_checkpoint(checkpoint)
    if (saved["manifest"] != info["manifest"] or saved["config"] != info["config"]
            or info["settings"]["max_epochs"] != 400 or info.get("is_architecture_stub")
            or saved.get("is_architecture_stub")):
        raise ValueError("Expected a matching 400-epoch Base checkpoint and run manifest")
    with h5py.File(cache, "r") as f:
        val = fd.CacheSplit(f, "val")
        trial, day = val.spikes(130).float(), int(val.days[130])
        if (val.signature() != info["manifest"]["val_index_sha256"] or day != 13
                or trial.shape != (332, 512) or day not in info["manifest"]["past"]):
            raise ValueError("Historical T15 validation trial 130 does not match this checkpoint")
    model, tok = cw.load_causal_model(checkpoint.parent)
    cw.restore(model, saved["model"])
    model.configure("zero_shot", "off")
    model.eval().requires_grad_(False)
    enc = ane.Encoder(model, True, "matmul4d").eval()
    dec = ane.Decoder(model, True, "matmul4d").eval()
    seeds = {key: value.half().float() for key, value in enc.sinks().items()}
    day_affine = [t.half().float() for t in ane.day_affine(model, day)]
    prompt = torch.tensor(tok.prefix_tokens)
    positions = model.whisper.model.decoder.embed_positions.weight.half().float()
    # Independently check the FP16-weight export reference against the trained
    # PyTorch forward, including both masks and the last native prompt logit.
    native = {}
    for bidir, prefix in ((False, ""), (True, "pass2_")):
        source = model.encode([trial], day_ids=[day], bidirectional=bidir, apply_jitter=False)
        native[prefix+"hidden"] = source.last_hidden_state[:, 0 if bidir else 4:].numpy()
        native[prefix+"logits"] = model.whisper(encoder_outputs=source, decoder_input_ids=prompt[None],
                                               use_cache=False).logits[:, -1:].numpy()
    del model, saved
    # All arms use identical FP16 source constants and FP32 arithmetic. Keep one
    # clean half copy per projection to prevent cumulative requantization.
    matrices = []
    for network in (enc, dec):
        network.half().float()
        for name, param in network.named_parameters():
            if _encoding(name, param.shape, _policy("w8")) is not None:
                matrices.append((name, param, param.detach().numpy().astype(np.float16)))
    def forward():
        return _outputs(enc, dec, trial, day_affine, seeds, prompt, positions)
    reference = forward()
    rows = {}
    for mode, policy in _audit_policies().items():
        sse, count, nbytes, vocab_sse, vocab_count = 0., 0, 0, 0., 0
        for name, param, w in matrices:
            rule = _encoding(name, w.shape, policy)
            dense, size = _simulate(w, rule, policy.legacy)
            delta = np.subtract(w, dense, dtype=np.float32)
            error = np.square(delta).sum(dtype=np.float64)
            if "vocabulary" in name:
                vocab_sse += error
                vocab_count += w.size
            sse += error
            count += w.size
            nbytes += size
            param.copy_(torch.from_numpy(dense))
        outputs = forward()
        metrics = verify_pytorch_parity(reference, outputs)
        for key, a in reference.items():
            metrics[key]["rmse"] = float(np.sqrt(np.mean((a.astype(np.float64) - outputs[key])**2)))
        row = dict(weight_rmse=math.sqrt(sse/count), vocab_weight_rmse=math.sqrt(vocab_sse/vocab_count),
                   matrix_elements=count, matrix_payload_bytes=nbytes, **metrics)
        rows[mode] = row
        if on_result:
            on_result(mode, row)
    return dict(checkpoint_sha256=sha, validation_index_sha256=info["manifest"]["val_index_sha256"],
                split="val", trial=130, day=day, bins=len(trial), prefix=prompt.tolist(),
                reference_vs_native=verify_pytorch_parity(native, reference), modes=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulate iOS 18 weight compression on T15 validation trial 130")
    parser.add_argument("--val-only", required=True, action="store_true")
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("checkpoints/pilot2_causal_l0_v2d_base_s42_final/BEST.pt"))
    parser.add_argument("--cache", type=Path, default=Path("data/processed/t15_b2t25_cache.h5"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    report = audit_trial_130(args.checkpoint, args.cache, val_only=args.val_only,
                            on_result=lambda name, row: print(json.dumps({name: row}), flush=True))
    print(json.dumps({k: v for k, v in report.items() if k != "modes"}))
