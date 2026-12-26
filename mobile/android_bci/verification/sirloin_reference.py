"""PyTorch references for validation-only SIRLOIN replay and Stationary/Frame-LN fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import WhisperConfig, WhisperForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(ROOT / "src"),
    str(ROOT / "scripts"),
    str(ROOT / "mobile/iphone_causal_bci/Verification"),
    str(Path(__file__).resolve().parent),
]
import export_fettuccine_pack as fett
import metal_parity as ref
from pack_io import validation

from bit_experiments import causal_fettuccine_whisper as cw
from bit_experiments import coreml_ane_metal as metal

ILME_PATHS = [[4, 5], [4, 6, 7], [4, 6], [7]]
SHAPES = {**fett.SHAPES, "tiny": (64, 2, 1, 137, 263, (23, 17, 11, 7))}


@torch.no_grad()
def make_model(
    arch="tiny",
    *,
    seed=42,
    channels=512,
    frontend="frame_ln_stationary",
    entry="double_gelu",
    tap="adapter",
    center_tau=0.0,
    capacity=None,
    day_ids=(3, 8),
):
    d, layers, heads, ff, vocab, widths = SHAPES[arch]
    eos = 50256 if vocab == 51864 else vocab - 7
    wait = 50361 if vocab == 51864 else vocab - 2
    sinks = 4
    length = (capacity or (96 if arch == "tiny" else 2556)) + sinks
    cfg = WhisperConfig(
        d_model=d,
        encoder_layers=layers,
        decoder_layers=layers,
        encoder_attention_heads=heads,
        decoder_attention_heads=heads,
        encoder_ffn_dim=ff,
        decoder_ffn_dim=ff,
        vocab_size=vocab,
        max_source_positions=length,
        max_target_positions=128,
        pad_token_id=eos,
        eos_token_id=eos,
        decoder_start_token_id=eos + 1,
        bos_token_id=eos + 1,
        suppress_tokens=[1, 2, 3],
        begin_suppress_tokens=[0],
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = cw.CausalFettuccineWhisper(
            WhisperForConditionalGeneration(cfg),
            widths=widths,
            in_channels=channels,
            ctc_tap=tap,
            prefix_sink_bins=sinks,
            dual_mask_bidir_prob=0.15,
            max_source_positions=length,
            unet_causal_mode=frontend,
            neural_entry_mode=entry,
            lora_rank=8,
            day_input_mode="shift_scale_ortho",
            day_ids=list(day_ids),
            stop_mode="nocaptions",
            wait_token_id=wait,
            causal_input_center_tau_bins=center_tau,
        )
        model.configure("zero_shot", "off")
        model.eval().requires_grad_(False)
        for day in day_ids:
            arm = model.day_input.maps[str(day)]
            arm.skew_raw.normal_(std=0.015)
            arm.delta_gain.normal_(std=0.05)
            arm.bias.normal_(std=0.12)
        for name, p in model.named_parameters():
            if name.endswith(".b.weight"):
                p.normal_(std=0.003)
        # Two competitive classes give both blank and nonblank frames even
        # with an untrained CTC head. Keep the remaining classes in softmax.
        model.ctc_head[1].bias[2:].fill_(-4.0)
        # Without pretraining, beam search would always prefer an immediate
        # EOS. Give the first step three competitive lexical candidates, then
        # a new lexical token and finally EOS. Cross-attention is still live.
        decoder = model.whisper.model.decoder
        table = decoder.embed_tokens.weight
        # Deeper random Whisper models have a much larger residual stream
        # and 50k competing classes. Scale the positional directions with
        # sqrt(width) so the same branching path survives LayerNorm.
        tiny = arch == "tiny"
        first = 12 if tiny else 12 + 4 * (seed % 11)
        strength = (11.0 if tiny else 16.0) / d**0.5
        table[first : first + 3, 0] = torch.tensor([1.0, 0.94, 0.9]) * strength
        table[first + 3, 1] = table[eos, 2] = 1.1 * strength
        for i in range(3):
            decoder.embed_positions.weight[i + 1, i] = (1.5 + i * 0.75) * (1.0 if tiny else d**0.5)
    return model, fett.synthetic_tokens(eos, [eos + 1, wait + 1], wait)


@torch.inference_mode()
def _checkpoint_sinks(model, cache):
    """Build the prefix KV from the original incremental model before LoRA folding."""
    state = model.init_incremental_state(max_neural_bins=model.chunk_bins)
    count = model.prefix_sink_bins
    seeds = {}
    for key in ("k", "v"):
        source = getattr(state, f"enc_{key}_cache")[:, :, :count]
        projected = []
        for layer in model.whisper.model.decoder.layers:
            attn = layer.encoder_attn
            values = getattr(attn, key + "_proj")(state.sink_hidden)
            projected.append(values.view(count, attn.num_heads, attn.head_dim).transpose(0, 1))
        # Sink sidecars round to FP16 before any selected cache compression.
        compact = cache in ("q8_0", "q8_source", "q11_0")
        seeds[f"enc_{key}_cache"] = ref.cache_values(source.half().float(), compact, cache)
        seeds[f"cross_{key}_cache"] = ref.cache_values(torch.stack(projected).half().float(), cache != "fp16", cache)
    return seeds


def prepare(model, manifest, *, val_only, pack=None, provenance=None, kv_cache=None):
    if not val_only:
        raise ValueError("Expected --val-only")
    validation(manifest)
    spec = manifest["metal"]
    cache = kv_cache or spec.get("kv_cache", "fp16")
    fp32 = manifest["day_affines"]["dtype"] == "<f4"
    if (manifest.get("calibration") or {}).get("packed_bytes"):
        if pack is None or provenance is None:
            raise ValueError("Fitted pack requires matched checkpoint provenance")
        return ref.fitted_reference(
            model,
            pack,
            provenance,
            {
                "fitted_weights": True,
                "fp32_preprocess": fp32,
                "weight_sha256": spec["weight_sha256"],
                "quant": manifest["quant"],
                "kv_cache": cache,
            },
        )
    # Folding before initializing the prefix can move an FP16 tie and then
    # change an entire quantized cross-attention block. Recompute the seeds
    # from the checkpoint without reading the exported pack as the oracle.
    seeds = _checkpoint_sinks(model, cache)
    enc, dec, _, positions = ref.prepare(
        model, manifest["quant"], cache, spec.get("quant_overrides"), fp32_preprocess=fp32
    )
    return enc, dec, seeds, positions


def cache_variants(model, manifest, modes, *, val_only):
    """Share folded weights without rounding sink or self KV more than once."""
    if not modes or (len(modes) > 1 and modes[0] != "fp16"):
        raise ValueError("Multi-cache generation must start with the uncompressed FP16 seed")
    networks = prepare(model, manifest, val_only=val_only, kv_cache=modes[0])
    enc, dec, seeds, positions = networks
    yield modes[0], networks
    for mode in modes[1:]:
        # apply_boundaries registers decoder self-KV forward hooks. Give it
        # clean projection modules sharing the existing quantized weights.
        # Each cache also starts with a fresh mapping of uncompressed sinks.
        for layer in dec.layers:
            attn = layer.self_attn
            attn.k_proj = ref.ane._dense(attn.k_proj, False).eval()
            attn.v_proj = ref.ane._dense(attn.v_proj, False).eval()
        yield mode, ref.apply_boundaries(model, (enc, dec, dict(seeds), positions), mode, enc.fp32_preprocess)


def _teacher_logits(dec, positions, cross, ids):
    """TurnSearch uses FP32 self K/V and logits even when live KV is compact."""
    x = dec.vocabulary.embed(torch.tensor([ids])) + positions[: len(ids)]
    mask = torch.full((len(ids), len(ids)), -10000.0).triu(1)[None, None]
    for i, layer in enumerate(dec.layers):
        y = layer.self_norm(x)
        attention = layer.self_attn
        # Use the weights directly to bypass live self-KV rounding hooks.
        k, v = (attention.split(F.linear(y, op.weight, op.bias)) for op in (attention.k_proj, attention.v_proj))
        x = x + attention(y, k, v, mask)
        x = x + layer.cross_attn(layer.cross_norm(x), cross[0][i : i + 1], cross[1][i : i + 1], 0.0)
        x = layer.ffn(x)
    return dec.vocabulary(dec.norm(x))[0]


@torch.inference_mode()
def ilme(model, networks, tokens, paths):
    enc, dec, seeds, positions = networks
    day = min(model.day_input.day_ids)
    _, _, cross = ref.encode(model, enc, seeds, torch.zeros(64, model.in_channels), day)
    if cross[0].size(2) != 64 + model.prefix_sink_bins:
        raise ValueError("ILME requires a 64-bin silence window plus sinks")
    eos, prefix = tokens["eos_id"], tokens["prefix_tokens"]
    scores = []
    for path in paths:
        logits = _teacher_logits(dec, positions, cross, prefix + path)[len(prefix) - 1 :, : eos + 1]
        logits[:, [v for v in tokens["suppress_tokens"] if 0 <= v < eos]] = -torch.inf
        logits[0, [v for v in tokens["begin_suppress_tokens"] if 0 <= v < eos]] = -torch.inf
        target = torch.tensor(path + [eos])
        selected = logits.log_softmax(-1).gather(1, target[:, None])
        if not selected.isfinite().all():
            raise ValueError("ILME paths must be emittable, unsuppressed lexical IDs")
        scores.append(float(selected.sum()))
    return scores


def _decoder(model, networks, cross, hidden, prompt, forced, max_tokens, *, beam):
    _, dec, _, positions = networks
    runtime = ref.TorchLogits(dec, positions, cross)
    runtime.fp16_classification = True
    logits = np.stack([runtime.prefill(forced[:i]) for i in range(1, len(forced) + 1)]).astype("<f4")
    decoder = ref.RuntimeDecoder(runtime, model)
    args = (BaseModelOutput(last_hidden_state=hidden), prompt, [[]], max_tokens)
    decoder.beams = 1
    greedy = decoder.streaming_greedy(*args, allow_empty_start=True, allow_wait=False).tokens[0]
    result = {"greedy": {"token_ids": greedy}}
    if beam:
        decoder.beams = 3
        ids = decoder.streaming_beam(*args, beam_size=3, length_penalty=0.2, allow_wait=False).tokens[0]
        result["beam3"] = {"token_ids": ids}
        wide = ref.FullPrefixDecoder(runtime, model)
        ids8 = wide.streaming_beam(*args, beam_size=8, length_penalty=0.2, allow_wait=False).tokens[0]
        result["beam8"] = {"token_ids": ids8}
    return logits, result


def _confla3(model, networks, tokens, hidden, cross, max_tokens):
    """Independent arrival-by-arrival greedy ConfLA-3 using the training policy."""
    from bench_coreml_v2d import POLICY, streaming
    from tokenizers.decoders import ByteLevel

    pieces = {i: text for text, i in tokens["tokenizer"]["model"]["vocab"].items() if i < tokens["eos_id"]}
    byte_level = ByteLevel()

    class Tokenizer:
        @staticmethod
        def decode(ids, *, skip_special_tokens):
            return byte_level.decode([pieces[i] for i in ids if i in pieces])

    policy = streaming.make_policies([POLICY])[POLICY]
    _, dec, _, positions = networks
    s = model.prefix_sink_bins
    cap = model.max_source_positions - s
    prompt = tokens["prefix_tokens"]
    encoded = BaseModelOutput(last_hidden_state=hidden)
    n = hidden.shape[1]
    for start in range(0, n, 16):
        end = min(start + 16, n)
        skip = max(0, start + 16 - cap)
        visible = [torch.cat((v[:, :, :s], v[:, :, s + skip : s + end]), 2) for v in cross]
        runtime = ref.TorchLogits(dec, positions, visible)
        runtime.fp16_classification = True
        decoder = ref.RuntimeDecoder(runtime, model)
        result = decoder.streaming_greedy(
            encoded, prompt, [policy.committed_ids], max_tokens, allow_empty_start=True, allow_wait=end < n
        )
        ids = result.tokens[0]
        if end == n:
            return {"token_ids": ids}
        previous = candidate = None
        if policy.needs_hysteresis_check(Tokenizer, ids, False):
            previous, candidate = decoder.score_tails_from_encoder(
                encoded,
                [0, 0],
                prompt,
                [policy.committed_ids] * 2,
                policy.hysteresis_tails(ids),
                [model.wait_token_id] * 2,
            )
        policy.step(
            Tokenizer,
            ids,
            result.logprobs[0],
            end * 20,
            False,
            ended=result.ended[0],
            score_prev=previous,
            score_cand=candidate,
            no_speech_prob=result.no_speech_probs[0],
        )
    raise ValueError("Empty ConfLA-3 input")


def _future(model, enc, seeds, raw, day, cuts, alternative, baseline):
    """Hold the prefix fixed, changing only future inputs at every tested cut."""
    if not cuts or len(cuts) != len(set(cuts)) or alternative.shape != raw.shape:
        raise ValueError("Expected distinct future cuts and a full alternative recording")
    hidden, blank, cross, winners = baseline
    for cut in cuts:
        if not 0 < cut < len(raw) or torch.equal(raw[cut:], alternative[cut:]):
            raise ValueError("Future perturbation must change samples after each cut")
        trial = torch.cat((raw[:cut], alternative[cut:]))
        h, b, kv, top = ref.encode(model, enc, seeds, trial, day, keep_history=True, blank_winners=True)
        if (
            not torch.equal(hidden[:, :cut], h[:, :cut])
            or not torch.equal(blank[:, :cut], b[:, :cut])
            or not torch.equal(winners[:, :cut], top[:, :cut])
        ):
            raise ValueError(f"Nonzero future response at bin {cut}")
        n = model.prefix_sink_bins + cut
        for a, z in zip(cross, kv, strict=True):
            if not torch.equal(a[:, :, :n], z[:, :, :n]):
                raise ValueError(f"Nonzero future cross KV response at bin {cut}")
        if torch.equal(hidden[:, cut:], h[:, cut:]):
            raise ValueError(f"Future vector has no effect after bin {cut}")


@torch.inference_mode()
def probe(model, networks, tokens, trial, raw, max_tokens, *, future, background):
    """Return a native-shaped report row and the raw arrays expected under --probe-out."""
    enc, _, seeds, _ = networks
    day, prompt, forced = trial["day"], tokens["prefix_tokens"], trial["decoder_input_ids"]
    captures = []

    def capture(_module, _args, output):
        captures.append(1.0 - output.softmax(-1)[0, :, 0])

    hook = enc.ctc_head.register_forward_hook(capture)
    try:
        live = ref.encode(model, enc, seeds, raw, day, keep_history=True, blank_winners=True)
    finally:
        hook.remove()
    h, blank, cross, winners = live
    cuts = trial["future_cuts"]
    _future(model, enc, seeds, raw, day, cuts, future, live)
    s = model.prefix_sink_bins
    skip = max(0, (len(raw) + 15) // 16 * 16 - (model.max_source_positions - s))
    if skip:
        cross = [torch.cat((v[:, :, :s], v[:, :, s + skip :]), dim=2) for v in cross]
    logits, result = _decoder(model, networks, cross, h, prompt, forced, max_tokens, beam=True)
    result.update(
        id=trial["id"],
        max_future_delta=0.0,
        confla3=_confla3(model, networks, tokens, h, live[2], max_tokens),
        future_boundaries=len(cuts),
        ilme_logprobs=background,
    )
    arrays = {
        "logits": logits,
        "encoder_hidden": h[0].numpy(),
        "ctc_blank": blank[0].numpy(),
        "ctc_nonblank": captures[0].numpy(),
        "ctc_blank_winner": winners[0].numpy().astype("u1"),
    }
    if trial.get("revision_bins"):
        rev_h, _, _, rev_cross = ref.revision_reference(model, enc, raw[: trial["revision_bins"]], day)
        rev_logits, revision = _decoder(model, networks, rev_cross, rev_h, prompt, forced, max_tokens, beam=False)
        result["pass2"] = revision["greedy"]
        arrays.update(pass2_logits=rev_logits, pass2_encoder_hidden=rev_h[0].numpy())
    return result, arrays


class _StoredDays(torch.nn.Module):
    """Expose physical-order affine blocks through the checkpoint's native-order API."""

    def __init__(self, manifest, pack):
        super().__init__()
        config = manifest["day_affines"]
        self.channels = c = manifest["in_channels"]
        order = fett.fw.array_channel_groups(c).flatten()
        if config["channel_order"] != order.tolist():
            raise ValueError("Unexpected day affine permutation")
        self.day_ids = config["day_ids"]
        rows = np.fromfile(pack / "day_affines.bin", dtype=config["dtype"]).reshape(len(self.day_ids), c * 129)
        if not np.isfinite(rows).all():
            raise ValueError("Nonfinite daily affine map")
        self.rows = dict(zip(self.day_ids, torch.from_numpy(rows).float(), strict=True))
        self.inverse = order.argsort()

    def export_effective_affine(self, day):
        if day not in self.rows:
            return torch.eye(self.channels), torch.zeros(self.channels)
        row = self.rows[day]
        weight = torch.block_diag(*row[: -self.channels].reshape(-1, 128, 128))
        return weight[self.inverse][:, self.inverse], row[-self.channels :]

    def forward(self, raw, days):
        return torch.stack([F.linear(x, *self.export_effective_affine(int(d))) for x, d in zip(raw, days, strict=True)])


@torch.inference_mode()
def from_pack(pack, manifest, tokens, *, val_only, kv_cache=None):
    """Restore a PyTorch oracle on machines without the original HF directory.

    The caller validates every payload digest. A reference built from the
    checkpoint, when supplied, remains independent of these unpacking routines.
    """
    from bit_experiments.sirloin_quant_calib import _PackReader

    if not val_only:
        raise ValueError("Expected --val-only")
    validation(manifest)
    spec = manifest["metal"]
    eos = tokens["eos_id"]
    fp32 = manifest["day_affines"]["dtype"] == "<f4"
    if spec["blank_id"] != 0 or spec.get("lookahead_bins", 0):
        raise ValueError("SIRLOIN parity requires a zero-lookahead validation pack")
    with np.load(pack / "sink_states.npz", allow_pickle=False) as z:
        positions = torch.from_numpy(z["dec_embed_positions"])
        cfg = WhisperConfig(
            d_model=manifest["d_model"],
            encoder_layers=spec["n_enc_layers"],
            decoder_layers=spec["n_dec_layers"],
            encoder_attention_heads=manifest["n_heads"],
            decoder_attention_heads=manifest["n_heads"],
            encoder_ffn_dim=spec["ffn_dim"],
            decoder_ffn_dim=spec["decoder_ffn_dim"],
            vocab_size=manifest["vocab_size"],
            max_source_positions=manifest["max_source_positions"],
            max_target_positions=len(positions),
            pad_token_id=eos,
            eos_token_id=eos,
            decoder_start_token_id=tokens["prefix_tokens"][0],
            bos_token_id=tokens["prefix_tokens"][0],
            suppress_tokens=tokens["suppress_tokens"],
            begin_suppress_tokens=tokens["begin_suppress_tokens"],
        )
        model = cw.CausalFettuccineWhisper(
            WhisperForConditionalGeneration(cfg),
            widths=tuple(spec["widths"]),
            in_channels=manifest["in_channels"],
            ctc_tap=spec["ctc_tap"],
            prefix_sink_bins=manifest["prefix_sink_bins"],
            dual_mask_bidir_prob=0.15 if "mode_embedding" in z else 0.0,
            max_source_positions=manifest["max_source_positions"],
            unet_causal_mode=spec["unet_causal_mode"],
            neural_entry_mode=spec.get("neural_entry_mode", "double_gelu"),
            lora_rank=1,
            stop_mode="nocaptions",
            wait_token_id=tokens["wait_id"],
            causal_input_center_tau_bins=spec["center_tau"],
        )
        model.configure("zero_shot", "off")
        model.day_input = _StoredDays(manifest, pack)
        model.eval().requires_grad_(False)
        ref.ane.fold_lora_modules(model)
        encoder, decoder = model.whisper.model.encoder, model.whisper.model.decoder
        encoder.embed_positions.weight.copy_(torch.from_numpy(z["enc_embed_positions"]))
        decoder.embed_positions.weight.copy_(positions)
        if model.mode_embedding is not None:
            model.mode_embedding.weight.copy_(torch.from_numpy(z["mode_embedding"]))
        elif manifest["pass2_max_bins"]:
            raise ValueError("Missing mode embedding for Pass 2")
        # Live decoding consumes the precomputed KV seeds. A live-only
        # export may omit the raw prefix used by the revision encoder.
        if manifest["pass2_max_bins"]:
            if "prefix_sink" not in z:
                raise ValueError("Missing revision prefix for Pass 2")
            model.prefix_sink[0].copy_(torch.from_numpy(z["prefix_sink"]))
        seeds = {k: torch.from_numpy(z[k]).float() for k in z if k.endswith("_cache")}

    class Reader(_PackReader):
        def get(self, name, shape, *, raw=False):
            if name == "smooth" and fp32:
                entry = self.entries.pop(name)
                self.stream.seek(entry["offset"])
                value = fett._unpack(np.fromfile(self.stream, "u1", count=entry["bytes"]), entry)
                if not raw or entry["bits"] != 32 or not entry["raw"] or value.shape != shape:
                    raise ValueError("Expected raw FP32 smoothing")
                return value, None
            return super().get(name, shape, raw=raw)

    with (pack / metal.WEIGHTS).open("rb") as file:
        reader = Reader(file, spec["tensors"])
        reader.linear("vocab", model.whisper.proj_out)
        decoder.embed_tokens.weight.copy_(model.whisper.proj_out.weight)
        reader.transformer("dec", decoder, True)
        reader.frontend(model)
        reader.transformer("enc", encoder, False)
        reader.linear(
            "cross_kv",
            *(op for layer in decoder.layers for op in (layer.encoder_attn.k_proj, layer.encoder_attn.v_proj)),
        )
        if reader.entries:
            raise ValueError("Unexpected packed coefficients")
    enc = ref.ane.Encoder(model, False, "matmul4d").eval()
    enc.frontend.smooth.copy_(reader.smooth)
    dec = ref.ane.Decoder(model, False, "matmul4d").eval()
    networks = ref.apply_boundaries(
        model, (enc, dec, seeds, positions.half().float()), kv_cache or spec.get("kv_cache", "fp16"), fp32
    )
    return model, networks
