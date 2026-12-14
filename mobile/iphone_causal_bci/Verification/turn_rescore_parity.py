#!/usr/bin/env python3
"""Validation-only comparisons for the optional Metal turn scorer.

Report three different questions separately. Compare released W8/Q8 scores
to the original FP checkpoint, run ProjectedDecoder with the *same* quantized
weights and observed cross KV, then replay its masked log softmax on exactly
the logits used by the Metal search. Only the last test isolates normalization.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from compare_metal import digest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from eval_ood_rerank_ilme_mbr import DynamicCache, ProjectedDecoder

from bit_experiments.coreml_ane_metal import unpack_matrix

NBEST = "542793fa5be30e434166673d6898f37d2e99fac8228c90bf5fe033e620b6db3f"
BACKGROUND = "73f642df8040f7703c294b48087481da7b7a58f409ebc0b1fa34984b87a26389"
PACK = "5a9a49c6ad12a6117e7ec7a57f032e80e6c2700a5c30af4940f1756acf7e7b05"


def pinned(path: Path, sha256: str):
    if digest(path) != sha256:
        raise ValueError(f"Expected pinned T15 validation file {path.name}")
    return json.loads(path.read_text()) if path.suffix == ".json" else path


def decoder(directory, manifest, meta):
    """Independent W8 unpack into Hugging Face Whisper. Cross KV is supplied separately."""
    from transformers.models.whisper.modeling_whisper import WhisperConfig, WhisperDecoder

    metal = manifest["metal"]
    d, heads = manifest["d_model"], manifest["n_heads"]
    weights = np.memmap(pinned(directory / "metal_weights.bin", PACK), dtype=np.uint8, mode="r")
    pos = pinned(directory / "sink_states.npz", metal["sidecar_sha256"]["sink_states.npz"])
    config = WhisperConfig(vocab_size=manifest["vocab_size"], d_model=d, decoder_layers=metal["n_dec_layers"],
                           decoder_attention_heads=heads, encoder_attention_heads=heads,
                           decoder_ffn_dim=metal["decoder_ffn_dim"], max_target_positions=manifest["cache_size"],
                           eos_token_id=meta["eos_id"], pad_token_id=meta["eos_id"])
    config._attn_implementation = "sdpa"
    model = WhisperDecoder(config).eval()

    def read(key):
        spec = metal["tensors"][key]
        a, r, c = spec["offset"], spec["rows"], spec["cols"]
        raw = weights[a:a + spec["bytes"]]
        if spec["raw"]:
            return torch.from_numpy(raw.view("<f2").reshape(r, c).astype("f4"))
        if spec["bits"] != 8 or spec["group"] != c or len(raw) != r * (c + 6):
            raise ValueError("Require unpadded W8 rows")
        packed = raw[:r*c].reshape(r, c)
        params = raw[r*c:r*c + 4*r].view("<f2").reshape(r, 1, 2)
        matrix = unpack_matrix(packed, params, 8, c)
        bias = raw[-2*r:].view("<f2")
        return torch.from_numpy(matrix.astype("f4")), torch.from_numpy(bias.astype("f4"))

    def fill(module, pair):
        w, b = pair
        module.weight.copy_(w)
        if module.bias is not None:
            module.bias.copy_(b)
        elif b.count_nonzero():
            raise ValueError("Unexpected key-projection bias")

    model.embed_tokens.weight.copy_(read("vocab")[0])
    positions = np.load(pos)["dec_embed_positions"][:config.max_target_positions]
    model.embed_positions.weight.copy_(torch.from_numpy(positions.astype("<f2")))
    fill(model.layer_norm, read("dec.ln"))
    for i, layer in enumerate(model.layers):
        prefix = f"dec.{i}."
        w, b = read(prefix + "qkv")
        for name, pair in zip(("q_proj", "k_proj", "v_proj"), zip(w.chunk(3), b.chunk(3)), strict=True):
            fill(getattr(layer.self_attn, name), pair)
        for key, module in [("self_ln", layer.self_attn_layer_norm), ("out", layer.self_attn.out_proj),
                            ("cross_ln", layer.encoder_attn_layer_norm), ("cross_q", layer.encoder_attn.q_proj),
                            ("cross_out", layer.encoder_attn.out_proj), ("ff_ln", layer.final_layer_norm),
                            ("fc1", layer.fc1), ("fc2", layer.fc2)]:
            fill(module, read(prefix + key))
        # An accidentally recomputed cross cache must fail loudly.
        for proj in (layer.encoder_attn.k_proj, layer.encoder_attn.v_proj):
            proj.weight.fill_(torch.nan)
    return model


def projected(meta, model=None):
    if model is None:
        model = SimpleNamespace(layers=[])
    whisper = SimpleNamespace(model=SimpleNamespace(decoder=model), config=SimpleNamespace(eos_token_id=meta["eos_id"]),
                              generation_config=SimpleNamespace(**meta),
                              proj_out=lambda x: torch.nn.functional.linear(x, model.embed_tokens.weight))
    width = model.config.d_model if hasattr(model, "config") else 1
    return ProjectedDecoder(SimpleNamespace(whisper=whisper), torch.zeros(1, 1, width))


def bind_cross(probe, path, manifest):
    heads = manifest["n_heads"]
    layers = manifest["metal"]["n_dec_layers"]
    source = np.fromfile(path, "<f2").reshape(layers, -1, 2, heads, 64)
    if not 0 < source.shape[1] <= manifest["max_source_positions"]:
        raise ValueError("Invalid observed source")
    probe.hidden = torch.zeros(1, source.shape[1], heads * 64)
    probe.cross = DynamicCache()
    for i, pair in enumerate(source):
        k, v = torch.from_numpy(pair).float().permute(1, 2, 0, 3).contiguous()
        probe.cross.update(k[None], v[None], i)


def trace(probe, prefix, base, case, vocab):
    """Rebuild the search from real logits without reading Metal's parent links."""
    width, eos = case["beam"], probe.eos
    rows = np.fromfile(str(base) + ".beam.f32", "<f4").reshape(-1, vocab)
    if (len(rows) - 1) % width:
        raise ValueError("Truncated beam trace")
    live = [(0.0, (), 0.0)]
    finished = []
    steps = (len(rows) - 1) // width + 1
    for step in range(steps):
        logits = torch.from_numpy(rows[:1] if not step else rows[1 + width * (step - 1):1 + width * step])
        raw = probe._allowed_log_softmax(logits, step1=not step)
        full = logits.log_softmax(-1)[:, :eos + 1].clone()
        full[~raw.isfinite()] = -torch.inf
        next_live = []
        for i, (score, path, allowed) in enumerate(live):
            finished.append(((score + float(full[i, eos])) / (step + 1) ** .2, path, allowed + float(raw[i, eos])))
            for tok in full[i, :eos].topk(width).indices.tolist():
                next_live.append((score + float(full[i, tok]), path + (tok,), allowed + float(raw[i, tok])))
        live = sorted(next_live, key=lambda item: -item[0])[:width]
        finished.sort(key=lambda item: -item[0])
        done = step + 1 == 48 or (len(finished) >= width and live[0][0] / 48**.2 <= finished[width-1][0])
        if done != (step == steps - 1):
            raise AssertionError(f"Stopping bound differs in {base.name} at step {step}")
    if [list(path) for _, path, _ in finished[:width]] != case["tokens"]:
        raise AssertionError(f"Ordered beam or token ancestry differs in {base.name}")
    prefixes = json.loads(Path(str(base) + ".prefixes.json").read_text())
    index = {tuple(ids): i for i, ids in enumerate(prefixes)}
    logits = torch.from_numpy(np.fromfile(str(base) + ".bg.f32", "<f4").reshape(len(prefixes), eos + 1))
    lp = probe._allowed_log_softmax(logits)
    first = index[tuple(prefix)]
    lp[first] = probe._allowed_log_softmax(logits[first], step1=True)
    silence = []
    for ids in case["tokens"]:
        selected = [lp[index[tuple(prefix + ids[:j])], tok].item() for j, tok in enumerate(ids + [eos])]
        silence.append(sum(selected))
    return [v for _, _, v in finished[:width]], silence


def describe(errors):
    a = np.abs(np.asarray(errors, dtype=np.float64))
    if not a.size or not np.isfinite(a).all():
        raise ValueError("Missing or non-finite comparison")
    return dict(count=len(a), mean=float(a.mean()), median=float(np.median(a)),
                p95=float(np.quantile(a, .95)), max=float(a.max()))


def precision_controls(args, manifest, prompt, archive, background, cases, trials, errors):
    """Separate the input, cross KV and decoder changes on fixed archived paths.

    Only the six validation examples in the phone replay pack are needed.
    All arithmetic in these controls runs on the CPU.
    """
    from bit_experiments import causal_fettuccine_whisper as cw
    from bit_experiments import fettuccine_data as fd
    from diag_sirloin_v3 import flush, vector_encode
    from eval_ood_rerank_ilme_mbr import valid_hidden

    resources = Path(__file__).resolve().parents[1] / "Resources/Conversation"
    pack = json.loads((resources / "conversation_pack.json").read_text())
    if (pack["split"] != "val" or pack["participant"] != "T15" or pack["channels"] != 512
            or pack["dtype"] != "<f2" or pack["val_index_sha256"] != manifest["val_index_sha256"]):
        raise ValueError("Expected the matching T15 validation conversation pack")
    clips = {c["id"]: c for c in pack["clips"] if c["kind"] == "speech"}
    checkpoint, digest = fd.load_checkpoint(args.checkpoint / "FINAL_EMA.pt")
    if digest != manifest["checkpoint_sha256"]:
        raise ValueError("Expected the source checkpoint of the packed model")
    model, tokenizer = cw.load_causal_model(args.checkpoint)
    cw.restore(model, checkpoint["model"])
    del checkpoint
    model.configure("zero_shot", adapt_augment="off")
    model.cpu().eval()
    if list(tokenizer.prefix_tokens) != prompt:
        raise ValueError("Whisper prompts differ")

    def encode(x, day):
        enc = vector_encode(model, [x], [day], bidirectional=False)
        return ProjectedDecoder(model, valid_hidden(enc, 0))

    def packed(label):
        probe = ProjectedDecoder(model, torch.zeros(1, 1, manifest["d_model"]))
        bind_cross(probe, args.capture / (label + ".f16"), manifest)
        return probe

    silence = encode(torch.zeros(64, 512), min(manifest["day_affines"]["day_ids"]))
    packed_silence = packed("silence")
    index = {(case["id"], case["beam"]): case for case in cases}
    for trial in trials:
        label = f"val-{trial}"
        clip = clips[label]
        if clip["normalization"] != "released_t15" or clip["offset_bins"] < 0 or clip["bins"] <= 0:
            raise ValueError("Unexpected phone input")
        samples = np.fromfile(resources / "conversation_pack.bin", "<f2", count=512 * clip["bins"],
                              offset=1024 * clip["offset_bins"]).reshape(clip["bins"], 512)
        x = flush([torch.from_numpy(samples.astype("f4"))], model.neural_capacity)[0]
        speech, packed_speech = encode(x, clip["day"]), packed(label)
        for beam in (8, 16):
            ref = archive[trial][f"b{beam}"]
            paths = [c["tokens"] for c in ref]
            case = index[label, beam]
            for name, original, source, on_packed, end in (
                ("raw", [c["raw_logp"] for c in ref], speech, packed_speech, case["cachedRaw"]),
                ("bg", [background[json.dumps(path)] for path in paths], silence, packed_silence, case["cachedBG"]),
            ):
                fp = np.asarray(source.sequence_scores(paths, prompt))
                mixed = np.asarray(on_packed.sequence_scores(paths, prompt))
                errors["fp_replay_" + name].extend(fp - original)
                errors["source_delta_" + name].extend(mixed - fp)
                errors["decoder_delta_" + name].extend(end - mixed)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--val-only", action="store_true", required=True)
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--model", type=Path, default=Path(".inputs/CausalV2d"))
    p.add_argument("--matched", action="store_true", help="Require --export-kv from the Mac runner")
    p.add_argument("--checkpoint", type=Path, help="Also separate packing effects with the original soup3 run")
    p.add_argument("--trace", action="store_true", help="Require --export-logits from the Mac runner")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    data = pinned(args.cache / "soup3_nbest_b16_val.json", NBEST)
    background = pinned(args.cache / "soup3_bg_logp.json", BACKGROUND)
    capture = json.loads((args.capture / "turn_validation.json").read_text())
    m = json.loads((args.model / "bundle_manifest.json").read_text())
    if (m["split"] != "val" or capture["split"] != "val" or capture["source"] != NBEST
            or data["checkpoint_sha256"] != m["checkpoint_sha256"] or m["metal"]["weight_sha256"] != PACK):
        raise ValueError("Expected T15 validation soup3 W8/Q8 and the matching cache")
    meta = pinned(args.model / "tokenizer_meta.json", m["metal"]["sidecar_sha256"]["tokenizer_meta.json"])
    prompt = meta["prefix_tokens"]
    all_cued = capture.get("allCued", False)
    if all_cued and (args.trace or args.matched):
        raise ValueError("Use the six-trial capture for logit traces and exported cross KV")
    if args.checkpoint and not args.matched:
        raise ValueError("Use --checkpoint with --matched on the six-trial capture")
    probe = projected(meta, decoder(args.model, m, meta) if args.matched else None)
    cache_rows = {r["trial"]: r for r in data["rows"]}
    errors, output, live = defaultdict(list), {}, {}
    overlap = paths = top1 = 0
    live_widths = set()
    live_endpoint = None

    def verify(case, prefix=""):
        label = case["id"]
        key = f"{label}-b{case['beam']}"
        if len(case["forced"]) != case["beam"]:
            raise ValueError("Missing teacher-forced acoustic control")
        maximum = {}

        def compare(name, actual, expected):
            delta = np.subtract(actual, expected)
            errors[prefix + name].extend(delta)
            maximum[name] = float(np.abs(delta).max())

        compare("metal_search_vs_tf", case["raw"], case["forced"])
        if args.matched:
            bind_cross(probe, args.capture / (label + ".f16"), m)
            forced = probe.sequence_scores(case["tokens"], prompt)
            bind_cross(probe, args.capture / "silence.f16", m)
            silence = probe.sequence_scores(case["tokens"], prompt)
            for name, actual, expected in (("matched_forced", case["forced"], forced),
                                           ("matched_search", case["raw"], forced),
                                           ("matched_bg", case["bg"], silence)):
                compare(name, actual, expected)
        if args.trace:
            neural, silence = trace(probe, prompt, args.capture / key, case, m["vocab_size"])
            compare("trace_search", case["raw"], neural)
            compare("trace_bg", case["bg"], silence)
        return maximum

    for case in capture["cases"]:
        label, beam = case["id"], case["beam"]
        if (beam not in (8, 16) or len({tuple(ids) for ids in case["tokens"]}) != beam
                or any(len(case[k]) != beam for k in ("tokens", "texts", "raw", "bg"))):
            raise ValueError("Expected a complete, distinct finished beam")
        if label.startswith("live-1-val-231-") and case.get("forced") is not None:
            frame = int(label.split("-")[-1])
            if (all_cued or beam in live_widths or not 0 < frame <= 1947 + 500 or frame % 16
                    or live_endpoint not in (None, frame)):
                raise ValueError("Unexpected or duplicate live control")
            live_endpoint = frame
            live_widths.add(beam)
            for i, text in enumerate(case["texts"]):
                if text.endswith(("also depletion", "ozone depletion")):
                    print(f"{label}-b{beam} rank {i + 1} · raw {case['raw'][i]:.6f} · BG {case['bg'][i]:.6f} · {text}")
            live[f"{label}-b{beam}"] = dict(max_abs=verify(case, "live_"))
        if not label.startswith("val-"):
            continue
        trial = int(label[4:])
        if not 0 <= trial < 713 or f"{label}-b{beam}" in output:
            raise ValueError("Invalid or duplicate validation trial")
        ref = cache_rows[trial][f"b{beam}"]
        if (case["archiveTokens"] != [x["tokens"] for x in ref]
                or any(len(case[k]) != beam for k in ("cachedRaw", "cachedBG", "forced"))):
            raise ValueError("Mismatched validation paths")
        token_index = {tuple(x["tokens"]): i for i, x in enumerate(ref)}
        raw = np.asarray([x["raw_logp"] for x in ref])
        bg = np.asarray([background[json.dumps(x["tokens"])] for x in ref])
        hits = [(i, token_index[tuple(path)]) for i, path in enumerate(case["tokens"]) if tuple(path) in token_index]
        overlap += len(hits)
        paths += beam
        top1 += (0, 0) in hits
        errors["archive_raw"].extend([case["raw"][i] - raw[j] for i, j in hits])
        errors["archive_bg"].extend([case["bg"][i] - bg[j] for i, j in hits])
        errors["archive_forced"].extend(case["cachedRaw"] - raw)
        errors["archive_all_bg"].extend(case["cachedBG"] - bg)
        key = f"{label}-b{beam}"
        output[key] = dict(overlap=len(hits), first_matches=(0, 0) in hits, max_abs=verify(case))
        if trial == 231:
            for i, j in hits:
                if j < 2:
                    print(f"{key} archived rank {j + 1} → {i + 1} · raw {raw[j]:.6f} / {case['raw'][i]:.6f} · "
                          f"BG {bg[j]:.6f} / {case['bg'][i]:.6f} · {case['texts'][i]}")
    trials = range(713) if all_cued else [231, 9, 430, 303, 94, 712]
    expected = {f"val-{t}-b{width}" for t in trials for width in (8, 16)}
    if (output.keys() != expected or paths != 24 * len(trials)
            or not all_cued and live_widths != {8, 16}):
        raise AssertionError("Expected both widths on the entire requested validation subset")
    if args.checkpoint:
        precision_controls(args, m, prompt, cache_rows, background, capture["cases"], trials, errors)
    stats = {name: describe(values) for name, values in errors.items()}
    print(f"FP checkpoint vs packed Metal · matching paths {overlap}/{paths}, matching first {top1}/{len(output)}")
    for name, a in stats.items():
        print(f"{name:20} {a['count']:4} · absolute mean/median/p95/max "
              f"{a['mean']:.7f}/{a['median']:.7f}/{a['p95']:.7f}/{a['max']:.7f}")
    if args.out:
        args.out.write_text(json.dumps(dict(cases=output, live=live, stats=stats), indent=2, allow_nan=False) + "\n")
    if max(v["max"] for k, v in stats.items() if k.endswith("metal_search_vs_tf")) > 1e-3:
        raise AssertionError("Metal beam and independent teacher disagree by over 0.001 nats")
    for kind, metrics, limit in (("trace", ("search", "bg"), 1e-4),
                                 ("matched", ("forced", "search", "bg"), 2e-4)):
        if not getattr(args, kind):
            continue
        for prefix, count in (("", paths), ("live_", 24)):
            for metric in metrics:
                key = f"{prefix}{kind}_{metric}"
                if stats[key]["count"] != count or stats[key]["max"] > limit:
                    raise AssertionError(f"{key} needs all {count} paths within {limit:g} nats per sequence")


if __name__ == "__main__":
    main()
