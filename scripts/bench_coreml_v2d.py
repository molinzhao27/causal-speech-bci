#!/usr/bin/env python3
"""Benchmark a v2d export on this Mac and compare it with the matching FP32 checkpoint.

Example (submit production runs through the Mac GPU queue):
  python scripts/bench_coreml_v2d.py --bundle EXPORT --checkpoint-dir CKPT \\
      --data data/processed/t15_b2t25_cache.h5 --val-only --wer-trials 0 --out REPORT_DIR

For a standalone pair, supply --encoder and --decoder. A bare v2d pair can
reconstruct sink states and daily affines from --checkpoint-dir. The report
marks that export provenance unverified. Original sidecars can be supplied
with --bundle. Sizes and plans also work with other ML Programs.
"""
from __future__ import annotations

import argparse
import json
from copy import deepcopy
import platform
import sys
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from transformers.modeling_outputs import BaseModelOutput

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from bit_experiments import causal_fettuccine_whisper as cw, coreml_ane_profiler as prof, fettuccine_data as fd
import eval_causal_streaming as streaming

POLICY = "confla3_075_hyst015"
SIDECARS = ("bundle_manifest.json", "day_affines.bin", "sink_states.npz", "tokenizer_meta.json")
STAGES = ("sizes", "plans", "parity", "latency", "wer")


def read_reference(directory):
    info = fd.read_run_info(directory)
    model, tok = cw.load_causal_model(directory)
    ckpt, sha = fd.load_checkpoint(directory / "BEST.pt")
    if ckpt["config"] != info["config"] or ckpt["manifest"] != info["manifest"]:
        raise ValueError("BEST.pt and run.json differ in config or manifest")
    if bool(ckpt.get("is_architecture_stub")) != bool(info.get("is_architecture_stub")):
        raise ValueError("Architecture stub marker differs between BEST.pt and run.json")
    if model.unet_causal_mode not in cw.FRAME_CAUSAL_MODES or (model.lookahead_bins, model.chunk_bins) != (0, 16):
        raise ValueError("Expected a zero-lookahead frame-causal 16-bin v2d/v3 architecture")
    cw.restore(model, ckpt["model"])
    model.configure("zero_shot", "off")
    return model.float().eval().requires_grad_(False), tok, info, sha


class BeamCache:
    """Parent selection for the next Core ML state update, including duplicated parents."""
    def __init__(self, position):
        self.position = position
        self.parents = None

    def reorder_cache(self, parents):
        self.parents = parents.tolist()


class RuntimeDecoder:
    """Use repository greedy/beam search unchanged. Core ML supplies every raw logit."""
    streaming_greedy = cw.CausalFettuccineWhisper.streaming_greedy
    streaming_beam = cw.CausalFettuccineWhisper.streaming_beam
    _no_speech_from_logits = cw.CausalFettuccineWhisper._no_speech_from_logits

    def __init__(self, runtime, reference):
        self.runtime = runtime
        self.wait_token_id = reference.wait_token_id
        self.stop_mode = reference.stop_mode
        self.config = reference.whisper.config
        self.generation_config = reference.whisper.generation_config
        self.model = SimpleNamespace(decoder=None)
        self.whisper = self
        self.beams = 1

    def _inject_encoder_attention_mask(self, mask):
        # The runtime tracks the occupied cross-attention slots.
        return nullcontext()

    def prefill(self, ids):
        return self._logits(self.runtime.prefill(ids), 1)

    def _logits(self, values, n):
        result = torch.from_numpy(np.asarray(values).astype(np.float32)).reshape(n, -1)
        if result.shape[-1] != self.config.vocab_size or not torch.isfinite(result).all():
            raise ValueError("Decoder returned an invalid logit tensor")
        return result

    def __call__(self, encoder_outputs, decoder_input_ids, past_key_values=None, use_cache=True):
        ids = decoder_input_ids.tolist()
        cache = past_key_values
        if cache is None:
            if len(ids) != 1:
                raise ValueError("Prefill requires a single shared prefix")
            logits = self.prefill(ids[0])
            cache = BeamCache(len(ids[0]))
        else:
            if any(len(row) != 1 for row in ids):
                raise ValueError("Incremental decode requires one token per beam")
            tokens = [row[0] for row in ids]
            if self.beams == 3:
                # The exported function always has three slots, even when the
                # shortlist shrinks. Duplicated filler slots cannot enter search.
                parents = cache.parents
                if parents is None or len(parents) != len(tokens) or len(tokens) > 3:
                    raise ValueError("Missing beam ancestry")
                pad = 3 - len(tokens)
                values = self.runtime.decode_step_b3(tokens + tokens[-1:]*pad,
                                                      parents + parents[-1:]*pad, cache.position)
                logits = self._logits(values, 3)[:len(tokens)]
            else:
                logits = self._logits(self.runtime.decode_step_b1(tokens[0], cache.position), 1)
            cache.position += 1
        return SimpleNamespace(logits=logits[:, None], past_key_values=cache)

    def score_tails_from_encoder(self, encoded, rows, prompt, committed, tails, stops):
        scores = []
        for prefix, tail, stop in zip(committed, tails, stops, strict=True):
            ids = list(prompt) + list(prefix)
            logits = self.prefill(ids)[0]
            probs = []
            for pos, target in enumerate([*tail, stop], start=len(ids)):
                probs.append(logits.log_softmax(-1)[target].item())
                if pos < len(ids) + len(tail):
                    logits = self._logits(self.runtime.decode_step_b1(target, pos), 1)[0]
            scores.append(sum(probs)/len(probs))
        return scores


class Replay:
    """Both backends use the same policy, token limits, final flush and revision window."""

    def __init__(self, model, tok, manifest, flush_bins, max_tokens, runtime=None):
        self.model, self.tok, self.runtime = model, tok, runtime
        self.prompt = list(tok.prefix_tokens)
        self.chunk = model.chunk_bins
        self.capacity = model.neural_capacity
        self.pass2_cap = min(manifest["pass2_max_bins"], 1500)
        self.prefill_len = manifest["prefill_len"]
        self.max_tokens = max_tokens
        self.flush_bins = flush_bins
        self.decoder = (RuntimeDecoder(runtime, model) if runtime else model)
        self.revision_fallbacks = 0

    def reset(self, day):
        self.day = int(day)
        if self.runtime:
            self.runtime.reset(self.day)
            # The decoder's cross-KV lives in Core ML state. Search uses this
            # batch-one CPU tensor only to determine the batch size and device.
            self.encoded = BaseModelOutput(last_hidden_state=torch.empty(1, 1, 1))
        else:
            self.state = self.model.init_incremental_state(day_id=self.day)
            self.hidden = [self.state.sink_hidden]

    def append(self, x):
        if self.runtime:
            return self.runtime.causal_step(x)
        raw = torch.from_numpy(x).float()[None]
        hidden, logits, self.state = self.model.encode_chunk_incremental(raw, self.state, final=len(x)<self.chunk)
        self.hidden.append(hidden)
        self.encoded = BaseModelOutput(last_hidden_state=torch.cat(self.hidden, dim=1))
        return dict(encoder_hidden=hidden.numpy(), ctc_blank_prob=logits.softmax(-1)[:, :, 0].numpy())

    def search(self, committed, beam, final):
        args = self.encoded, self.prompt, [committed], self.max_tokens
        if self.runtime:
            self.decoder.beams = beam
        if beam == 1:
            return self.decoder.streaming_greedy(*args, allow_empty_start=True, allow_wait=not final)
        return self.decoder.streaming_beam(*args, max_total_tokens=self.max_tokens, beam_size=3,
                                           length_penalty=.2, allow_wait=not final)

    def update(self, policy, end, final, beam):
        result = self.search(policy.committed_ids, beam, final)
        ids = result.tokens[0]
        previous = candidate = None
        if policy.needs_hysteresis_check(self.tok, ids, final):
            tails = policy.hysteresis_tails(ids)
            cap = self.model.whisper.config.max_target_positions-len(self.prompt)-len(policy.committed_ids)
            if cap > 0:
                previous, candidate = self.decoder.score_tails_from_encoder(
                    self.encoded, [0, 0], self.prompt, [policy.committed_ids]*2,
                    [t[:cap] for t in tails], [self.model.wait_token_id]*2)
        policy.step(self.tok, ids, result.logprobs[0], end*20, final, ended=result.ended[0],
                    score_prev=previous, score_cand=candidate, no_speech_prob=result.no_speech_probs[0])

    def revise(self, x):
        if self.runtime:
            self.runtime.pass2_bidir(x)
        else:
            self.encoded = self.model.encode([torch.from_numpy(x).float()], bidirectional=True, day_ids=[self.day])
        return self.search([], 1, True).tokens[0]

    def transcript(self, x, day, mode):
        self.reset(day)
        if mode == "pass2":
            if len(x) <= self.pass2_cap:
                return self.tok.decode(self.revise(x), skip_special_tokens=True)
            # A complete cued turn above the revision limit retains the live text.
            self.revision_fallbacks += 1
        beam = 3 if mode == "beam3" else 1
        policy = streaming.make_policies([POLICY])[POLICY]
        cursor = 0
        for start in range(0, len(x), self.chunk):
            end = min(start+self.chunk, len(x))
            final = end == len(x)
            cap = self.capacity if final else self.capacity // self.chunk * self.chunk
            observed = min(end, cap)
            segment = x[cursor:observed]
            cursor = observed
            if final and cursor < cap:
                segment = np.pad(segment, ((0, min(self.flush_bins, cap-cursor)), (0, 0)))
            for i in range(0, len(segment), self.chunk):
                self.append(segment[i:i+self.chunk])
            self.update(policy, end, final, beam)
        return self.tok.decode(list(policy.display_ids), skip_special_tokens=True)


def parity_checks(pt, ml, x, day, *, causality_atol=0.):
    # Nonaligned cuts expose one-frame leakage inside a 16-frame arrival.
    n = min(len(x), 192)
    cuts = [c for c in (1, 15, 16, 31, 48, 95, 96, 159, 160) if c<n]
    chunk = pt.chunk

    def neural_outputs(raw):
        ml.reset(day)
        sequence = defaultdict(list)
        for i in range(0, len(raw), chunk):
            y = ml.append(raw[i:i+chunk])
            for name in ("encoder_hidden", "ctc_blank_prob"):
                sequence[name].append(np.asarray(y[name])[0])
            for name in ("chunk_cross_k", "chunk_cross_v"):
                sequence[name].append(np.moveaxis(y[name], 2, 0))
        return {key: np.concatenate(rows) for key, rows in sequence.items()}

    try:
        causal = prof.verify_causality_l0(neural_outputs, x[:n], cuts, atol=causality_atol)
    except prof.CausalityViolation as failure:
        causal = failure.report
    ml.reset(day)
    values = []
    for i in range(0, n, chunk):
        values.append(ml.append(x[i:min(i+chunk, n)])["encoder_hidden"])
    raw = torch.from_numpy(x[:n]).float()
    prefix = pt.model.encode([raw], day_ids=[day])
    sink = pt.model.prefix_sink_bins
    ref = {"causal_hidden": prefix.last_hidden_state[:, sink:].numpy()}
    cand = {"causal_hidden": np.concatenate(values, axis=1)}
    prompt = pt.prompt
    ids = torch.tensor([prompt])
    ref["causal_prefill_logits"] = pt.model.whisper(encoder_outputs=prefix, decoder_input_ids=ids).logits[:, -1].numpy()
    cand["causal_prefill_logits"] = ml.decoder.prefill(prompt).numpy()
    token = int(ref["causal_prefill_logits"][0, :pt.model.whisper.config.eos_token_id].argmax())
    positions = torch.tensor([[*prompt, token]])
    ref["causal_step_b1_logits"] = pt.model.whisper(encoder_outputs=prefix, decoder_input_ids=positions).logits[:, -1].numpy()
    cand["causal_step_b1_logits"] = ml.decoder._logits(ml.runtime.decode_step_b1(token, len(prompt)), 1).numpy()
    ml.decoder.prefill(prompt)
    choices = np.argsort(ref["causal_prefill_logits"][0])[-3:].tolist()
    choices += choices[-1:] * (3-len(choices))
    parent = [0, 0, 0]
    candidate = ml.runtime.decode_step_b3(choices, parent, len(prompt))
    refs = [pt.model.whisper(encoder_outputs=prefix, decoder_input_ids=torch.tensor([[*prompt, t]])).logits[:, -1] for t in choices]
    ref["causal_step_b3_logits"] = torch.cat(refs).numpy()
    cand["causal_step_b3_logits"] = ml.decoder._logits(candidate, 3).numpy()
    ml.reset(day)
    revision_x = x[:ml.pass2_cap]
    revised = ml.runtime.pass2_bidir(revision_x)
    enc = pt.model.encode([torch.from_numpy(revision_x).float()], day_ids=[day], bidirectional=True)
    ref["pass2_hidden"] = enc.last_hidden_state.numpy()
    cand["pass2_hidden"] = revised["encoder_hidden"]
    ref["pass2_prefill_logits"] = pt.model.whisper(encoder_outputs=enc, decoder_input_ids=ids).logits[:, -1].numpy()
    cand["pass2_prefill_logits"] = ml.decoder.prefill(prompt).numpy()
    return dict(causality=causal, numerical=prof.verify_pytorch_parity(ref, cand))


def latency_checks(ml, x, day, warmup, iters):
    # Real midpoint arrival and real model-generated prefix. Every sample sees
    # exactly the same stream history, tokens, beam parents and state cursor.
    chunk = ml.chunk
    start = min((len(x)//2)//chunk*chunk, (min(len(x), ml.capacity)-chunk)//chunk*chunk)
    if start < 0:
        raise ValueError("Latency trial needs a full chunk")
    signal = x[start:start+chunk]
    ml.reset(day)
    prefix_policy = streaming.make_policies([POLICY])[POLICY]
    for offset in range(0, start, chunk):
        ml.append(x[offset:offset+chunk])
        ml.update(prefix_policy, offset+chunk, False, 1)
    prompt = (ml.prompt + list(prefix_policy.committed_ids))[:ml.prefill_len]
    ml.append(signal)
    tokens = ml.search([], 1, False).tokens[0]
    candidate = tokens[0] if tokens else ml.prompt[0]
    policy = None

    def before_chunk():
        nonlocal policy
        ml.reset(day)
        for offset in range(0, start, chunk):
            ml.append(x[offset:offset+chunk])
        policy = deepcopy(prefix_policy)

    def full_chunk():
        ml.append(signal)
        ml.update(policy, start+chunk, False, 1)

    def before_step():
        ml.decoder.prefill(prompt)

    def bench(fn, prepare=None):
        return prof.benchmark_latency(fn, warmup, iters, prepare=prepare)

    enc = bench(lambda: ml.runtime.causal_step(signal, ingest=False), before_chunk)
    full = bench(full_chunk, before_chunk)
    before_chunk()
    ml.append(signal)
    prefill = bench(lambda: ml.decoder.prefill(prompt))
    b1 = bench(lambda: ml.runtime.decode_step_b1(candidate, len(prompt)), before_step)
    b3 = bench(lambda: ml.runtime.decode_step_b3([candidate]*3, [0]*3, len(prompt)), before_step)
    decode = bench(lambda: ml.search(prompt[len(ml.prompt):], 1, False))
    revision = x[:ml.pass2_cap]
    p2 = bench(lambda: ml.revise(revision), lambda: ml.reset(day))
    return dict(chunk_start_bin=start, chunk_bins=chunk, prefill_tokens=len(prompt), pass2_bins=len(revision),
                causal_step=enc, prefill=prefill, decode_step_b1=b1, decode_step_b3=b3,
                decoder_chunk=decode, full_chunk=full, pass2_turn=p2)


def function_entries(path):
    """Read declared public inputs/outputs/states without loading or compiling the model."""
    import coremltools as ct

    spec = ct.utils.load_spec(str(path))
    entries = spec.description.functions
    descriptions = {fn.name: fn for fn in entries} if entries else {"main": spec.description}

    def features(items):
        return {f.name: dict(shape=list(f.type.multiArrayType.shape)) for f in items}

    return {name: dict(package=path.name, function_name=name, inputs=features(d.input),
                       outputs=features(d.output), states={f.name: dict(shape=list(f.type.stateType.arrayType.shape))
                                                         for f in d.state})
            for name, d in descriptions.items()}


def reconstruct_manifest(directory, model, functions):
    """Materialize missing sidecars in the temporary view of an explicitly supplied package pair."""
    from bit_experiments.coreml_ane_v2d import day_affine, position_tables

    missing = set(prof.FUNCTIONS)-functions.keys()
    if missing:
        raise ValueError(f"Standalone inference needs the v2d functions: {sorted(missing)}")
    causal = functions["causal_step"]
    encoder_input = causal["inputs"]["chunk_spikes"]["shape"]
    bc = len(encoder_input) == 4
    variant = "ane_bc1s" if bc else ("stateful_rank3" if causal["states"] else "baseline_rank3")
    length = causal["inputs"]["attn_mask"]["shape"][-1]
    if length != model.max_source_positions:
        raise ValueError("Standalone encoder context differs from checkpoint")
    cfg = model.whisper.config
    heads = cfg.decoder_attention_heads
    state = model.init_incremental_state(max_neural_bins=model.chunk_bins)
    sinks = {"enc_k_cache": state.enc_k_cache[:, :, :model.prefix_sink_bins],
             "enc_v_cache": state.enc_v_cache[:, :, :model.prefix_sink_bins]}
    for axis in ("k", "v"):
        blocks = []
        for layer in model.whisper.model.decoder.layers:
            proj = getattr(layer.encoder_attn, axis+"_proj")(state.sink_hidden)
            blocks.append(proj.reshape(1, model.prefix_sink_bins, heads, -1).transpose(1, 2))
        sinks["cross_"+axis+"_cache"] = torch.cat(blocks)
    fifo = "chunk_pos_embed" in causal["inputs"]
    tables = position_tables(model) if fifo else {}
    np.savez(directory/"sink_states.npz", **tables, **{k: t.numpy().astype(np.float16) for k, t in sinks.items()})
    days = list(model.day_input.day_ids)
    with (directory/"day_affines.bin").open("wb") as stream:
        for day in days:
            for t in day_affine(model, day):
                t.numpy().astype("<f2").tofile(stream)
    p2_shape = functions["pass2_bidir"]["inputs"]["valid_mask"]["shape"]
    decoder = functions["prefill"]
    cache_size = (decoder["states"] or decoder["inputs"])["self_k_cache"]["shape"]
    return dict(schema_version=2 if fifo else 1, split="val", arch_variant=variant, functions=functions,
                max_source_positions=length, prefix_sink_bins=model.prefix_sink_bins,
                in_channels=model.in_channels, pass2_max_bins=p2_shape[-1],
                cache_size=cache_size[2], vocab_size=cfg.vocab_size, d_model=cfg.d_model,
                prefill_len=functions["prefill"]["inputs"]["tokens"]["shape"][-1],
                day_affines=dict(day_ids=days), quant="unspecified", attn_impl="unspecified")


@contextmanager
def bundle_view(args, model):
    """A standalone pair can be inspected in place or replayed through a private temporary view."""
    from bit_experiments.coreml_ane_v2d import ENCODER, DECODER

    if bool(args.encoder) != bool(args.decoder) or not (args.bundle or args.encoder):
        raise ValueError("Supply a bundle or both standalone package paths")
    root = args.bundle or args.encoder.parent
    info_path = root / "bundle_manifest.json"
    declared = json.loads(info_path.read_text()) if info_path.exists() else None
    if args.encoder is None:
        if declared is None:
            raise ValueError(f"Missing bundle manifest in {root}")
        files = list(dict.fromkeys(root / fn["package"] for fn in declared["functions"].values()))
        yield root, declared, files, True
        return
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        entries = {}
        for path, canonical in ((args.encoder, ENCODER), (args.decoder, DECODER)):
            (stage/canonical).symlink_to(path.resolve(strict=True), target_is_directory=True)
            for fn, entry in function_entries(path).items():
                # Distinguish unrelated unifunction encoder and decoder "main" entries.
                key = (Path(canonical).stem if fn == "main" else fn)
                if key in entries:
                    raise ValueError(f"Duplicate logical function {key}")
                entries[key] = dict(entry, package=canonical)
        if declared is not None:
            for name in SIDECARS:
                if (root/name).is_file():
                    (stage/name).symlink_to((root/name).resolve())
            # Only an exact package path match establishes original export provenance.
            verified = all((root/p).exists() and (stage/p).samefile(root/p) for p in (ENCODER, DECODER))
            manifest = declared
        elif model is None:
            manifest, verified = dict(functions=entries), False
        else:
            manifest, verified = reconstruct_manifest(stage, model, entries), False
            (stage/"bundle_manifest.json").write_text(json.dumps(manifest))
        yield stage, manifest, [args.encoder, args.decoder], verified


def plan_reports(bundle, manifest, units):
    packages = defaultdict(dict)
    for logical, spec in manifest["functions"].items():
        packages[spec["package"]][spec["function_name"]] = logical
    result = {unit: {} for unit in units}
    for package, names in packages.items():
        plans = prof.profile_compute_plans(bundle/package, units, names, record_errors=True)
        for unit, rows in plans.items():
            result[unit].update({names[k]: v for k, v in rows.items()})
    return result


def ledger_row(report):
    def fmt(value, precision=2):
        return "—" if value is None else f"{value:.{precision}f}"

    latency = report.get("latency", {})
    def timing(key, stat="p50_ms"):
        return fmt(latency.get(key, {}).get(stat))

    unit = report["compute_units"]
    plans = report.get("plans", {}).get(unit, {})
    ane = ", ".join(f"{key} {fmt(plans[key]['op_pct']['ANE'], 1)}/{fmt(plans[key]['ane_cost_pct'], 1)}%"
                    for key in ("causal_step", "decode_step_b1", "pass2_bidir") if "op_pct" in plans.get(key, {}))
    parity = report.get("parity", {})
    abs_max = max((v["max_abs_diff"] for v in parity.get("numerical", {}).values()), default=None)
    diff = parity.get("causality", {}).get("max_abs_diff")
    wer = report.get("wer", {})
    scores = ", ".join(f"{k} {v['coreml']['wer']*100:.2f}% ({v['delta_pp']:+.2f} pp)"
                       for k, v in wer.get("modes", {}).items())
    variant = " / ".join(str(report.get(k) or "?") for k in ("arch_variant", "attn_impl", "quant"))
    name = str(report.get("model") or "standalone pair")
    status = "architecture stub" if report.get("is_architecture_stub") else "measured"
    if not report["export_provenance_verified"]:
        status += ", unverified export provenance"
    if report.get("plan_errors"):
        status += f", {report['plan_errors']} unavailable plans"
    if report.get("failure"):
        status = f"failed {report['failure']['stage']}"
    if parity and not parity["causality"]["passed"]:
        status += ", causality FAILED"
    if wer:
        # Reports predating cohort_trials used only the 535-trial historical cohort.
        status += f", {wer['n_trials']}/{wer.get('cohort_trials', 535)} val"
    fields = [report["iteration"], name, variant, fmt(report.get("sizes", {}).get("combined_bundle_mb")),
              ane or "—", timing("causal_step")+"/"+timing("causal_step", "p95_ms"),
              timing("decode_step_b1")+"/"+timing("decode_step_b3"),
              timing("full_chunk")+"/"+timing("full_chunk", "p95_ms"), timing("pass2_turn"),
              fmt(abs_max, 5)+"/"+fmt(diff, 8), scores or "—", status]
    return "| " + " | ".join(str(val).replace("|", "\\|") for val in fields) + " |"


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--val-only", required=True, action="store_true")
    p.add_argument("--bundle", "--bundle-dir", type=Path)
    p.add_argument("--encoder", type=Path)
    p.add_argument("--decoder", type=Path)
    p.add_argument("--checkpoint-dir", "--checkpoint", type=Path)
    p.add_argument("--data", type=Path, default=ROOT/"data/processed/t15_b2t25_cache.h5")
    p.add_argument("--out", type=Path, required=True, help="Directory for report.json and ledger_row.md")
    p.add_argument("--iteration", default="local")
    p.add_argument("--compute-units", choices=("ALL", "CPU_AND_NE", "CPU_AND_GPU", "CPU_ONLY"), default="ALL")
    p.add_argument("--plan-units", default="ALL,CPU_AND_NE")
    p.add_argument("--stages", default=",".join(STAGES))
    p.add_argument("--modes", default="greedy,beam3,pass2")
    p.add_argument("--wer-trials", "--max-trials", type=int, default=1,
                   help="First N eligible validation trials, 0 = the full checkpoint cohort")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--causality-atol", type=float, choices=(0., 1e-6), default=0.,
                   help="Default exact. Optional 1e-6 tolerance for reduced-precision exports")
    p.add_argument("--max-tokens", type=int, default=48, help="Matches eval_causal_streaming")
    return p


@contextmanager
def write_report(report, directory):
    """Retain completed stages and the native Core ML error for an unsuccessful run."""
    directory.mkdir(exist_ok=True, parents=True)
    try:
        yield
    except Exception as exc:
        report["failure"] = dict(stage=report.get("stage"), error_type=type(exc).__name__, message=str(exc))
        raise
    finally:
        report.pop("stage", None)
        fd.write_json(directory/"report.json", report)
        (directory/"ledger_row.md").write_text(ledger_row(report)+"\n")


@torch.inference_mode()
def run(args):
    import coremltools as ct
    from bit_experiments.coreml_ane_v2d import CoreMLV2dRuntime

    stages, modes, units = ([v.strip() for v in value.split(",")] for value in
                            (args.stages, args.modes, args.plan_units))
    if (not args.val_only or set(stages)-set(STAGES) or set(modes)-{"greedy", "beam3", "pass2"}
            or set(units)-ct.ComputeUnit.__members__.keys() or args.wer_trials<0 or args.warmup<0
            or args.iters<1 or args.max_tokens<1):
        raise ValueError("Invalid benchmark stage, mode, units or measurement settings")
    replay = bool(set(stages) & {"latency", "parity", "wer"})
    if replay and args.checkpoint_dir is None:
        raise ValueError("--checkpoint-dir is required for replay")
    model, tok, info, digest = read_reference(args.checkpoint_dir) if replay else (None, None, {}, None)
    with bundle_view(args, model) as (directory, manifest, files, verified):
        if replay:
            if verified and (manifest.get("checkpoint_sha256") != digest
                             or manifest.get("val_index_sha256") != info["manifest"]["val_index_sha256"]
                             or manifest.get("is_architecture_stub") != bool(info.get("is_architecture_stub"))):
                raise ValueError("Bundle and PyTorch checkpoint provenance differ")
            missing = set(prof.FUNCTIONS)-manifest["functions"].keys()
            if missing or len(tok.prefix_tokens)+args.max_tokens>manifest["cache_size"]:
                raise ValueError(f"Incompatible functions or decoder cache size: {missing}")
        report = dict(schema_version=1, iteration=args.iteration, split="val", stages=stages,
                      model=info.get("settings", {}).get("hf_model"), checkpoint_sha256=digest,
                      is_architecture_stub=info.get("is_architecture_stub", manifest.get("is_architecture_stub")),
                      export_provenance_verified=verified and replay,
                      compute_units=args.compute_units, platform=platform.platform(),
                      torch_version=str(torch.__version__), coremltools_version=ct.__version__,
                      **{k: manifest.get(k) for k in ("arch_variant", "quant", "attn_impl")})
        with write_report(report, args.out):
            if "sizes" in stages:
                report["stage"] = "sizes"
                extras = [(directory/name).resolve() for name in SIDECARS if (directory/name).is_file()]
                report["sizes"] = prof.measure_package_sizes(files, sidecars=extras)
            if "plans" in stages:
                report["stage"] = "plans"
                report["plans"] = plan_reports(directory, manifest, units)
                report["plan_errors"] = sum("error" in row for rows in report["plans"].values() for row in rows.values())
            if replay:
                report["stage"] = "runtime_setup"
                with h5py.File(args.data, "r") as cache:
                    val, indices = prof.historical_validation(cache, info["manifest"], manifest)
                    i = indices[0]
                    raw, day = val.spikes(i).numpy(), int(val.days[i])
                flush_bins = round(info["settings"]["final_flush_pad_ms"]/20)
                report["replay"] = dict(policy=POLICY, beam3_length_penalty=.2, chunk_ms=320,
                                        max_tokens=args.max_tokens, final_flush_bins=flush_bins,
                                        sample_trial=i, sample_day=day, sample_bins=len(raw),
                                        pass2="greedy cued-turn revision; retain live greedy above the revision limit")
                runtime = CoreMLV2dRuntime(directory, compute_units=args.compute_units)
                pt = Replay(model, tok, manifest, flush_bins, args.max_tokens)
                ml = Replay(model, tok, manifest, flush_bins, args.max_tokens, runtime)
                if "parity" in stages:
                    report["stage"] = "parity"
                    report["parity"] = parity_checks(pt, ml, raw, day, causality_atol=args.causality_atol)
                if "latency" in stages:
                    report["stage"] = "latency"
                    report["latency"] = latency_checks(ml, raw, day, args.warmup, args.iters)
                if "wer" in stages:
                    report["stage"] = "wer"
                    results = prof.eval_t15_val_wer(args.data, info["manifest"], pt.transcript, ml.transcript,
                              modes=modes, max_trials=args.wer_trials, val_only=True,
                              is_architecture_stub=bool(info.get("is_architecture_stub")), bundle_manifest=manifest)
                    if pt.revision_fallbacks != ml.revision_fallbacks:
                        raise AssertionError("Revision eligibility differed between backends")
                    results.update(pass2_max_bins=ml.pass2_cap, pass2_fallbacks=ml.revision_fallbacks,
                                   full_gate_eligible=bool(verified and results["trained_full_cohort"]))
                    report["wer"] = results
    return report


if __name__ == "__main__":
    report = run(parser().parse_args())
    print(ledger_row(report))
    if not report.get("parity", {}).get("causality", {}).get("passed", True):
        sys.exit("Failed the zero-lookahead perturbation check. See report.json")
    if report.get("plan_errors"):
        sys.exit("Some compute plans were unavailable. See report.json")
