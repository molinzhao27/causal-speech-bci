#!/usr/bin/env python
"""Score Stage-2 checkpoints or saved CSVs on the same T15 perturbation grid.

--pred-csv and --compare-csv accept paths with {pert} expanded literally,
e.g. 'results/experiment/decodes/{pert}_greedy.csv'. A single fixed CSV scores
one level. The CLI checks trial IDs and references against the selected split.
"""
from __future__ import annotations

import argparse
import gc
import importlib
from functools import lru_cache
from pathlib import Path

from stage2_eval_common import (Checkpoint, Predictions, add_common, check_csv_split, read_cache,
                                validate_common, verified_csv, write_json, write_predictions)
from bit_experiments import confabulation_metrics as cm
from bit_experiments.textmetrics import normalize


def aero_nll(args):
    import torch
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    from bit_experiments.diffusion_llm import aero_language_model
    from nbest_decode import resolve_device

    path = args.hf_root / "Aero-1-Audio"
    device = resolve_device(args.device)
    cfg, weights = aero_language_model(path)
    lm = Qwen2ForCausalLM.from_pretrained(None, config=Qwen2Config(**cfg), state_dict=weights,
                                          torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
    lm.to(device).requires_grad_(False).eval()
    tok = AutoTokenizer.from_pretrained(path)
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id

    @torch.inference_mode()
    def nll(text):
        # BOS context scores the first lexical token; EOS is a scored target even for silence.
        ids = torch.tensor([[bos, *tok.encode(text, add_special_tokens=False), tok.eos_token_id]], device=device)
        logits = lm(input_ids=ids[:, :-1], use_cache=False).logits[0].float()
        return torch.nn.functional.cross_entropy(logits, ids[0, 1:]).item()
    return nll


def collect(args, run, checkpoint, template, levels, refs, rows, dest):
    model = Checkpoint(args, run, checkpoint) if run else None
    result = {}
    for level in levels:
        if template:
            pred = verified_csv(Path(template.format(pert=level)), args.split, refs, args.limit)
        else:
            hyps = [model.greedy(r, cm.perturb(r["spikes"], level, args.seed, i), args.max_tokens)
                    for i, r in enumerate(rows)]
            pred = Predictions(tuple(range(len(refs))), tuple(refs), tuple(hyps))
        write_predictions(dest / "decodes" / f"{level}_greedy.csv", pred, args.split)
        result[level] = pred
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_common(p)
    a = p.add_mutually_exclusive_group(required=True)
    a.add_argument("--run")
    a.add_argument("--pred-csv")
    p.add_argument("--checkpoint", type=Path, help="weights directory for --run (default BEST)")
    b = p.add_mutually_exclusive_group()
    b.add_argument("--compare-run")
    b.add_argument("--compare-csv")
    p.add_argument("--compare-checkpoint", type=Path, help="weights directory for --compare-run (default BEST)")
    p.add_argument("--perturbations", default="clean", help="comma-separated clean, noise:SD, rot4x:DEG, chdrop:FRAC")
    p.add_argument("--nll-scorer", help="module:function mapping normalized text to mean token NLL (default frozen Aero)")
    p.add_argument("--delta", type=float, default=0., help="NLL tolerance, nats/token")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-boot", type=int, default=10_000)
    args = p.parse_args(argv)
    validate_common(p, args)
    if (args.checkpoint and not args.run) or (args.compare_checkpoint and not args.compare_run):
        p.error("checkpoint overrides require the corresponding run")
    levels = [s.strip() for s in args.perturbations.split(",")]
    if len(set(levels)) != len(levels) or args.seed < 0 or args.n_boot < 1 or not 0 <= args.delta < float("inf"):
        p.error("need unique perturbations, nonnegative seed/delta and positive n-boot")
    for level in levels:
        cm.parse_perturbation(level)
    inputs = set()
    outputs = set()
    for template, dest in ((args.pred_csv, args.out), (args.compare_csv, args.out / "comparison")):
        for level in levels:
            outputs.add((dest / "decodes" / f"{level}_greedy.csv").resolve())
            if template:
                if len(levels) > 1 and "{pert}" not in template:
                    p.error("multi-level CSV inputs need a {pert} filename template")
                path = Path(template.format(pert=level))
                check_csv_split(path, args.split)
                inputs.add(path.resolve())
    if inputs & outputs:
        p.error("output would overwrite an input CSV")
    refs, rows, train = read_cache(args, spikes=bool(args.run or args.compare_run), training=True)
    arms = {"a": collect(args, args.run, args.checkpoint, args.pred_csv, levels, refs, rows, args.out)}
    gc.collect()
    if args.compare_run or args.compare_csv:
        arms["b"] = collect(args, args.compare_run, args.compare_checkpoint, args.compare_csv, levels, refs, rows,
                            args.out / "comparison")
    cohort = arms["a"][levels[0]].trial_ids
    if any(pred.trial_ids != cohort for arm in arms.values() for pred in arm.values()):
        raise ValueError("all perturbations and comparison arms must contain the same trial IDs")
    del rows
    gc.collect()  # scorer and decoder weights need not co-reside on the GPU
    if args.nll_scorer:
        module, name = args.nll_scorer.split(":")
        nll = getattr(importlib.import_module(module), name)
    else:
        nll = aero_nll(args)
    nll = lru_cache(maxsize=None)(nll)
    phones = cm.bit_g2p()
    sentences = {normalize(s) for s in train}
    vocab = {w for s in sentences for w in s.split()}
    summary = dict(split=args.split, nll_scorer=args.nll_scorer or "Aero-1-Audio/BOS-to-EOS-mean-token-NLL",
                   g2p="g2p_en" if phones else None, delta=args.delta, seed=args.seed, n_boot=args.n_boot,
                   bootstrap_direction="b_minus_a", source_a=args.run or args.pred_csv,
                   source_b=args.compare_run or args.compare_csv,
                   checkpoint_a=str(args.checkpoint or "BEST") if args.run else None,
                   checkpoint_b=str(args.compare_checkpoint or "BEST") if args.compare_run else None,
                   train_reference="complete T15 cache train/sentence", dtype=args.dtype, max_tokens=args.max_tokens,
                   rot4x_angle="global Frobenius norm of principal log, degrees", levels={})
    for level in levels:
        entry = summary["levels"][level] = {}
        trials = {}
        for arm, arm_levels in arms.items():
            pred = arm_levels[level]
            trials[arm] = [cm.score_trial(i, r, h, sentences, vocab, nll, phones, args.delta)
                           for i, r, h in zip(pred.trial_ids, pred.refs, pred.hyps, strict=True)]
            entry[arm] = cm.summarize_trials(trials[arm])
            write_json(args.out / "trials" / f"{level}_{arm}.json", trials[arm])
        if "b" in trials:
            entry["paired_bootstrap"] = cm.paired_bootstrap(trials["a"], trials["b"], args.n_boot, args.seed)
            by_tertile = entry["paired_bootstrap_by_tertile"] = {}
            for name in ("low", "mid", "high"):
                a, b = ([r for r in trials[arm] if r["ref_surprisal_tertile"] == name] for arm in ("a", "b"))
                by_tertile[name] = cm.paired_bootstrap(a, b, args.n_boot, args.seed) if a else None
    write_json(args.out / "summary.json", summary)


if __name__ == "__main__":
    main()
