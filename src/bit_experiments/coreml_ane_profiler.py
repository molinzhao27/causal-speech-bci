"""Core ML placement estimates, timing and paired historical validation for v2d.

Bundle ABI, schema version 1 (JSON in bundle_manifest.json):
  functions: {logical_name: {package: relative .mlpackage path, function_name:
             Core ML function name ("main" for a standalone graph)}}
  checkpoint_sha256: SHA-256 of the exact BEST.pt used for export.
  is_architecture_stub: boolean. A stub can measure numerical drift but never
             qualifies for a trained-model WER gate.
  The exporter owns model dimensions, tensor shapes, quantization metadata and
  day-affine, sink-state and tokenizer sidecars. Paths resolve from the bundle.
  Logical names are causal_step, pass2_bidir, ingest_cross_chunk, prefill,
  decode_step_b1 and decode_step_b3. Additional exported functions are profiled.
Sizes use decimal MB. Placement is predicted by the host's MLComputePlan.
"""
from __future__ import annotations

import json
import os
import resource
import shutil
import sys
import time
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .textmetrics import char_errors, word_errors

FUNCTIONS = ("causal_step", "pass2_bidir", "ingest_cross_chunk", "prefill",
             "decode_step_b1", "decode_step_b3")
DEVICES = ("ANE", "GPU", "CPU", "OTHER")


@contextmanager
def compiled_package(path):
    """Compile a source package once, removing only our own temporary result."""
    from coremltools.models.utils import compile_model

    path = Path(path)
    if path.suffix == ".mlmodelc":
        yield path
    else:
        with TemporaryDirectory() as tmp:
            yield Path(compile_model(str(path), str(Path(tmp) / "model.mlmodelc")))


def _device(device):
    return {"MLNeuralEngineComputeDevice": "ANE", "MLCPUComputeDevice": "CPU",
            "MLGPUComputeDevice": "GPU"}.get(type(device).__name__, "OTHER")


def _operations(block):
    for op in block.operations:
        yield op
        for nested in op.blocks:
            yield from _operations(nested)


def _describe_plan(plan, function_name):
    program = plan.model_structure.program
    if program is None:
        raise ValueError("Expected an ML Program")
    names = list(program.functions)
    if function_name is None:
        if len(names) != 1:
            raise ValueError(f"Specify one of these functions: {names}")
        function_name = names[0]
    if function_name not in names:
        raise ValueError(f"Unknown function {function_name!r}, available: {names}")
    counts = dict.fromkeys(DEVICES, 0)
    weights = dict.fromkeys(DEVICES, 0.)
    misses, no_cost, constants = [], 0, 0
    for op in _operations(program.functions[function_name].block):
        # A const is a weight/literal declaration, not a scheduled kernel.
        if op.operator_name == "const":
            constants += 1
            continue
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        cost = plan.get_estimated_cost_for_mlprogram_operation(op)
        device = _device(usage.preferred_compute_device) if usage else "OTHER"
        counts[device] += 1
        weight = None if cost is None else float(cost.weight)
        if weight is None:
            no_cost += 1
        else:
            weights[device] += weight
        if device != "ANE":
            misses.append(dict(op_type=op.operator_name,
                               output_name=", ".join(item.name for item in op.outputs),
                               preferred_device=device, supported_devices=[
                                   _device(item) for item in usage.supported_compute_devices
                               ] if usage else [], estimated_cost=weight))
    total, weight_sum = sum(counts.values()), sum(weights.values())
    misses.sort(key=lambda row: -(row["estimated_cost"] if row["estimated_cost"] is not None else -1.))
    return dict(function_name=function_name, op_counts=counts,
                op_pct={k: (100*v/total if total else None) for k, v in counts.items()},
                cost_weights=weights, ops_without_cost=no_cost, constant_declarations=constants,
                **{k.lower()+"_cost_pct": (100*v/weight_sum if weight_sum else None) for k, v in weights.items()},
                top_non_ane_ops=misses[:20])


@contextmanager
def _selected_package(path, function_name):
    """Core ML 9 estimates placement only for the default entry point.

    Preserve all functions and original shared weight blobs. Switch just the
    defaultFunctionName in a temporary package before asking Core ML to plan it.
    """
    import coremltools as ct

    if path.suffix != ".mlpackage" or function_name is None:
        yield path
        return
    spec = ct.utils.load_spec(str(path))
    default = spec.description.defaultFunctionName or "main"
    names = list(spec.mlProgram.functions)
    if function_name not in names:
        raise ValueError(f"Unknown function {function_name!r}, available: {names}")
    if default == function_name:
        yield path
        return

    def link_or_copy(src, dst):
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)

    with TemporaryDirectory() as tmp:
        selected = Path(tmp) / path.name
        shutil.copytree(path, selected, copy_function=link_or_copy)
        manifest = json.loads((selected / "Manifest.json").read_text())
        entry = manifest["itemInfoEntries"][manifest["rootModelIdentifier"]]
        target = selected / "Data" / entry["path"]
        spec.description.defaultFunctionName = function_name
        target.unlink()  # break the temporary hard link before writing
        target.write_bytes(spec.SerializeToString())
        yield selected


def profile_compute_plans(mlpackage_path, compute_units, function_names, *, record_errors=False):
    """Compile each selected entry point once across all requested unit policies."""
    import coremltools as ct
    from coremltools.models.compute_plan import MLComputePlan

    path = Path(mlpackage_path)
    reports = {unit: {} for unit in compute_units}
    for name in function_names:
        def failure(unit, exc):
            return dict(function_name=name, package=path.name, compute_units=unit, error_type=type(exc).__name__,
                        error=str(exc))

        with ExitStack() as stack:
            try:
                selected = stack.enter_context(_selected_package(path, name))
                compiled = stack.enter_context(compiled_package(selected))
            except Exception as exc:
                if not record_errors:
                    raise
                for unit, rows in reports.items():
                    rows[name] = failure(unit, exc)
                continue
            for unit, rows in reports.items():
                try:
                    plan = MLComputePlan.load_from_path(str(compiled), compute_units=ct.ComputeUnit[unit])
                    row = _describe_plan(plan, name)
                    row.update(package=path.name, compute_units=unit)
                    rows[row["function_name"]] = row
                except Exception as exc:
                    if not record_errors:
                        raise
                    rows[name] = failure(unit, exc)
    return reports


def profile_compute_plan(mlpackage_path, compute_units="ALL", function_name=None):
    if function_name is None and Path(mlpackage_path).suffix == ".mlpackage":
        import coremltools as ct
        function_name = ct.utils.load_spec(str(mlpackage_path)).description.defaultFunctionName or "main"
    row = profile_compute_plans(mlpackage_path, [compute_units], [function_name])[compute_units]
    return next(iter(row.values()))


def measure_package_sizes(mlpackage_paths, *, sidecars=None):
    """Accept one bundle directory, one package, or a sequence of package paths.

    A directory includes all loose deployment files. With explicit package paths
    only the named companion assets (or the standard sidecars) are counted.
    """
    if isinstance(mlpackage_paths, (str, Path)):
        path = Path(mlpackage_paths)
        if path.is_dir() and path.suffix != ".mlpackage":
            paths = sorted(path.glob("*.mlpackage"))
            if sidecars is None:
                sidecars = [p for p in path.iterdir() if p.is_file() and not p.name.startswith(".")]
        else:
            paths = [path]
    else:
        paths = list(map(Path, mlpackage_paths))
    paths = list(dict.fromkeys(p.resolve() for p in paths))
    if not paths:
        raise ValueError("No .mlpackage files found")
    if sidecars is None:
        names = ("day_affines.bin", "bundle_manifest.json", "sink_states.npz", "tokenizer_meta.json")
        sidecars = {p.parent / name for p in paths for name in names if (p.parent / name).is_file()}
    extras = {str(Path(p).resolve()): Path(p).stat().st_size for p in sidecars}
    packages = {}
    for path in paths:
        if not path.is_dir() or path.suffix != ".mlpackage":
            raise ValueError(f"Expected .mlpackage directory: {path}")
        files = {f: f.stat().st_size for f in path.rglob("*") if f.is_file()}
        total = sum(files.values())
        weights = sum(n for f, n in files.items() if f.name == "weight.bin" and f.parent.name == "weights")
        spec = sum(n for f, n in files.items() if f.name == "model.mlmodel")
        packages[str(path)] = dict(total_bytes=total, total_mb=total/1e6, weights_mb=weights/1e6,
                                   model_mlmodel_mb=spec/1e6)
    combined = sum(p["total_bytes"] for p in packages.values()) + sum(extras.values())
    return dict(packages=packages, sidecar_bytes=extras, combined_bundle_bytes=combined,
                combined_bundle_mb=combined/1e6)


def _rss_reader():
    try:
        import psutil
    except ImportError:
        scale = 1 if sys.platform == "darwin" else 1024
        return "process_peak_rss", lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    process = psutil.Process()
    return "process_rss", lambda: process.memory_info().rss


def benchmark_latency(fn, warmup=10, iters=50, *, prepare=None):
    """Time synchronous calls. Optional prepare() resets trial state outside each timed interval."""
    if warmup < 0 or iters < 1:
        raise ValueError("Need nonnegative warmup and positive iters")
    for _ in range(warmup):
        if prepare is not None:
            prepare()
        fn()
    kind, rss = _rss_reader()
    before = rss()
    samples = []
    for _ in range(iters):
        if prepare is not None:
            prepare()
        start = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns()-start) / 1e6)
    after = rss()
    return dict(warmup=warmup, iters=iters, min_ms=min(samples), mean_ms=float(np.mean(samples)),
                **{f"p{p}_ms": float(np.percentile(samples, p)) for p in (50, 90, 95, 99)},
                rss_metric=kind, rss_delta_mb=(after-before)/1e6)


def _arrays(value):
    if isinstance(value, Mapping):
        outputs = value
    elif isinstance(value, tuple):
        outputs = {f"output_{i}": v for i, v in enumerate(value)}
    else:
        outputs = {"output": value}
    if not outputs:
        raise ValueError("No numerical outputs")
    return {k: np.asarray(v.detach().cpu() if hasattr(v, "detach") else v) for k, v in outputs.items()}


class CausalityViolation(AssertionError):
    def __init__(self, report, output, cut):
        self.report = report
        super().__init__(f"Future perturbation at bin {cut} changed {output}: "
                         f"max_abs_diff={report['max_abs_diff']:g}")


def verify_causality_l0(encode_prefix_fn, spikes_np, cut_bins=(16, 48, 96, 160), *, atol=0., seed=42):
    """Compare complete perturbed streams. The callback returns fresh, time-first neural outputs
    (remove sinks, padding and batch dimensions), optionally as a dict of named tensors.
    """
    spikes = np.asarray(spikes_np)
    cuts = tuple(cut_bins)
    if (spikes.ndim != 2 or not np.issubdtype(spikes.dtype, np.floating)
            or not np.isfinite(spikes).all() or not 0 <= atol <= 1e-6 or not cuts):
        raise ValueError("Expected finite floating spikes [time, channels], cuts and atol in [0, 1e-6]")
    if any(not 0 < cut < len(spikes) for cut in cuts):
        raise ValueError("Each cut must have both a past and a future")
    baseline = {k: v.copy() for k, v in _arrays(encode_prefix_fn(spikes.copy())).items()}
    rng = np.random.default_rng(seed)
    by_cut = {}
    for cut in cuts:
        perturbed = spikes.copy()
        perturbed[cut:] += (10*rng.standard_normal(spikes[cut:].shape)).astype(spikes.dtype)
        outputs = _arrays(encode_prefix_fn(perturbed))
        if outputs.keys() != baseline.keys():
            raise AssertionError("Output names changed")
        diffs = {}
        for key, old in baseline.items():
            new = outputs[key]
            if (old.ndim == 0 or old.shape != new.shape or len(old) != len(spikes)
                    or old.size == 0 or not np.isfinite(old).all() or not np.isfinite(new).all()):
                raise AssertionError(f"{key} needs one finite output per input frame")
            diff = float(np.abs(old[:cut].astype(np.float64)-new[:cut]).max())
            diffs[key] = diff
        by_cut[str(cut)] = diffs
    worst, output, cut = max((diff, key, cut) for cut, outputs in by_cut.items() for key, diff in outputs.items())
    report = dict(max_abs_diff=worst, by_cut=by_cut, atol=atol, passed=worst <= atol)
    if not report["passed"]:
        raise CausalityViolation(report, output, cut)
    return report


def verify_pytorch_parity(reference, candidate):
    """Compare corresponding named arrays from exactly the same decoding context."""
    ref, cand = _arrays(reference), _arrays(candidate)
    if ref.keys() != cand.keys():
        raise ValueError("Parity output names differ")
    result = {}
    for key, a in ref.items():
        b = cand[key]
        if a.shape != b.shape or a.size == 0:
            raise ValueError(f"{key} shape mismatch: {a.shape}, {b.shape}")
        x, y = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f"Non-finite {key}")
        scale = np.linalg.norm(x)*np.linalg.norm(y)
        cosine = float(np.clip(np.dot(x, y)/scale, -1, 1)) if scale else float(np.array_equal(x, y))
        result[key] = dict(max_abs_diff=float(np.max(np.abs(x-y))), cosine_similarity=cosine)
    return result


def paired_text_metrics(rows):
    """One denominator per corpus, using the same text metrics as eval_causal_streaming."""
    if not rows:
        raise ValueError("Expected at least one paired transcription")
    metrics = {}
    for backend in ("pytorch", "coreml"):
        words = [word_errors(row["reference"], row[backend]) for row in rows]
        chars = [char_errors(row["reference"], row[backend]) for row in rows]
        we, nw = map(sum, zip(*words))
        ce, nc = map(sum, zip(*chars))
        metrics[backend] = dict(word_edits=we, reference_words=nw, wer=we/max(1, nw),
                                char_edits=ce, reference_chars=nc, cer=ce/max(1, nc))
    return dict(**metrics, delta_pp=100*(metrics["coreml"]["wer"]-metrics["pytorch"]["wer"]),
                cer_delta_pp=100*(metrics["coreml"]["cer"]-metrics["pytorch"]["cer"]))


def historical_validation(cache, manifest, bundle_manifest=None):
    """Select the checkpoint's T15 validation cohort and verify the exported day mapping."""
    from . import fettuccine_data as fd

    val = fd.CacheSplit(cache, "val")
    days = manifest.get("past")
    expected_counts = {34: 535, 45: 713}
    if (val.dataset != "brandman_2024_text" or val.in_channels != 512
            or not isinstance(days, list) or len(days) not in expected_counts
            or days != list(range(len(days))) or manifest.get("val_index_sha256") != val.signature()):
        raise ValueError("Expected a matching historical or All-45 T15 validation manifest and 512 channels")
    if bundle_manifest is not None and (bundle_manifest.get("split") != "val"
            or bundle_manifest.get("day_affines", {}).get("day_ids") != days):
        raise ValueError("Bundle validation split or day IDs differ from the checkpoint")
    indices = val.indices(days)
    expected = expected_counts[len(days)]
    if len(indices) != expected:
        raise ValueError(f"Expected {expected} validation trials for {len(days)} checkpoint days, found {len(indices)}")
    return val, indices


def eval_t15_val_wer(cache_path, manifest, pytorch_decode, coreml_decode, *,
                     modes=("greedy", "beam3", "pass2"), max_trials=0, val_only, is_architecture_stub=False,
                     bundle_manifest=None):
    """Callbacks take (spikes[T,C], recording_day, mode) and return decoded text.
    Use the same ordered trials and modes on both backends. Zero selects the full cohort.
    """
    import h5py

    modes = tuple(modes)
    if not val_only or max_trials < 0 or not modes or set(modes)-{"greedy", "beam3", "pass2"}:
        raise ValueError("T15 validation requires val_only, nonnegative max_trials and valid modes")
    by_mode = {mode: [] for mode in modes}
    with h5py.File(cache_path, "r") as cache:
        val, indices = historical_validation(cache, manifest, bundle_manifest)
        for index in indices[:max_trials or None]:
            x, day, ref = val.spikes(index).numpy(), int(val.days[index]), val.reference(index)
            for mode, rows in by_mode.items():
                rows.append(dict(trial=index, day=day, reference=ref, pytorch=pytorch_decode(x, day, mode),
                                 coreml=coreml_decode(x, day, mode)))
    n = len(next(iter(by_mode.values())))
    full_cohort = n == len(indices)
    return dict(split="val", n_trials=n, cohort_trials=len(indices), full_cohort=full_cohort,
                is_architecture_stub=is_architecture_stub, trained_full_cohort=full_cohort and not is_architecture_stub,
                modes={k: dict(**paired_text_metrics(rows), rows=rows) for k, rows in by_mode.items()})
