#!/usr/bin/env python3
"""Check and pair Metal workload reports, without exporting recordings or text.

An independent shape calculator is provided for a single live quantum and
its decoder invocations. It counts useful dot products and packed operands
at the operator boundary. It does not pretend to observe cache evictions or
physical DRAM traffic.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import itertools
import json
import math
import mmap
from pathlib import Path

from compare_metal import IDENTITY, PROTOCOL, compare, digest, validate


def projected_rows(manifest, root, *, engine_version=None):
    """Independently count the dot products after exact suppressed-pair reuse."""
    if manifest.get("split") != "val" or manifest.get("arch_variant") != "metal":
        raise ValueError("A validation-only Metal pack is required")
    spec = manifest["metal"]
    v = spec["tensors"]["vocab"]
    n, d = v["rows"], v["cols"]
    # An instrumented V1 engine projects the whole vocabulary. The V2
    # engine can also reuse identical row pairs when reading a V1 pack.
    if d % 32 or (spec["version"] if engine_version is None else engine_version) < 2:
        return n
    weights = root / "metal_weights.bin"
    meta = root / "tokenizer_meta.json"
    if digest(weights) != spec["weight_sha256"] or digest(meta) != spec["sidecar_sha256"][meta.name]:
        raise ValueError("Incorrect packed weights or tokenizer")
    tokens = json.loads(meta.read_bytes())
    eos, wait = tokens["eos_id"], tokens["wait_id"]
    stride = d * v["bits"] // 8
    groups = d // v["group"] * 4 if v["group"] else 0
    offset = v["offset"]
    scales = offset + n * stride
    bias = scales + n * groups
    omitted = 0
    with weights.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:

        def row(i):
            return (
                data[offset + i * stride : offset + (i + 1) * stride],
                data[scales + i * groups : scales + (i + 1) * groups],
                data[bias + i * 2 : bias + (i + 1) * 2],
            )

        for start in range(eos // 128 * 128, n, 128):
            seen = set()
            for i in range(start, min(n, start + 128) - 1, 2):
                pair = [row(k) for k in (i, i + 1) if k > eos and k != wait]
                if len(pair) == 2 and all(x in seen for x in pair):
                    omitted += 2
                seen.update(pair)
    return n - omitted


def _kv_rows(d, h, e, l, mode):
    half, compact = 4 * d, 2 * d + 4 * h
    if mode == "q8_cross_blocks":
        if d != 64 * h:
            raise ValueError("Grouped cross KV requires 64-wide attention heads")
        compact = 2 * h * (64 + 4)
    if mode == "q11_0":
        if d != 64 * h:
            raise ValueError("Q11 requires 64-wide attention heads")
        compact = 2 * h * (88 + 2)
    source_row = (compact if mode in ("q8_0", "q8_source", "q11_0") else half) * e
    cross_row = (half if mode == "fp16" else compact) * l
    self_row = (compact if mode in ("q8_0", "q8_decoder", "q11_0") else half) * l
    return source_row, cross_row, self_row


DRAFTS = ("beam_draft", "second_draft", "third_draft", "fourth_draft")


def operands(
    manifest,
    *,
    visible,
    prefix,
    beam,
    steps,
    cache=None,
    active_rows=None,
    vocab_rows=None,
    projected=1,
    revision_bins=None,
    previous_revision_bins=0,
    reuse_frontend=False,
    direct_revision_kv=False,
    beam_draft=None,
    second_draft=None,
    third_draft=None,
    fourth_draft=None,
):
    """Exact analytic work for a full arrival without any additional tail scores.

    visible includes sinks and the new 16-frame quantum. prefix includes the
    model's prompt. The first token is projected during prefill, so steps
    counts only *additional* autoregressive expansions. Supply active_rows
    for the actual surviving beam-three parents at each expansion. With
    revision_bins, model an arrived turn. A session can retain the largest
    previous turn's workspace for later revisions. A consuming revision
    with reuse_frontend takes its activations from the current live turn.
    It skips the input transform and U-Net, then releases its workspace.
    direct_revision_kv projects every decoder layer straight to cache in
    one logical sweep. A teacher-forced tail projects several positions
    from one prefix, in groups of up to eight.
    beam_draft is None for a regular prompt, True for a verified expansion
    or False for three rejected sibling rows. Each additional depth has
    three children, each attending to one parent. Steps counts separate
    decoder invocations after that prompt, including any retry on a miss.
    """
    if manifest.get("split") != "val" or manifest.get("arch_variant") != "metal":
        raise ValueError("A validation-only Metal pack is required")
    spec = manifest["metal"]
    mode = spec.get("kv_cache", "fp16") if cache is None else cache
    offline = revision_bins is not None
    if type(reuse_frontend) is not bool or (reuse_frontend and (not offline or previous_revision_bins)):
        raise ValueError("Live frontend reuse needs a consuming revision")
    if type(direct_revision_kv) is not bool or (direct_revision_kv and not offline):
        raise ValueError("Direct cross KV requires an arrived revision")
    offers = (beam_draft, second_draft, third_draft, fourth_draft)
    draft_depth = sum(level is not None for level in offers)
    accepted = sum(level is True for level in offers)
    if (
        type(previous_revision_bins) is not int
        or not 0 <= previous_revision_bins <= manifest.get("pass2_max_bins", 0)
        or (previous_revision_bins and not offline)
    ):
        raise ValueError("Invalid previous revision length")
    if offline:
        if type(revision_bins) is not int or not 1 <= revision_bins <= manifest.get("pass2_max_bins", 0):
            raise ValueError("Invalid native revision length or unsupported pack")
        visible = manifest["prefix_sink_bins"] + revision_bins
    if (
        mode not in ("fp16", "q8_0", "q8_source", "q8_decoder", "q8_cross", "q11_0", "q8_cross_blocks")
        or not manifest["prefix_sink_bins"] + (1 if offline else 16)
        <= visible
        <= manifest["max_source_positions"]
        or not 1 <= beam <= 8
        or prefix < 1
        or type(projected) is not int
        or not 1 <= projected <= prefix
        or (projected > 1 and steps)
        or steps < 0
        or prefix + steps + accepted > manifest["cache_size"]
        or (
            draft_depth
            and (
                any(
                    type(flag) is not bool or flag != (i < accepted)
                    for i, flag in enumerate(offers[:draft_depth])
                )
                or (draft_depth > 2 and prefix > 5)
                or offline
                or beam != 3
                or projected != 1
                or prefix + 3 * draft_depth > min(16, manifest["cache_size"])
            )
        )
    ):
        raise ValueError("Invalid live cache or search geometry")
    if active_rows is None:
        active_rows = [beam] * steps
    elif (
        beam != 3
        or len(active_rows) != steps
        or any(type(n) is not int or not 1 <= n <= beam for n in active_rows)
    ):
        raise ValueError("Expected one parent count per beam-three expansion")
    d, h, c = (manifest[k] for k in ("d_model", "n_heads", "in_channels"))
    e, l = spec["n_enc_layers"], spec["n_dec_layers"]
    tensors = spec["tensors"]
    vocab = tensors["vocab"]
    # Count matrix MACs from the architecture independently of the dispatch
    # code. The two cross K,V outputs per decoder layer belong to the encoder.
    frames = revision_bins if offline else 16
    front = 0 if reuse_frontend else frames * c * (7 + 128)
    depth = len(spec["widths"])
    element_size = 4 if manifest.get("day_affines", {}).get("dtype") == "<f4" else 2
    enc_bytes = 0 if reuse_frontend else element_size * c * 129
    dec_bytes = 0
    dec_matrix_bytes = 0
    for name, t in tensors.items():
        if name == "vocab" or (offline and name in ("ctc", "ctc.ln")):
            continue
        if name.startswith("dec."):
            dec_bytes += t["bytes"]
            if not t["raw"]:
                dec_matrix_bytes += t["bytes"]
            continue
        if reuse_frontend and not (name.startswith("enc.") or name == "cross_kv"):
            continue
        enc_bytes += t["bytes"]
        if t["raw"] or name.startswith("enc.") or name == "cross_kv":
            continue
        group, *parts = name.split(".")
        level = 0
        if spec["unet_causal_mode"] != "frame_ln_stationary":
            if group == "down":
                level = int(parts[0])
            elif group == "mid":
                level = depth
            elif group in ("up", "refine"):
                level = depth - int(parts[0]) - int(group == "refine")
        front += ((frames + (1 << level) - 1) >> level) * t["rows"] * t["cols"]
    stack = visible if offline else 16
    enc = front + stack * (e * (4 * d * d + 2 * d * spec["ffn_dim"]) + 2 * l * d * d)
    dec = l * (6 * d * d + 2 * d * spec["decoder_ffn_dim"])
    rows = manifest["vocab_size"] if vocab_rows is None else vocab_rows
    if type(rows) is not int or not 1 <= rows <= manifest["vocab_size"]:
        raise ValueError("Invalid projected vocabulary size")
    proj = rows * d
    embed_bytes = vocab["bytes"] // manifest["vocab_size"] - 2
    proj_bytes = rows * (embed_bytes + 2)
    source_row, cross_row, self_row = _kv_rows(d, h, e, l, mode)

    def cost(macs, weights, reads, writes):
        return {
            "macs": macs,
            "flops": 2 * macs,
            "weight_bytes": weights,
            "kv_read_bytes": reads,
            "kv_write_bytes": writes,
            "read_bytes": weights + reads,
        }

    if offline:
        # Cross K/V shares the largest temporary buffer with convolution
        # windows and FFN activations. Count projections of the last tail
        # even when it has fewer than 16 rows.
        # The session grows in 128-frame slabs up to the position limit.
        # The workspace then rounds its backing to a complete Flash tile.
        largest = max(visible, previous_revision_bins + manifest["prefix_sink_bins"])
        reserved = min(manifest["max_source_positions"], (largest + 127) // 128 * 128)
        capacity = (reserved + 31) // 32 * 32
        scratch = max(3 * max(c, d), 6 * max(spec["widths"]), spec["ffn_dim"])
        if reuse_frontend:
            scratch = max(3 * d, spec["ffn_dim"])
        tile = max(16, min(256, capacity * scratch // (2 * d * l * 16) * 16))
        if not direct_revision_kv:
            enc_bytes += ((visible - 1) // tile) * tensors["cross_kv"]["bytes"]
        source_row = 8 * d * e
        pairs = visible * visible
    else:
        pairs = sum(range(visible - 15, visible + 1))
    encoder = cost(enc + 2 * e * d * pairs, enc_bytes, source_row * visible, (source_row + cross_row) * stack)
    # Every proposed level has three positions in the batch and just one
    # position in the causal tree. Count all rows even after a first miss.
    siblings = 3 * draft_depth
    queries = prefix + siblings
    outputs = projected + siblings
    # At 6+ tokens the prompt uses matrix groups and the siblings use
    # separate vector groups in the same grid. Both read the linear weights.
    second_stream = dec_matrix_bytes if siblings and prefix >= 6 else 0
    pairs = sum(range(visible + 1, visible + prefix + 1))
    pairs += 3 * sum(visible + prefix + level for level in range(1, draft_depth + 1))
    prefill = cost(
        dec * queries + outputs * proj + 2 * d * l * pairs,
        dec_bytes + second_stream + ((projected + 7) // 8) * proj_bytes + queries * embed_bytes,
        self_row * queries + cross_row * visible,
        self_row * queries,
    )
    expansion = [
        cost(
            active * (dec + proj + 2 * d * l * (visible + path)),
            dec_bytes + proj_bytes + active * embed_bytes,
            self_row * path * active + cross_row * visible,
            self_row * active,
        )
        for path, active in enumerate(active_rows, start=prefix + 1 + accepted)
    ]
    total = {key: sum(x[key] for x in (encoder, prefill, *expansion)) for key in encoder}
    return {
        "projected_vocab_rows": rows,
        "encoder": encoder,
        "prefill": prefill,
        "expansion": expansion,
        ("turn" if offline else "full_chunk"): total,
    }


def _validate_launches(x):
    names = (
        "submissions",
        "compute_encoders",
        "cpu_gpu_waits",
        "dispatches",
        "direct_dispatches",
        "indirect_dispatches",
        "indirect_ranges",
        "empty_ranges",
    )
    if not (
        all(type(x.get(name)) is int and x[name] >= 0 for name in names)
        and x["submissions"] == x["compute_encoders"] == x["cpu_gpu_waits"]
        and x["dispatches"] == x["direct_dispatches"] + x["indirect_dispatches"]
        and 0 <= x["indirect_ranges"] - x["empty_ranges"] <= x["indirect_dispatches"]
        and (x["indirect_ranges"] == x["empty_ranges"]) == (x["indirect_dispatches"] == 0)
        and type(x.get("gpu_ms")) in (int, float)
        and math.isfinite(x["gpu_ms"])
        and x["gpu_ms"] >= 0
    ):
        raise ValueError("Inconsistent Metal command or wait counters")


def _ctc_min_frames(settings):
    # Before the configurable wake rule, every v2 run required two hits.
    count = settings.get("ctc_min_frames", 2)
    if type(count) is not int or not 1 <= count <= 32:
        raise ValueError("Invalid CTC frame count")
    return count


def _gate_trace(v2):
    """Read local per-arrival digests, bound to the recorded wake mask."""
    audit = v2.get("gate_audit", {})
    if "arrival_digests" not in audit:
        return None
    trace = v2["work"].get("live_trace", [])
    try:
        codes = base64.b64decode(audit["arrival_digests"], validate=True)
    except (TypeError, ValueError, binascii.Error) as exc:
        raise ValueError("Malformed gate trace digests") from exc
    if (
        not trace
        or len(trace) != audit["count"]
        or len(codes) != 128 * len(trace)
        or any(type(item.get("closed")) is not bool for item in trace)
    ):
        raise ValueError("Incomplete gate trace")
    mask = bytes(not item["closed"] for item in trace)
    if hashlib.sha256(mask).hexdigest() != v2["wake_mask_sha256"] or mask.count(0) != v2.get(
        "silent", {}
    ).get("full_chunk_ms", {}).get("count", 0):
        raise ValueError("Incorrect gate trace decisions")
    return mask, codes


def _gate_changes(left, right, equal):
    """Count changes in each wake class. Never export the individual digests."""
    a, b = _gate_trace(left), _gate_trace(right)
    if a is None or b is None:
        return None
    if a[0] != b[0]:
        raise ValueError("Unpaired gate traces")
    result = {}
    for column, field in enumerate(("proposal_ids", "hypothesis", "display", "committed")):
        by_class = {"closed": 0, "open": 0}
        for index, active in enumerate(a[0]):
            start = 128 * index + 32 * column
            if a[1][start : start + 32] != b[1][start : start + 32]:
                by_class["open" if active else "closed"] += 1
        if field in equal and equal[field] != (sum(by_class.values()) == 0):
            raise ValueError("Whole-stream and per-arrival gate comparisons disagree")
        result[field] = by_class
    return result


def _check_program_counts(v2):
    # These are host-side ICB edits. They do not count as GPU dispatches.
    fields = ("indirect_program_builds", "indirect_program_resizes", "indirect_commands_encoded")
    if any(key in v2 for key in fields):
        counts = [v2.get(k) for k in (*fields, "indirect_searches")]
        if any(type(n) is not int or n < 0 for n in counts):
            raise ValueError("Invalid indirect program counters")
        builds, resizes, encoded, searches = counts
        if (
            bool(builds) != bool(searches)
            or bool(builds) != bool(encoded)
            or builds + resizes > searches
            or encoded < builds + 2 * resizes
            or (resizes and not v2.get("source_page_bins"))
        ):
            raise ValueError("Inconsistent indirect program counters")
    if "trimmed_turns" in v2 or "trimmed_source_bytes" in v2:
        turns, released, page = (
            v2.get(k) for k in ("trimmed_turns", "trimmed_source_bytes", "source_page_bins")
        )
        if (
            any(type(n) is not int or n < 0 for n in (turns, released, page))
            or bool(turns) != bool(released)
            or (turns and (not page or released % page or released < turns * page))
        ):
            raise ValueError("Inconsistent source page counters")


def checked_work(report):
    """Validate launches against independent totals and measured sample counts."""
    validate(report)
    kernels = report["kernels"]
    v2 = kernels.get("v2", {})
    _check_program_counts(v2)
    work = v2.get("work", kernels.get("work"))
    if (
        not work
        or work.get("version") != 1
        or work.get("byte_convention") != "packed_tensor_and_visible_kv_payload"
    ):
        raise ValueError("Expected an instrumented Metal report")
    if work["sampled_peak_allocated_bytes"] < kernels["metal_allocated_bytes"]:
        raise ValueError("Allocated bytes exceed sampled peak")
    if "process_peak_phys_footprint_bytes" in work and (
        type(work["process_peak_phys_footprint_bytes"]) is not int
        or work["process_peak_phys_footprint_bytes"] < round(report["process_peak_phys_footprint_mb"] * 1e6)
    ):
        raise ValueError("Inconsistent process peak")
    n = report["latency_ms"]["full_chunk"]["count"]
    live = report["arch_variant"] == "metal" and n > 0
    if bool(work.get("full_chunk")) != live:
        raise ValueError("Missing or unexpected live work")

    _validate_launches(work["all_launches"])

    def validate_distribution(stats, expected):
        totals = stats["totals"]
        _validate_launches(totals)
        if stats["gpu_ms"]["count"] != expected or any(
            stats[k]["total"] != totals[k] for k in ("submissions", "dispatches", "cpu_gpu_waits")
        ):
            raise ValueError("Inconsistent launch histogram")
        if any(totals[k] > work["all_launches"][k] for k in totals):
            raise ValueError("Subset counters exceed all-arrival counters")
        return totals

    if "revision_launches" in work:
        validate_distribution(work["revision_launches"], report["latency_ms"]["pass2_turn"]["count"])
    if "revision" in work:
        count = report["latency_ms"]["pass2_turn"]["count"]
        revision = work["revision"]
        checks = work.get("revision_draft_checks")
        if checks is not None and (
            not isinstance(checks, list)
            or len(checks) != count
            or any(item is not None and type(item) is not bool for item in checks)
            or v2.get("revision_beam", 1) != 1
        ):
            raise ValueError("Invalid revision draft checks")
        attempted = sum(item is not None for item in checks or ())
        accepted = sum(item is True for item in checks or ())
        draft_rows = work.get("revision_draft_rows")
        if draft_rows is not None and (
            not isinstance(draft_rows, list)
            or checks is None
            or len(draft_rows) != count
            or not v2.get("requested_gpu_search")
            or any(
                type(n) is not int
                or not 0 <= n <= 16
                or (check is None) != (n == 0)
                or (check is True and n < 2)
                for n, check in zip(draft_rows, checks, strict=True)
            )
        ):
            raise ValueError("Invalid revision continuation rows")
        # Legacy rejected batches started again. A continuation consumes the
        # first mismatch itself, so even a failed proposal replaces prefill.
        replaced = accepted if draft_rows is None else attempted
        if (
            revision.get("verification", {}).get("count", 0) != attempted
            or revision.get("prefill", {}).get("count", 0) != count - replaced
        ):
            raise ValueError("Inconsistent revision verification and fallback counts")
        for field in ("turn", "encoder"):
            if revision[field]["count"] != count:
                raise ValueError("Inconsistent revision sample counts")
        for k, total in revision["turn"]["operands"].items():
            if total != sum(revision[part]["operands"][k] for part in revision if part != "turn"):
                raise ValueError("Inconsistent revision operand totals")
    if not live:
        return work
    launch = work["full_chunk_launches"]
    totals = validate_distribution(launch, n)
    for parent, child in itertools.pairwise(DRAFTS):
        if child + "s" not in work:
            continue
        first, following = work.get(parent + "s", {}), work[child + "s"]
        if (
            any(type(c.get(k)) is not int for c in (first, following) for k in ("attempted", "accepted"))
            or not 0 < following["attempted"] <= first["attempted"]
            or not 0 <= following["accepted"] <= min(following["attempted"], first["accepted"])
        ):
            raise ValueError(f"Inconsistent {child.split('_')[0]} beam draft counters")
    if "beam_drafts" in work:
        drafts = work["beam_drafts"]
        attempted, accepted = drafts.get("attempted"), drafts.get("accepted")
        if (
            not v2.get("requested_beam_draft")
            or not v2.get("requested_gpu_search")
            or type(kernels["steps_per_submission"]) is not int
            or not 1 <= kernels["steps_per_submission"] <= 16
            or "beam3" not in report["modes"]
            or type(attempted) is not int
            or type(accepted) is not int
            or not 0 <= accepted <= attempted <= work.get("prefill", {}).get("count", 0)
            or not attempted
        ):
            raise ValueError("Inconsistent live beam draft counters")
    if (
        work["full_chunk"]["count"] != n
        or work["encoder"]["count"] != n
        or sum(work.get(slot, {}).get("count", 0) for slot in ("active_chunk", "silent_chunk")) != n
    ):
        raise ValueError("Inconsistent live sample counts")
    if "silent_launches" in work or "active_launches" in work:
        groups = []
        for label in ("active", "silent"):
            count = work.get(label + "_chunk", {}).get("count", 0)
            stats = work.get(label + "_launches")
            if bool(stats) != bool(count):
                raise ValueError("Missing or unexpected wake class")
            if stats:
                groups.append(validate_distribution(stats, count))
                if (
                    label == "silent"
                    and v2.get("ctc_gated")
                    and (stats["totals"]["submissions"] != count or stats["totals"]["indirect_ranges"])
                ):
                    raise ValueError("Expected one encoder submission per closed gate")
        if any(not math.isclose(sum(g[k] for g in groups), v, rel_tol=1e-12) for k, v in totals.items()):
            raise ValueError("Inconsistent wake class launch counters")
    stages = [name for name in ("encoder", "prefill", "expansion", "forced") if name in work]
    classes = [name for name in ("active_chunk", "silent_chunk") if name in work]
    for name in ("full_chunk", *stages, *classes):
        stage = work[name]
        sizes = stage["operands"]
        if (
            stage["macs"]["total"] != sizes["linear_macs"] + sizes["attention_macs"]
            or stage["read_bytes"]["total"] != sizes["weight_bytes"] + sizes["kv_read_bytes"]
            or stage["weight_bytes"]["total"] != sizes["weight_bytes"]
            or stage["kv_read_bytes"]["total"] != sizes["kv_read_bytes"]
            or any(stage["flops"][k] != 2 * stage["macs"][k] for k in ("total", "p50", "p95", "p99"))
        ):
            raise ValueError("Inconsistent useful work or packed operand totals")
    for key, total in work["full_chunk"]["operands"].items():
        for group in (stages, classes):
            if total != sum(work[name]["operands"][key] for name in group):
                raise ValueError("Inconsistent aggregation of " + key)
    for label in ("active", "silent"):
        summary = v2.get(label, {})
        joined = summary.get("joined_arrivals", 0)
        if (
            type(joined) is not int
            or not 0 <= joined <= work.get(label + "_chunk", {}).get("count", 0)
            or (summary and summary["full_chunk_ms"]["count"] != work[label + "_chunk"]["count"])
            or (label == "silent" and joined)
            or (joined and any(k in summary for k in ("decoder_ms", "total_decoder_ms", "max_decoder_ms")))
        ):
            raise ValueError("Invalid joined arrival or decoder timing")
    audit = v2.get("gate_audit")
    if audit is not None:
        quiet_count = v2.get("silent", {}).get("full_chunk_ms", {}).get("count", 0)
        if audit.get("count") != n or not v2.get("wake_mask_sha256"):
            raise ValueError("Unpaired gate output count")
        for suffix in ("hypotheses", "displays", "commits"):
            value = audit.get("closed_nonempty_" + suffix)
            if type(value) is not int or not 0 <= value <= quiet_count or (v2["ctc_gated"] and value):
                raise ValueError("Invalid closed-gate output count")
        for field in ("hypothesis_sha256", "display_sha256", "committed_sha256"):
            digest = audit.get(field)
            if not isinstance(digest, str) or len(digest) != 64 or set(digest) - set("0123456789abcdef"):
                raise ValueError("Invalid gate output digest")
        _gate_trace(v2)
    if v2.get("ctc_gated") and "silent" in v2:
        quiet = v2["silent"]
        if (
            quiet["full_chunk_ms"]["count"] != work["silent_chunk"]["count"]
            or any(quiet["decoder_ms"][k] != 0 for k in ("p50", "p95", "p99"))
            or quiet.get("total_decoder_ms", 0) != 0
            or quiet.get("max_decoder_ms", 0) != 0
            or work.get("prefill", {}).get("count", 0) + work["silent_chunk"]["count"] > n
        ):
            raise ValueError("A closed gate included decoder work")
    return work


def _attention_tiles(manifest, trace, *, cache, v1=False):
    """Replay the full-chunk dispatch geometry after verify_trace has checked every event.

    One KV row carries all K and V heads and their scales, counted once
    per query tile. A repeated request by another lane for that same scale
    does not consume a second scale here. This is still a payload count.
    No portable API reports which requests were hits in a device cache.
    """
    spec = manifest["metal"]
    d, h, capacity = (manifest[k] for k in ("d_model", "n_heads", "max_source_positions"))
    if d != h * 64 or capacity % 32 or capacity > 4096 or (v1 and cache != "fp16"):
        raise ValueError("Query tile accounting requires the aligned 64-wide Flash path")
    e, l = spec["n_enc_layers"], spec["n_dec_layers"]
    encoder_row, cross_row, self_row = _kv_rows(d, h, e, l, cache)
    stages = {}
    tensors = spec["tensors"]
    # On the aligned stacks, only decoder prompt matrix rows and the CTC
    # output width need dense padding. Convolution batches are powers of two.
    # The short matrix path covers 6..8 prompts, and the long path loads
    # activations in groups of 16. Proposed siblings use separate vectors.
    aligned = (
        d >= 512
        and "ctc" in tensors
        and manifest["vocab_size"] % 2 == 0
        and all(
            t.get("raw") or name in ("ctc", "vocab") or (t["cols"] % 32 == 0 and t["rows"] % 16 == 0)
            for name, t in tensors.items()
        )
    )
    layer_macs = l * (6 * d * d + 2 * d * spec["decoder_ffn_dim"])
    if aligned:
        ctc = tensors["ctc"]
        ctc_padding = 16 * (-ctc["rows"] % 16) * ctc["cols"]

    def add(name, payload, macs, cost, padding=0):
        stage = stages.setdefault(name, {})
        stage.setdefault("kv_read_bytes", []).append(payload)
        stage.setdefault("attention_macs", []).append(macs)
        if aligned:
            stage.setdefault("read_bytes", []).append(cost["weight_bytes"] + payload)
            stage.setdefault("dot_macs", []).append(cost["macs"] + padding)
        return payload, macs, padding

    def source(queries, n, row, layers):
        # A 32-key tile is shared across two 8-query SIMD groups only
        # when packed. The V1 shader reads the entire masked final tile.
        # Larger prompts take the scalar scan for each query separately.
        if queries > 16:
            return queries * n * row, queries * n * 2 * d * layers
        keys = (n + 31) // 32 * 32
        groups = (queries + 7) // 8
        copies = groups if row == 4 * d * layers else 1
        return copies * (keys if v1 else n) * row, groups * 8 * keys * 2 * d * layers

    def decoder(name, queries, n, pairs, cost, prompt=0):
        # Self attention reads one path per token, including its own KV.
        kv, macs = source(queries, n, cross_row, l)
        padding = macs - 2 * d * l * queries * n
        if prompt > 5:
            padding += layer_macs * (-prompt % (8 if prompt <= 8 else 16))
        return add(name, kv + self_row * pairs, macs + 2 * d * l * pairs, cost, padding)

    for event in trace:
        n, p = event["visible"], event["prefix"]
        loads, dots = source(16, n, encoder_row, e)
        padding = dots - 2 * d * e * (16 * n - 120) + (ctc_padding if aligned else 0)
        add("encoder", loads, dots, event.get("encoder"), padding)
        if p:
            # Even a missed offer evaluated each sibling. The next separate
            # expansion advances only by the number of *verified* levels.
            levels = [k for k in DRAFTS if k in event]
            pairs = p * (p + 1) // 2 + 3 * sum(p + i + 1 for i in range(len(levels)))
            kv, macs, extra = decoder("prefill", p + 3 * len(levels), n, pairs, event.get("prefill"), p)
            loads += kv
            dots += macs
            padding += extra
            first = p + 1 + sum(event[k] for k in levels)
            for length, step in enumerate(event["expansion"], first):
                parents = step["parents"]
                kv, macs, extra = decoder("expansion", parents, n, parents * length, step.get("cost"))
                loads += kv
                dots += macs
                padding += extra
            for tail in event["forced"]:
                tokens = tail["tokens"]
                kv, macs, extra = decoder(
                    "forced", tokens, n, tokens * (tokens + 1) // 2, tail.get("cost"), tokens
                )
                loads += kv
                dots += macs
                padding += extra
        if loads < event["full_chunk"]["kv_read_bytes"]:
            raise ValueError("Query tiles omitted a visible KV operand")
        add("full_chunk", loads, dots, event["full_chunk"], padding)

    def stats(values):
        values.sort()
        return {
            "total": sum(values),
            **{f"p{p}": values[(len(values) - 1) * p // 100] for p in (50, 95, 99)},
        }

    result = {}
    for name, columns in stages.items():
        stage = {field: stats(series) for field, series in columns.items()}
        if "dot_macs" in stage:
            stage["dot_flops"] = {key: 2 * value for key, value in stage["dot_macs"].items()}
        result[name] = {"count": len(columns["kv_read_bytes"]), **stage}
    return result


def verify_trace(report, root):
    """Reconstruct work from model dimensions and observed prefix and beam sizes.

    Trace order follows the single selected live mode, excluding each last
    arrival just as in the benchmark. A joined command has only one GPU time.
    """
    from collections import Counter

    work = checked_work(report)
    meta = json.loads((root / "bundle_manifest.json").read_bytes())
    trace = work.get("live_trace")
    if (
        not trace
        or meta["arch_variant"] != "metal"
        or report["kernels"].get("v2", {}).get("fp32_preprocess", False)
        != (meta.get("day_affines", {}).get("dtype") == "<f4")
        or any(meta[k] != report[k] for k in IDENTITY + ("quant", "split"))
        or meta["metal"]["weight_sha256"] != report["kernels"]["weight_sha256"]
        or len(report["modes"]) != 1
        or "pass2" in report["modes"]
    ):
        raise ValueError("A matching single-mode live trace and pack are required")
    beam = {"greedy": 1, "beam3": 3, "beam8": 8}[next(iter(report["modes"]))]
    v2 = report["kernels"].get("v2", {})
    if (not v2 or meta["d_model"] % 32) and digest(root / "metal_weights.bin") != meta["metal"][
        "weight_sha256"
    ]:
        raise ValueError("Incorrect packed weights")
    rows = projected_rows(meta, root, engine_version=2 if v2 else 1)
    if rows != v2.get("projected_vocab_rows", meta["vocab_size"]):
        raise ValueError("Trace projection count mismatch")
    cache = v2.get("kv_cache", "fp16")
    # Benchmark timing excludes final calls and any call with no newly
    # ingested data after the neural capacity has been reached.
    capacity = meta["max_source_positions"] - meta["prefix_sink_bins"]
    lengths = [
        end + meta["prefix_sink_bins"]
        for turn in report["trials"]
        for end in range(16, min(turn["bins"], capacity + 1), 16)
    ]
    if len(trace) != len(lengths) or len(trace) != work["full_chunk"]["count"]:
        raise ValueError("Incomplete live trace")
    counts, totals = Counter(), {}
    launch, parents, dispatches = Counter(), 0, 0
    wall, gpu = [], []

    def check(stage, expected, observed):
        if expected != observed:
            raise ValueError(f"Incorrect traced {stage} operands")
        counts[stage] += 1
        totals.setdefault(stage, Counter()).update(expected)

    offers, hits = Counter(), Counter()
    for length, event in zip(lengths, trace, strict=True):
        proposed = {k: event[k] for k in DRAFTS if k in event}
        if tuple(proposed) != DRAFTS[: len(proposed)]:
            raise ValueError("Noncontiguous trace draft levels")
        for name, flag in proposed.items():
            if type(flag) is not bool or beam != 3 or length <= 16 + meta["prefix_sink_bins"]:
                raise ValueError("Invalid trace draft")
            offers[name] += 1
            hits[name] += int(flag)
        prefix = event["prefix"]
        active = [step["parents"] for step in event["expansion"]]
        skipped = event["closed"] and v2.get("ctc_gated", False)
        if (
            event["visible"] != length
            or type(prefix) is not int
            or type(event["closed"]) is not bool
            or prefix < 0
            or (prefix == 0) != skipped
            or ("prefill" in event) == skipped
            or (skipped and (proposed or active or event["forced"]))
            or event["beam"] != (0 if skipped else beam)
            or (beam != 3 and any(n != beam for n in active))
            or not event["commands"]
            or not math.isfinite(event["wall_ms"])
            or event["wall_ms"] < 0
        ):
            raise ValueError("Invalid live trace geometry")
        common = {"visible": length, "beam": beam, "cache": cache, "vocab_rows": rows}
        costs = operands(
            meta,
            prefix=max(prefix, 1),
            steps=len(active),
            active_rows=active if beam == 3 else None,
            **proposed,
            **common,
        )
        check("encoder", costs["encoder"], event["encoder"])
        total = Counter(costs["encoder"])
        if prefix:
            check("prefill", costs["prefill"], event["prefill"])
            total.update(costs["prefill"])
        for step, item in zip(costs["expansion"], event["expansion"], strict=True):
            check("expansion", step, item["cost"])
            total.update(step)
            parents += item["parents"]
            dispatches += item["dispatches"]
        for tail in event["forced"]:
            cost = operands(meta, prefix=tail["tokens"], projected=tail["projected"], steps=0, **common)[
                "prefill"
            ]
            check("forced", cost, tail["cost"])
            total.update(cost)
        check("full_chunk", dict(total), event["full_chunk"])
        check("silent_chunk" if event["closed"] else "active_chunk", dict(total), event["full_chunk"])
        commands = event["commands"]
        for command in commands:
            _validate_launches(command)
            if command["submissions"] != 1:
                raise ValueError("Expected individual command buffers")
            launch.update(command)
        indirect = any(c["indirect_ranges"] for c in commands)
        if proposed and not indirect:
            raise ValueError("Missing trace draft commands")
        if indirect:
            # The prompt is direct. Each nonempty range executes exactly
            # one expansion, including a retry after a failed proposal.
            # The three recorded parent counts have equal program lengths.
            widths = [step["dispatches"] for step in event["expansion"]]
            if len(set(widths)) > 1 or any(type(n) is not int or n <= 0 for n in widths):
                raise ValueError("Invalid trace expansion width")
            issued = 0
            for command in commands:
                n = command["indirect_ranges"] - command["empty_ranges"]
                if command["indirect_dispatches"] != sum(widths[issued : issued + n]):
                    raise ValueError("Inconsistent trace indirect dispatches")
                issued += n
            if issued != len(active):
                raise ValueError("Inconsistent trace expansion count")
        if skipped and (len(commands) != 1 or commands[0]["indirect_ranges"]):
            raise ValueError("Closed gate submitted decoder work")
        wall.append(event["wall_ms"])
        gpu.append(sum(cmd["gpu_ms"] for cmd in commands))

    for name in DRAFTS:
        expected = {"attempted": offers[name], "accepted": hits[name]} if offers[name] else {}
        if work.get(name + "s", {}) != expected:
            raise ValueError("Inconsistent trace draft counts")
    for name in ("full_chunk", "encoder", "prefill", "expansion", "forced", "active_chunk", "silent_chunk"):
        measured = work.get(name, {})
        if counts[name] != measured.get("count", 0):
            raise ValueError("Trace count mismatch for " + name)
        for key, expected in totals.get(name, {}).items():
            actual = measured["operands"][key] if key == "kv_write_bytes" else measured[key]["total"]
            if actual != expected:
                raise ValueError(f"Trace {name} {key} mismatch")
    for key, value in (("expansion_rows", parents), ("expansion_dispatches", dispatches)):
        if value != work.get(key, {}).get("total", 0):
            raise ValueError("Inconsistent trace expansion counts")
    distribution = work["full_chunk_launches"]
    if any(not math.isclose(launch[k], v, rel_tol=1e-10) for k, v in distribution["totals"].items()):
        raise ValueError("Inconsistent trace launch counts")
    for series, summary in ((wall, report["latency_ms"]["full_chunk"]), (gpu, distribution["gpu_ms"])):
        series.sort()
        for p in (50, 95, 99):
            x = (len(series) - 1) * (p / 100)
            a, b = series[int(x)], series[math.ceil(x)]
            if not math.isclose(a + (b - a) * (x - int(x)), summary[f"p{p}"], rel_tol=1e-10):
                raise ValueError("Incorrect trace timing percentiles")
    return {"verified_counts": dict(counts), "verified_commands": launch["submissions"]}


def _revision_widths(turns, beam, budget, trace):
    """Recover the number of expansions which actually ran, including losing paths."""
    if type(beam) is not int or beam not in (1, 3) or type(budget) is not int or budget < 1:
        raise ValueError("Invalid native revision search")
    if beam == 1:
        if trace is not None:
            raise ValueError("Unexpected beam trace for greedy revision")
    elif not isinstance(trace, list) or len(trace) != len(turns):
        raise ValueError("Missing per-turn parent counts for beam-three revision")
    for i, turn in enumerate(turns):
        if turn["revision_fallback"]:
            raise ValueError("A fallback is not a native revision")
        size = len(turn["ids"])
        if size > budget:
            raise ValueError("Revision exceeded its token budget")
        # The prompt makes the first decision. An exhausted budget has no
        # subsequent stop decision. A losing beam can outlive the winner.
        required = min(size, budget - 1)
        active = [1] * required if beam == 1 else trace[i]
        if (
            not isinstance(active, list)
            or not required <= len(active) < budget
            or any(type(n) is not int or not 1 <= n <= beam for n in active)
        ):
            raise ValueError("Invalid revision expansion widths")
        yield active


def _draft_inputs(report, turns, checks):
    """Only completed beam-three results from the same run can seed verification."""
    if checks is None:
        return [(0, False)] * len(turns)
    live = [t for t in report["trials"] if t["mode"] == "beam3"]
    if len(live) != len(turns) or len(checks) != len(turns):
        raise ValueError("Missing paired beam-three draft")
    result = []
    for prior, turn, accepted in zip(live, turns, checks, strict=True):
        size = len(prior["ids"])
        if (
            any(prior[k] != turn[k] for k in ("trial", "bins", "day"))
            or prior["revision_fallback"]
            or (accepted is not None and (type(accepted) is not bool or not 0 < size < report["max_tokens"]))
            or (accepted and prior["ids"] != turn["ids"])
        ):
            raise ValueError("Invalid or unpaired live draft")
        result.append((size if accepted is not None else 0, bool(accepted)))
    return result


def _verified_rows(proposal, output, prefix, used, accepted):
    """Recover all evaluated decisions against the same greedy prefix."""
    if type(prefix) is not int or not 1 <= prefix <= 5 or not proposal or type(accepted) is not bool:
        raise ValueError("Invalid revision prefix or proposal")
    offered = min(len(proposal), 16 - prefix)
    common = 0
    for left, right in zip(proposal[:offered], output):
        if left != right:
            break
        common += 1
    # The next row is either EOS or a newly selected lexical token.
    if (
        type(used) is not int
        or used != common + 1
        or accepted != (len(proposal) == offered and proposal == output)
    ):
        raise ValueError("Invalid revision continuation boundary")
    return offered


def verify_revision(report, root):
    """Recount native Pass-2 turns from the pack, lengths and observed search geometry."""
    from collections import Counter

    work = checked_work(report)
    manifest = json.loads((root / "bundle_manifest.json").read_bytes())
    if (
        "revision" not in work
        or manifest["arch_variant"] != "metal"
        or report["kernels"].get("v2", {}).get("fp32_preprocess", False)
        != (manifest.get("day_affines", {}).get("dtype") == "<f4")
        or any(manifest[k] != report[k] for k in IDENTITY + ("quant", "split"))
        or manifest["metal"]["weight_sha256"] != report["kernels"]["weight_sha256"]
    ):
        raise ValueError("A matching native revision run and pack are required")
    rows = projected_rows(manifest, root)
    meta = json.loads((root / "tokenizer_meta.json").read_bytes())
    prefix = len(meta["prefix_tokens"])
    v2 = report["kernels"]["v2"]
    if rows != v2["projected_vocab_rows"]:
        raise ValueError("Inconsistent classifier projection count")
    counts, totals = Counter(), {}
    previous = 0
    turns = [t for t in report["trials"] if t["mode"] == "pass2"]
    reuse = v2.get("reuse_frontend", False)
    if type(reuse) is not bool:
        raise ValueError("Invalid revision frontend reuse setting")
    if reuse:
        # The recorded turn can include up to one final flush. Every
        # retained page holds 128 mode-independent FP32 embeddings.
        live = [t for t in report["trials"] if t["mode"] == "beam3"]
        if len(live) != len(turns) or any(
            a[k] != b[k] for a, b in zip(live, turns, strict=True) for k in ("trial", "day", "bins")
        ):
            raise ValueError("Frontend reuse needs the same live turns")
        limit = manifest["neural_capacity"]
        frames = max(min(t["bins"] + report["final_flush_bins"], limit) for t in turns)
        needed = (frames + 127) // 128 * 128 * manifest["d_model"] * 4
        if v2.get("peak_entry_bytes") != needed:
            raise ValueError("Invalid frontend entry cache footprint")
    beam = v2.get("revision_beam", 1)
    widths = _revision_widths(turns, beam, report["max_tokens"], work.get("revision_beam3_rows"))
    drafts = _draft_inputs(report, turns, work.get("revision_draft_checks"))
    continuations = work.get("revision_draft_rows")
    live = [t for t in report["trials"] if t["mode"] == "beam3"]
    for i, (turn, active, (draft, accepted)) in enumerate(zip(turns, widths, drafts, strict=True)):
        used = 0 if continuations is None else continuations[i]
        if used:
            draft = _verified_rows(live[i]["ids"], turn["ids"], prefix, used, accepted)
        geometry = {
            "visible": 0,
            "beam": beam,
            "cache": v2["kv_cache"],
            "vocab_rows": rows,
            "revision_bins": turn["bins"],
            "previous_revision_bins": 0 if reuse else previous,
            "reuse_frontend": reuse,
            "direct_revision_kv": v2.get("direct_revision_kv", False),
        }
        previous = max(previous, turn["bins"])
        if accepted:
            active = []
        ops = operands(
            manifest, **geometry, prefix=prefix, steps=len(active), active_rows=active if beam == 3 else None
        )
        stages = [("encoder", ops["encoder"])]
        if draft:
            batch = operands(manifest, **geometry, prefix=prefix + draft, steps=0, projected=draft + 1)
            stages.append(("verification", batch["prefill"]))
        if not accepted:
            if not used:
                stages.append(("prefill", ops["prefill"]))
            stages.extend(("expansion", item) for item in ops["expansion"][max(0, used - 1) :])
        total = Counter()
        for stage, item in stages:
            counts[stage] += 1
            totals.setdefault(stage, Counter()).update(item)
            total.update(item)
        counts["turn"] += 1
        totals.setdefault("turn", Counter()).update(total)
    if set(totals) != set(work["revision"]):
        raise ValueError("Unexpected revision stages")
    for name, values in totals.items():
        measured = work["revision"][name]
        if counts[name] != measured["count"]:
            raise ValueError("Revision count mismatch for " + name)
        for key, expected in values.items():
            actual = measured["operands"][key] if key == "kv_write_bytes" else measured[key]["total"]
            if actual != expected:
                raise ValueError(f"Revision {name} {key} mismatch, measured {actual}, expected {expected}")
    return {"verified_counts": dict(counts), "largest_turn_bins": previous}


def _wake_sensitivity(settings, probabilities):
    """Replay wake decisions on one shadow run, without decoding or predicting WER."""
    import numpy as np

    trace = _gate_trace(settings)
    if settings["ctc_gated"] or trace is None or settings["ctc_threshold"] is None:
        raise ValueError("Expected an ungated CTC shadow run with --trace-work")
    mask, digests = trace
    # MetalGateAudit hashes a little-endian UInt64 length followed by each ID.
    empty = hashlib.sha256(bytes(8)).digest()
    events = np.asarray(
        [[digests[i + j : i + j + 32] != empty for j in (0, 64, 96)] for i in range(0, len(digests), 128)],
        dtype=np.bool_,
    )
    if not len(mask) or sum(len(p) // 16 for p in probabilities) != len(mask):
        raise ValueError("Unpaired CTC window sweep")
    results = []
    for threshold in (1 / 2048, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.35):
        counts = []
        for p in probabilities:
            # At an arrival only the last two quanta enter the wake rule.
            bins = np.cumsum(p >= np.float32(threshold))[15::16]
            bins[2:] = bins[2:] - bins[:-2]
            counts.append(bins)
        for hits in (1, 2):
            opened = np.concatenate([np.maximum.accumulate(bins >= hits) for bins in counts])
            ids, display, commit = events[~opened].sum(axis=0)
            results.append(
                {
                    "nonblank_threshold": threshold,
                    "hits": hits,
                    "closed": int((~opened).sum()),
                    "nonempty_ids": int(ids),
                    "nonempty_display": int(display),
                    "nonempty_commit": int(commit),
                }
            )
    return results


def _alignment_spans(path, report):
    """Read only validation timing arrays from a matching historical alignment archive."""
    import numpy as np

    meta = json.loads(path.read_bytes())
    archive = path.with_suffix(".npz")
    if (
        report["is_architecture_stub"]
        or meta.get("format") != "historical_word_alignments_v1"
        or meta.get("scope") != "past_only_from_scratch"
        or meta.get("init") != "none"
        or not report["val_index_sha256"]
        or meta["manifest"]["val_index_sha256"] != report["val_index_sha256"]
        or meta.get("npz_sha256") != digest(archive)
    ):
        raise ValueError("Unpaired validation word alignments")
    with np.load(archive, allow_pickle=False) as data:
        trials, days, bins = (data["val/" + name] for name in ("trial_ids", "days", "n_bins"))
        spans = data["val/word_intervals_ms"]
        offsets = data["val/word_intervals_offsets"]
        valid = data["val/word_intervals_valid"]
    n = trials.size
    if (
        any(a.dtype.kind != "i" for a in (trials, days, bins, spans, offsets))
        or valid.dtype.kind != "b"
        or any(a.shape != (n,) for a in (trials, days, bins, valid))
        or len(set(trials.tolist())) != n
        or np.any(trials < 0)
        or np.any(bins <= 0)
        or spans.ndim != 2
        or spans.shape[1] != 2
        or offsets.shape != (n + 1,)
        or offsets[0] != 0
        or offsets[-1] != len(spans)
        or np.any(offsets[1:] < offsets[:-1])
    ):
        raise ValueError("Malformed validation word intervals")
    windows = {}
    for i, tid in enumerate(trials):
        interval = None
        if valid[i]:
            iv = spans[offsets[i] : offsets[i + 1]]
            if (
                not len(iv)
                or iv[0, 0] < 0
                or iv[-1, 1] > int(bins[i]) * 20
                or np.any(iv[:, 0] >= iv[:, 1])
                or np.any(iv[1:] < iv[:-1])
            ):
                raise ValueError("Invalid validation word span")
            interval = (int(iv[0, 0]), int(iv[-1, 1]), len(iv))
        windows[int(tid)] = (int(days[i]), int(bins[i]), interval)
    return meta["npz_sha256"], windows


def _aligned_gate(report, path, segments, decisions):
    """Describe an already verified wake mask. Word times never enter live inference."""
    import numpy as np

    sha, windows = _alignment_spans(path, report)
    trace = report["kernels"]["v2"]["work"].get("live_trace")
    if trace is not None and len(trace) != len(decisions):
        raise ValueError("Incomplete aligned gate trace")
    labels = ("before_first_word", "overlaps_word_span", "after_last_word", "unaligned")
    phases = {key: {"chunks": 0, "closed": 0} for key in labels}
    times = {key: [] for key in labels}
    cursor = aligned = closed_on_speech = 0
    wake = []
    for row, count in segments:
        index = windows.get(row["trial"])
        if index is None or index[:2] != (row["day"], row["bins"]):
            raise ValueError("Unpaired alignment day or duration")
        span = index[2]
        mask = decisions[cursor : cursor + count]
        if span:
            start, end, words = span
            if words != row["reference_words"]:
                raise ValueError("Alignment word count mismatch")
            aligned += 1
            if 1 in mask:
                wake.append(320 * (mask.index(1) + 1) - start)
        skipped = False
        for i, opened in enumerate(mask):
            stop = (i + 1) * 320
            if not span:
                label = "unaligned"
            elif stop <= start:
                label = "before_first_word"
            elif stop - 320 >= end:
                label = "after_last_word"
            else:
                label = "overlaps_word_span"
                skipped |= not opened
            phases[label]["chunks"] += 1
            phases[label]["closed"] += 1 - opened
            if trace is not None:
                item = trace[cursor + i]
                if item.get("closed") is not bool(1 - opened) or not item.get("commands"):
                    raise ValueError("Unpaired aligned gate trace")
                gpu = sum(cmd["gpu_ms"] for cmd in item["commands"])
                wall = item["wall_ms"]
                if not all(math.isfinite(x) and x >= 0 for x in (wall, gpu)):
                    raise ValueError("Invalid aligned gate timing")
                times[label].append((wall, gpu))
        cursor += count
        closed_on_speech += skipped

    def quantiles(values):
        p50, p95, p99 = np.percentile(values, (50, 95, 99)).tolist()
        return {"count": len(values), "p50": p50, "p95": p95, "p99": p99}

    for label, values in times.items():
        if values:
            wall, gpu = zip(*values)
            phases[label].update(wall_ms=quantiles(wall), gpu_ms=quantiles(gpu))
    return {
        "alignment_sha256": sha,
        "aligned_recordings": aligned,
        "unaligned_recordings": len(segments) - aligned,
        "closed_during_word_span": closed_on_speech,
        "no_open_full_chunk": aligned - len(wake),
        "open_by_first_word": sum(x <= 0 for x in wake),
        "first_open_minus_word_onset_ms": quantiles(wake) if wake else None,
        "phases": phases,
    }


def verify_gate(report, probes, *, sweep=False, alignments=None):
    """Reconstruct full-quantum wake decisions independently of the Swift gate.

    Use the measured model's ungated CTC probes, before any text operations.
    Exclude unmeasured calls after capacity and the final flush. Revision
    requests are outside this comparison.
    """
    import numpy as np

    validate(report)
    kernels = report["kernels"]
    settings = kernels["v2"]
    minimum = _ctc_min_frames(settings)
    threshold = np.float32(settings["ctc_threshold"])
    if (
        not 0 < threshold <= 1
        or not set(report["modes"]) - {"pass2"}
        or any(row.get("revision_fallback") for row in report["trials"])
    ):
        raise ValueError("Expected live CTC decisions with no revision fallback")
    masks = {}
    probabilities = []
    segments = []
    for row in report["trials"]:
        if row["mode"] == "pass2":
            continue
        trial = row["trial"]
        directory = probes if (probes / "probe.json").is_file() else probes / f"trial_{trial}"
        meta = json.loads((directory / "probe.json").read_bytes())
        if (
            meta["split"] != "val"
            or meta["trial"] != trial
            or meta["day"] != row["day"]
            or meta["bins"] != row["bins"] + report["final_flush_bins"]
            or meta["kv_cache"] != settings["kv_cache"]
            or meta.get("fp32_preprocess", False) != settings.get("fp32_preprocess", False)
            or meta["weight_sha256"] != kernels["weight_sha256"]
            or any(meta[k] != report[k] for k in ("checkpoint_sha256", "val_index_sha256", "quant"))
        ):
            raise ValueError("Unpaired CTC probe")
        blanks = np.fromfile(directory / "blank.f32", dtype="<f4")
        if len(blanks) != meta["bins"] or not ((0 <= blanks) & (blanks <= 1)).all():
            raise ValueError("Invalid CTC blank trace")
        hits = 1 - blanks >= threshold
        awake = False
        mask = masks.setdefault(row["mode"], bytearray())
        capacity = meta.get("neural_capacity", 32768)
        if type(capacity) is not int or not 16 <= capacity <= 32768:
            raise ValueError("Invalid CTC probe capacity")
        if sweep:
            probabilities.append(1 - blanks[: min(row["bins"] - 1, capacity)])
        ends = range(16, min(row["bins"], capacity + 1), 16)
        segments.append((row, len(ends)))
        for end in ends:
            awake = awake or np.count_nonzero(hits[max(0, end - 32) : end]) >= minimum
            mask.append(int(awake))
    # The Swift runner replays each mode over the whole cohort. The wake
    # sequence depends only on the encoder, so it must agree across modes.
    if len({bytes(mask) for mask in masks.values()}) != 1:
        raise ValueError("CTC decisions differ by beam width")
    decisions = b"".join(masks.values())
    digest = hashlib.sha256(decisions).hexdigest()
    silent = decisions.count(0)
    if (
        len(decisions) != report["latency_ms"]["full_chunk"]["count"]
        or digest != settings["wake_mask_sha256"]
        or silent != settings.get("silent", {}).get("full_chunk_ms", {}).get("count", 0)
        or settings["gated_arrivals"] != (silent if settings["ctc_gated"] else 0)
    ):
        raise ValueError("Wake mask disagrees with the causal CTC traces")
    result = {"wake_mask_sha256": digest, "full_chunks": len(decisions), "silent_chunks": silent}
    if alignments:
        if len(masks) != 1:
            raise ValueError("Gate alignments require one live mode")
        result["word_timing"] = _aligned_gate(report, alignments, segments, decisions)
    if sweep:
        if len(masks) != 1:
            raise ValueError("The gate sweep requires one shadow mode")
        result["sensitivity"] = _wake_sensitivity(settings, probabilities)
    return result


def extract(report):
    work = dict(checked_work(report))
    # Keep ordered traces local. Paired reports contain summary statistics only.
    work.pop("live_trace", None)
    work.pop("revision_beam3_rows", None)
    draft_checks = work.pop("revision_draft_checks", None)
    draft_rows = work.pop("revision_draft_rows", None)
    kernels = report["kernels"]
    v2 = kernels.get("v2", {})
    if work.get("active_chunk") == work.get("full_chunk"):
        work.pop("active_chunk", None)
    result = {
        "quant": report["quant"],
        "kv_cache": v2.get("kv_cache", "fp16"),
        "weight_sha256": kernels["weight_sha256"],
        "weight_bytes": kernels["weight_bytes"],
        # The meter samples the OS high-water mark again after the top-level
        # snapshot. Aggregating timing arrays can grow the footprint in between.
        "process_peak_bytes": work.get(
            "process_peak_phys_footprint_bytes", round(report["process_peak_phys_footprint_mb"] * 1e6)
        ),
        "metal_allocated_bytes": kernels["metal_allocated_bytes"],
        "search_submissions": kernels["search_submissions"],
        "autoregressive_steps": kernels["autoregressive_steps"],
        "steps_per_submission": kernels["steps_per_submission"],
        "live_arrivals": report["live_chunks_measured"],
        "over_320ms": report["chunks_over_320ms"],
        "initial_thermal_state": report["initial_thermal_state"],
        "max_thermal_state": report["max_thermal_state"],
        "low_power_mode": report["low_power_mode"],
        "task_work": report["task_work"],
        "wall_ms": {k: v for k, v in report["latency_ms"].items() if v["count"]},
        "gpu_ms": {k: v for k, v in kernels["gpu_ms"].items() if v["count"]},
        "work": work,
    }
    for k in (
        "fp32_preprocess",
        "requested_gpu_search",
        "requested_beam_draft",
        "source_page_bins",
        "projected_vocab_rows",
        "encoder_kv_bytes",
        "cross_kv_bytes",
        "source_capacity",
        "self_capacity",
        "scratch_bytes",
        "ctc_threshold",
        "ctc_gated",
        "wake_mask_sha256",
        "gate_audit",
        "gated_arrivals",
        "indirect_searches",
        "indirect_steps",
        "indirect_program_builds",
        "indirect_program_resizes",
        "indirect_commands_encoded",
        "trimmed_source_bytes",
        "trimmed_turns",
        "active",
        "silent",
        "revision_beam",
        "direct_revision_kv",
        "revision_encoder_ms",
        "reuse_frontend",
        "peak_entry_bytes",
    ):
        if k in v2 and (k != "revision_encoder_ms" or v2[k]["count"]):
            result[k] = v2[k]
    if not report["is_architecture_stub"]:
        result["modes"] = report["modes"]
    if "ctc_threshold" in result:
        result["ctc_min_frames"] = _ctc_min_frames(report["kernels"]["v2"])
    if "gate_audit" in result:
        result["gate_audit"] = {k: v for k, v in result["gate_audit"].items() if k != "arrival_digests"}
    if draft_checks is not None:
        result["revision_drafts"] = {
            "verified": sum(item is not None for item in draft_checks),
            "accepted": sum(item is True for item in draft_checks),
            "decoded_again": sum(item is False for item in draft_checks) if draft_rows is None else 0,
        }
        if draft_rows is not None:
            result["revision_drafts"]["decisions_reused"] = sum(draft_rows)
            result["revision_drafts"]["expansions_replaced"] = sum(max(0, n - 1) for n in draft_rows)
    return result


def paired(reports):
    """The first report is the baseline. Rows must match before aggregation."""
    if not reports:
        raise ValueError("Expected at least one report")
    first, baseline = next(iter(reports.items()))
    records = {}
    wake = None
    for label, report in reports.items():
        aggregate = extract(report)
        if label != first:
            aggregate["paired_to_baseline"] = compare(baseline, report)["trials"]
        if "wake_mask_sha256" in aggregate:
            identity = tuple(
                aggregate[k]
                for k in (
                    "weight_sha256",
                    "kv_cache",
                    "ctc_threshold",
                    "ctc_min_frames",
                    "wake_mask_sha256",
                )
            )
            if wake is not None and wake != identity:
                raise ValueError("Unpaired gate thresholds, weights or decisions")
            wake = identity
        if label != first and "gate_audit" in aggregate and "gate_audit" in records[first]:
            left, right = records[first]["gate_audit"], aggregate["gate_audit"]
            aggregate["gate_outputs_equal_to_baseline"] = {
                key: left[key + "_sha256"] == right[key + "_sha256"]
                for key in ("hypothesis", "display", "committed")
            }
            changes = _gate_changes(
                baseline["kernels"]["v2"],
                report["kernels"]["v2"],
                aggregate["gate_outputs_equal_to_baseline"],
            )
            if changes is not None:
                aggregate["gate_output_changes"] = changes
        records[label] = aggregate
    protocol = {k: baseline[k] for k in IDENTITY + PROTOCOL}
    return {"split": "val", "protocol": protocol, "baseline": first, "runs": records}


def compare_pacing(reports):
    """Isolate the arrival schedule on identical live search and model work."""
    if len(reports) != 2:
        raise ValueError("Expected one unpaced report followed by one paced report")
    left, right = reports.values()
    if (left["pacing_mode"], right["pacing_mode"]) != ("unpaced_compute", "real_time_paced"):
        raise ValueError("Expected unpaced_compute followed by real_time_paced")
    if len(left["modes"]) != 1 or "pass2" in left["modes"]:
        raise ValueError("Use one live mode for a pacing comparison")
    rows = {k: extract(report) for k, report in reports.items()}
    fields = (*IDENTITY, *PROTOCOL, "arch_variant", "compute_units", "low_power_mode")
    protocol = {k: left[k] for k in fields if k != "pacing_mode"}
    if any(right[k] != v for k, v in protocol.items()) or left["trials"] != right["trials"]:
        raise ValueError("Pacing comparison requires identical recorded inputs, policy and outputs")

    def invariant(row):
        # Include every recorded work distribution, including launch counts.
        # Durations and sampled allocation are outcomes of the two runs.
        work = {}
        for k, stats in row["work"].items():
            if k in ("sampled_peak_allocated_bytes", "process_peak_phys_footprint_bytes"):
                continue
            if k.endswith("_launches"):
                stats = {name: value for name, value in stats.items() if name != "gpu_ms"}
                if "totals" in stats:
                    stats["totals"] = {
                        name: value for name, value in stats["totals"].items() if name != "gpu_ms"
                    }
            work[k] = stats
        return work, {
            k: row.get(k)
            for k in (
                "quant",
                "weight_sha256",
                "weight_bytes",
                "fp32_preprocess",
                "kv_cache",
                "requested_gpu_search",
                "requested_beam_draft",
                "steps_per_submission",
                "live_arrivals",
                "autoregressive_steps",
                "search_submissions",
                "ctc_threshold",
                "ctc_min_frames",
                "ctc_gated",
                "wake_mask_sha256",
                "gate_audit",
            )
        }

    unpaced, paced = rows.values()
    if invariant(unpaced) != invariant(paced):
        raise ValueError("Mismatched search settings, work counts or decisions across schedules")
    for k, row in rows.items():
        row["pacing_mode"] = reports[k]["pacing_mode"]
        row["max_wakeup_jitter_ms"] = reports[k].get("max_wakeup_jitter_ms")
    return {
        "split": "val",
        "protocol": protocol,
        "baseline": next(iter(rows)),
        "matched_full_chunks": unpaced["work"]["full_chunk"]["count"],
        "matched_transcripts": len(left["trials"]),
        "runs": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-only", action="store_true", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path)
    source.add_argument("--run", action="append", metavar="LABEL=REPORT")
    parser.add_argument(
        "--compare-pacing",
        action="store_true",
        help="Require matching outputs and work across two --run inputs, unpaced then paced",
    )
    parser.add_argument("--visible", type=int, default=516)
    parser.add_argument(
        "--revision-reuse", action="store_true", help="Exclude frontend work saved from live arrivals"
    )
    parser.add_argument(
        "--direct-revision-kv",
        action="store_true",
        help="Write all decoder cross keys and values in one projection",
    )
    parser.add_argument("--revision-bins", type=int, help="Standalone Pass-2 frames, excluding the prefix")
    parser.add_argument("--prefix", type=int, default=4)
    parser.add_argument("--beam", type=int, default=3)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--active-rows", type=int, nargs="+", help="Parent count per beam-three step")
    parser.add_argument("--kv-cache")
    parser.add_argument("--beam-draft", choices=("accepted", "miss"), help="Live prompt proposal outcome")
    for name in DRAFTS[1:]:
        parser.add_argument(
            "--" + name.replace("_", "-"), choices=("accepted", "miss"), help="Expansion outcome"
        )
    parser.add_argument(
        "--query-tiles",
        action="store_true",
        help="Count query-tile payloads and dot products, including padding",
    )
    parser.add_argument(
        "--gate-sweep",
        action="store_true",
        help="Count nonempty shadow outputs on arrivals that alternate CTC thresholds would skip",
    )
    parser.add_argument("--gate-probes", type=Path, help="Check wake masks against ungated CTC traces")
    parser.add_argument(
        "--gate-alignments",
        type=Path,
        help="After verifying the gate, compare full arrivals to historical validation word timings (.json)",
    )
    parser.add_argument("--revision-pack", type=Path, help="Reconstruct native revision work for each run")
    parser.add_argument(
        "--trace-pack", type=Path, help="Reconstruct each full arrival and expansion from --trace-work"
    )
    args = parser.parse_args()
    if args.compare_pacing and not args.run:
        parser.error("Use --compare-pacing with two --run inputs")
    if (args.gate_sweep or args.gate_alignments) and not args.gate_probes:
        parser.error("Use --gate-probes with --gate-sweep or --gate-alignments")
    if args.query_tiles and not args.trace_pack:
        parser.error("Query tile counts require --trace-pack and a live trace")
    if (args.gate_probes or args.revision_pack or args.trace_pack) and not args.run:
        parser.error("Probe, trace and revision checks require a run")
    if (args.revision_reuse or args.direct_revision_kv) and (not args.manifest or args.revision_bins is None):
        parser.error("Revision options require a manifest and an arrived turn length")
    offers = {name: getattr(args, name) == "accepted" for name in DRAFTS if getattr(args, name)}
    if offers and not args.manifest:
        parser.error("Set a beam draft outcome only when calculating work from a manifest")
    if tuple(offers) != DRAFTS[: len(offers)]:
        parser.error("A deeper draft requires every preceding draft")
    if args.manifest:
        manifest = json.loads(args.manifest.read_text())
        result = operands(
            manifest,
            vocab_rows=projected_rows(manifest, args.manifest.parent),
            visible=args.visible,
            prefix=args.prefix,
            beam=args.beam,
            steps=args.steps,
            active_rows=args.active_rows,
            cache=args.kv_cache,
            **offers,
            revision_bins=args.revision_bins,
            reuse_frontend=args.revision_reuse,
            direct_revision_kv=args.direct_revision_kv,
        )
    else:
        paths = {}
        for item in args.run:
            name, sep, path = item.partition("=")
            if not sep or not name or not path or name in paths:
                parser.error("Expected a unique label and report path for each --run")
            paths[name] = Path(path)
        reports = {k: json.loads(v.read_text()) for k, v in paths.items()}
        result = compare_pacing(reports) if args.compare_pacing else paired(reports)
        if args.trace_pack:
            result["trace_checks"] = {k: verify_trace(r, args.trace_pack) for k, r in reports.items()}
        if args.query_tiles:
            meta = json.loads((args.trace_pack / "bundle_manifest.json").read_bytes())
            result["query_tiles"] = {}
            for label, report in reports.items():
                v2 = report["kernels"].get("v2", {})
                result["query_tiles"][label] = _attention_tiles(
                    meta, checked_work(report)["live_trace"], cache=v2.get("kv_cache", "fp16"), v1=not v2
                )
        if args.revision_pack:
            result["revision_checks"] = {
                k: verify_revision(r, args.revision_pack) for k, r in reports.items()
            }
        if args.gate_probes:
            gated = [r for r in reports.values() if "ctc_threshold" in r["kernels"].get("v2", {})]
            if not gated:
                parser.error("No CTC-gated or shadow runs")
            result["ctc_trace_checks"] = [
                verify_gate(r, args.gate_probes, sweep=args.gate_sweep, alignments=args.gate_alignments)
                for r in gated
            ]
        for name, path in paths.items():
            result["runs"][name]["report_sha256"] = digest(path)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
