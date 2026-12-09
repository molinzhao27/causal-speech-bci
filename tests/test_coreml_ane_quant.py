"""iOS 18 CPU execution, byte-level packing and matched validation-only weight simulation."""
import hashlib
from functools import partial
import json
import math
from pathlib import Path
import re
import struct
import warnings

import coremltools as ct
from coremltools.converters.mil.frontend.milproto.load import load
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.proto import MIL_pb2
import numpy as np
import pytest
import torch

from test_coreml_ane_v2d import ane, fixture, ROOT
from bit_experiments import coreml_ane_quant as q


MODES = ("w8", "w6_lut", "w6_mixed", "w4_mixed", "w4_lut", "w4_linear")


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    n = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(n)


def test_grouped_palette_repeatability_and_fallback():
    rng = np.random.default_rng(17)
    weight = rng.normal(size=(28, 48, 1, 3)).astype(np.float16)
    for mode in MODES:
        policy = q._policy(mode)
        name = "network_layers_0_fc1_weight"
        encoding = q._encoding(name, weight.shape, policy)
        a, size = q._simulate(weight, encoding)
        b, _ = q._simulate(weight, encoding)
        assert a.tobytes() == b.tobytes()
        assert encoding.group == (1 if encoding.kind == "lut" else 0)
        metadata = q.quant_metadata(mode)
        if encoding.kind == "lut":
            assert metadata["lut"]["granularity"] == "per_grouped_channel"
            assert metadata["lut"]["group_size"] == 32 and metadata["lut"]["channel_axis"] == 0
            assert metadata["lut"]["enable_per_channel_scale"] is False
            assert q._encoding(name, (64, 64, 1, 1), policy) == q._Encoding("lut", policy.bits, 32, False)
        if encoding.kind == "linear" or policy.mixed:
            assert metadata["linear"] == dict(mode="linear_symmetric", granularity="per_channel",
                                              output_axis=0, block_size=None)
            bits = 8 if policy.mixed else policy.bits
            assert q._encoding("vocabulary_weight", (64, 64, 1, 1), policy) == q._Encoding("linear", bits, 0)
        assert size < weight.nbytes
        assert np.linalg.norm((a-weight).astype(np.float32)) < .2 * np.linalg.norm(weight.astype(np.float32))
        if policy.mixed:
            assert q._encoding("network_ctc_head_1_weight", weight.shape, policy) is None
            for tag in q._SENSITIVE:
                assert q._encoding(tag + "weight", weight.shape, policy).bits == 8
        assert q._encoding("network_norm_weight", (1, 48, 1, 1), policy) is None
        assert q.quant_metadata(mode)["activation_dtype"] == "float16"
    for bits in (4, 6):
        w = np.full((7, 4), -1.25, dtype=np.float16)
        lut, ids = q._group_palette(w, bits)
        np.testing.assert_array_equal(lut[ids], w.ravel())
    assert q._encoding("weight", (2, 3), q._policy("w8")) is None
    marker = object()
    assert q.compress_function_v2(marker, "fp16") is marker
    with pytest.raises(ValueError, match="Unknown"):
        q.compress_function_v2(None, "invalid")
    with pytest.raises(ValueError, match="val_only"):
        q.audit_trial_130(None, None, val_only=False)


def _replay(runtime):
    trial = np.random.default_rng(37).normal(size=(31, 128)).astype(np.float16)
    runtime.reset(2)
    outputs = {}
    for i, chunk in enumerate((trial[:16], trial[16:])):
        for name, value in runtime.causal_step(chunk).items():
            outputs[f"chunk{i}_{name}"] = value.copy()
    for path in ("live", "pass2"):
        if path == "pass2":
            outputs.update(runtime.pass2_bidir(trial))
        prompt = [351, 99, 196]
        outputs[f"{path}_prefill"] = runtime.prefill(prompt)
        outputs[f"{path}_b1"] = runtime.decode_step_b1(289, len(prompt))
        runtime.prefill(prompt)
        outputs[f"{path}_b3"] = runtime.decode_step_b3([17, 111, 333], [0, 0, 0], 3)
        outputs[f"{path}_b3_next"] = runtime.decode_step_b3([205, 301, 78], [2, 0, 2], 4)
    return outputs


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    model = fixture(d=64, heads=8, vocab=384)
    path = tmp_path_factory.mktemp("base")/"models"
    originals = {}
    convert = ane.convert_function

    def record(fn, example):
        originals[fn.name] = convert(fn, example)
        return originals[fn.name]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ane, "convert_function", record)
        ane.export_bundle(model, path, {}, {}, quant="fp16", attn_impl="matmul4d",
                          pass2_bins=32, prefill_len=8, cache_size=32)
    control = _replay(ane.CoreMLV2dRuntime(path, "CPU_ONLY", cpu_state_io=True))
    return model, originals, control


def _ops(spec, name):
    assert spec.mlProgram.functions[name].opset == "CoreML8"
    return next(iter(spec.mlProgram.functions[name].block_specializations.values())).operations


def _shape(tensor):
    return tuple(d.constant.size for d in tensor.dimensions)


def _payload(value, file):
    # A v2 blob header describes exactly one aligned, independently addressable payload.
    tensor = value.type.tensorType
    bits = int(re.search(r"\d+$", MIL_pb2.DataType.Name(tensor.dataType))[0])
    expected = (math.prod(_shape(tensor)) * bits + 7) // 8
    ref = value.blobFileValue
    assert ref.fileName == "@model_path/weights/weight.bin"
    pos = ref.offset
    magic, _, length, start = struct.unpack_from("<IIQQ", file, pos)
    assert magic == 0xDEADBEEF and pos % 64 == 0 and start == pos + 64
    assert expected == length and start+length <= len(file)
    return pos, length, hashlib.sha256(file[start:start+length]).digest()


def _inspect_package(path, names, policy, originals, singles):
    spec = ct.utils.load_spec(str(path))
    file = (path/"Data/com.apple.CoreML/weights/weight.bin").read_bytes()
    offsets = {}
    fingerprints = {}
    shared = []
    for name in names:
        ops = _ops(spec, name)
        single = singles[id(originals[name])]
        weights_file = Path(single.weights_dir)/"weight.bin"
        single_file = weights_file.read_bytes() if name != "ingest_cross_chunk" else b""
        single_ops = {op.outputs[0].name:op for op in _ops(single.get_spec(), "main")
                      if op.type.startswith("constexpr_")}
        # Account for every buffer, including raw FP16 constants and scales.
        for op in ops:
            values = list(op.attributes.values()) + [a.value for args in op.inputs.values()
                                                     for a in args.arguments if a.HasField("value")]
            for val in values:
                if val.HasField("blobFileValue"):
                    pos, size, digest = _payload(val, file)
                    fingerprint = (val.type.tensorType.dataType, size, digest)
                    assert fingerprints.setdefault(fingerprint, pos) == pos
                    if pos in offsets:
                        assert offsets[pos] == size
                    offsets[pos] = size
        compressed = {}
        for op in ops:
            if not op.type.startswith("constexpr_"):
                continue
            output_name = op.outputs[0].name
            assert not output_name.endswith("_palettized_pcs")
            key = output_name.rsplit("_", 1)[0]
            shape = _shape(op.outputs[0].type.tensorType)
            rule = q._encoding(key, shape, policy)
            assert rule is not None
            parts = {}
            if rule.kind == "linear":
                assert op.type == "constexpr_blockwise_shift_scale"
                data_key, table_key = "data", "scale"
                expected_shape = (shape[0], shape[1]//rule.group if rule.group else 1, *(1 for _ in shape[2:]))
                dtype = f"INT{rule.bits}"
            else:
                assert op.type == "constexpr_lut_to_dense"
                data_key, table_key = "indices", "lut"
                expected_shape = (shape[0]//rule.group, *(1 for _ in shape[1:]), 1 << rule.bits, 1)
                dtype = f"UINT{rule.bits}"
            def check_part(source_op, part):
                val = source_op.inputs[part].arguments[0].value
                prior = single_ops[source_op.outputs[0].name].inputs[part].arguments[0].value
                if val.HasField("blobFileValue"):
                    record = _payload(val, file)
                    assert record[1:] == _payload(prior, single_file)[1:]
                    return record
                assert val == prior
                return val.SerializeToString()

            for part in (data_key, table_key):
                val = op.inputs[part].arguments[0].value
                t = val.type.tensorType
                assert _shape(t) == (shape if part == data_key else expected_shape)
                assert MIL_pb2.DataType.Name(t.dataType) == (dtype if part == data_key else "FLOAT16")
                # Small scale arrays may be protobuf literals. Equality of their
                # serialized values is as strict as shared offsets for external blobs.
                parts[part] = check_part(op, part)
            compressed[key] = parts
            if "vocabulary_" in key:
                output = op.outputs[0].name
                children = {other.type for other in ops for inputs in other.inputs.values()
                            for arg in inputs.arguments if arg.name == output}
                assert children == {"gather", "conv"}
        original_ops = _ops(originals[name].get_spec(), "main")
        expected = {v.name for op in original_ops if op.type == "const" for v in op.outputs
                    if q._encoding(v.name, _shape(v.type.tensorType), policy)}
        assert compressed.keys() == expected
        if name != "ingest_cross_chunk":
            shared.append(compressed)

    # The archive header count and final byte exclude orphan or duplicate records.
    assert struct.unpack_from("<II", file) == (len(offsets), 2)
    end = 64
    for pos, size in sorted(offsets.items()):
        assert pos == math.ceil(end / 64) * 64
        end = pos + 64 + size
    assert end == len(file)
    if "prefill" in names:
        assert shared[0] == shared[1] == shared[2]
        shards = [v for k, v in shared[0].items() if "vocabulary_" in k]
        assert len(shards) == 4
        assert len({v.get("indices", v.get("data"))[0] for v in shards}) == 4
    else:
        common = shared[0].keys() & shared[1].keys()
        assert all(shared[0][k] == shared[1][k] for k in common)
        assert any("frontend_down_0_" in k for k in common)
        assert any("frontend_bottleneck_" in k for k in common)
        assert any("cross_k_" in k for k in common)
        assert all("ctc_head" in k for k in shared[0].keys() ^ shared[1].keys())
    return len(file), len(shared[0].keys() & shared[-1].keys())


def _check_simulation(original, compressed, p):
    def program(model):
        spec = model.get_spec()
        return load(spec, spec.specificationVersion, model.weights_dir).functions["main"]
    weights = {op.name: op.outputs[0].val for op in program(original).operations if op.op_type == "const"}
    expected_names = {name for name, w in weights.items() if isinstance(w, np.ndarray) and q._encoding(name, w.shape, p)}
    seen = set()
    for op in program(compressed).operations:
        if op.op_type.startswith("constexpr_"):
            key = op.name.removesuffix("_pcs").rsplit("_", 1)[0]
            w = weights[key]
            enc = q._encoding(key, w.shape, p)
            if enc.channel_scale and not op.name.endswith("_pcs"):
                continue
            seen.add(key)
            expected, _ = q._simulate(w, enc, p.legacy)
            np.testing.assert_array_equal(op.materialized_val_inference(), expected, err_msg=key)
    assert expected_names and seen == expected_names


@pytest.mark.parametrize("mode", ("w8", "w6_lut", "w4_mixed"))
def test_legacy_simulation_matches_per_tensor_coreml_controls(mode):
    from coremltools.optimize import coreml as opt

    # Build the old per-tensor control explicitly. The public exporter now uses
    # per-channel scales and 32-output-channel palettes.
    weights = np.random.default_rng(74).normal(size=(2, 64, 64)).astype(np.float16)

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 64), dtype=types.fp16)], opset_version=ct.target.iOS18)
    def program(x):
        trunk = mb.linear(x=x, weight=mb.const(val=weights[0], name="trunk_weight"))
        return mb.linear(x=trunk, weight=mb.const(val=weights[1], name="vocabulary_weight"))

    original = ct.convert(program, compute_units=ct.ComputeUnit.CPU_ONLY, skip_model_load=True,
                          minimum_deployment_target=ct.target.iOS18)
    compressed = original
    for name in ("trunk_weight", "vocabulary_weight"):
        if mode == "w8" or (mode == "w4_mixed" and name == "vocabulary_weight"):
            config = opt.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_tensor",
                                                 weight_threshold=0)
            convert = opt.linear_quantize_weights
        else:
            bits = 6 if mode == "w6_lut" else 4
            config = opt.OpPalettizerConfig(mode="custom", lut_function=partial(ane._scalar_kmeans, bits=bits),
                                           granularity="per_tensor", weight_threshold=0)
            convert = opt.palettize_weights
        compressed = convert(compressed, config=opt.OptimizationConfig(op_name_configs={name: config}))
    policy = q._audit_policies()["old_" + mode]
    _check_simulation(original, compressed, policy)


def test_w8_channel_audit_alias():
    assert q._audit_policies()["w8_channel"] == q._policy("w8")
    with pytest.raises(ValueError, match="Unknown"):
        q.quant_metadata("w8_channel")


@pytest.fixture(scope="module")
def cpu_grouped_uint4_error():
    # Isolate native CPU support from exporter behavior with a hand-built 1x1
    # convolution, two independent 32-channel palettes and a dense reference.
    rng = np.random.default_rng(74)
    indices = rng.integers(16, size=(64, 64, 1, 1)).astype(types.np_uint4_dtype)
    palettes = rng.normal(size=(2, 16)).astype(np.float16)
    signal = rng.normal(size=(1, 64, 1, 16)).astype(np.float16)

    @mb.program(input_specs=[mb.TensorSpec(shape=signal.shape, dtype=types.fp16)], opset_version=ct.target.iOS18)
    def conv(x):
        weights = mb.constexpr_lut_to_dense(indices=indices, lut=palettes.reshape(2, 1, 1, 1, 16, 1))
        return mb.conv(x=x, weight=weights)

    model = ct.convert(conv, compute_units=ct.ComputeUnit.CPU_ONLY, minimum_deployment_target=ct.target.iOS18)
    assert any(op.type == "constexpr_lut_to_dense" for op in _ops(model.get_spec(), "main"))
    result, = model.predict({"x": signal}).values()
    weights = palettes[np.arange(64)[:, None] // 32, indices[:, :, 0, 0]]
    reference = weights.astype(np.float64) @ signal[0, :, 0, :]
    return np.linalg.norm(result[0, :, 0, :] - reference) / np.linalg.norm(reference)


@pytest.mark.parametrize("mode", MODES)
def test_six_functions_packing_sharing_and_cpu_reference(mode, baseline, tmp_path, monkeypatch, cpu_grouped_uint4_error):
    model, originals, control = baseline
    policy = q._policy(mode)
    monkeypatch.setattr(ane, "convert_function", lambda fn, example: originals[fn.name])
    singles = {}
    export_compress = ane.compress_function
    def compress(single, requested):
        result = export_compress(single, requested)
        singles[id(single)] = result
        return result
    monkeypatch.setattr(ane, "compress_function", compress)
    directory = tmp_path/"bundle"
    ane.export_bundle(model, directory, {}, {}, quant=mode, attn_impl="matmul4d",
                      pass2_bins=32, prefill_len=8, cache_size=32)
    for name in ("causal_step", "prefill"):
        _check_simulation(originals[name], singles[id(originals[name])], policy)
    enc = _inspect_package(directory/ane.ENCODER, ("causal_step", "pass2_bidir"), policy, originals, singles)
    dec = _inspect_package(directory/ane.DECODER, ("prefill", "decode_step_b1", "decode_step_b3", "ingest_cross_chunk"),
                           policy, originals, singles)
    print(f"{mode}: encoder {enc[0]} B/{enc[1]} shared matrices, decoder {dec[0]} B/{dec[1]} shared matrices")
    if policy.trunk == "lut" and policy.bits == 4 and not cpu_grouped_uint4_error < .005:
        from coremltools.optimize.coreml import decompress_weights
        warnings.warn(f"{mode}: independent packed UINT4 CPU convolution had {cpu_grouped_uint4_error:.2%} "
                      "relative error. Testing parity with materialized Core ML weights.", RuntimeWarning)
        monkeypatch.setattr(ane, "compress_function", lambda single, _: decompress_weights(singles[id(single)]))
        directory = tmp_path / "materialized"
        ane.export_bundle(model, directory, {}, {}, quant="fp16", attn_impl="matmul4d",
                          pass2_bins=32, prefill_len=8, cache_size=32)
    runtime = ane.CoreMLV2dRuntime(directory, "CPU_ONLY", cpu_state_io=True)
    outputs = _replay(runtime)
    assert outputs.keys() == control.keys()
    for key, reference in control.items():
        a, b = reference.astype(np.float64).ravel(), outputs[key].astype(np.float64).ravel()
        assert np.isfinite(b).all() and a.shape == b.shape
        relative = np.linalg.norm(a-b) / np.linalg.norm(a)
        limit = {8: .015, 6: .07, 4: .20}[policy.bits]
        assert relative < limit, (mode, key, relative)
        cosine = (a@b)/(np.linalg.norm(a)*np.linalg.norm(b))
        assert cosine > math.sqrt(1 - limit**2), (mode, key, cosine)


def test_real_final_base_validation_trial_130(monkeypatch):
    ckpt = ROOT/"checkpoints/pilot2_causal_l0_v2d_base_s42_final/BEST.pt"
    cache = ROOT/"data/processed/t15_b2t25_cache.h5"
    if not ckpt.is_file() or not cache.is_file():
        pytest.skip("Local final Base checkpoint and T15 validation cache required")
    # The audit's experimental mixed LUT controls use blockwise W8 on sensitive
    # layers. Include the shipping mixed W4 policy with per-channel W8 here.
    policies = {**q._audit_policies(), "w4_mixed": q._policy("w4_mixed")}
    monkeypatch.setattr(q, "_audit_policies", lambda: policies)
    report = q.audit_trial_130(ckpt, cache, val_only=True)
    print(json.dumps(report, sort_keys=True))
    assert min(item["cosine_similarity"] for item in report["reference_vs_native"].values()) > .9999
    assert report["checkpoint_sha256"] == "7f8c1d0b7d08c779105484b7cd7c1b6d92395c0cb782e38249aa68e38d29f07d"
    assert (report["bins"], report["day"], report["prefix"]) == (332, 13, [50257, 50362])
    rows = report["modes"]
    for old, new in (("old_w8", "w8"), ("old_w6_lut", "w6_lut"), ("old_w4_mixed", "w4_mixed")):
        assert rows[new]["weight_rmse"] < rows[old]["weight_rmse"]
        for key in ("hidden", "logits", "pass2_hidden", "pass2_logits"):
            assert rows[new][key]["cosine_similarity"] > rows[old][key]["cosine_similarity"]
    for mode, target in (("w8", .999), ("w6_lut", .999), ("w6_mixed", .999), ("w4_mixed_linear", .995)):
        for key in ("logits", "pass2_logits"):
            assert rows[mode][key]["cosine_similarity"] >= target, (mode, key)
    for candidate in ("w4_mixed_lut", "w4_mixed_lut_g32"):
        assert rows["w4_mixed_linear"]["logits"]["rmse"] < rows[candidate]["logits"]["rmse"]
    for mode, target in (("w8", .999), ("w6_lut", .9975), ("w6_mixed", .9975)):
        for key in ("hidden", "pass2_hidden"):
            assert rows[mode][key]["cosine_similarity"] >= target
    assert rows["vocab_w8"]["hidden"]["max_abs_diff"] == rows["vocab_w6"]["hidden"]["max_abs_diff"] == 0
    for mode in ("vocab_w8", "vocab_w6"):
        assert rows[mode]["logits"]["cosine_similarity"] >= .999
    assert rows["w4_lut_g32"] == rows["w4_lut"]
    assert rows["w8_channel"] == rows["w8"]
    assert rows["w4_lut"]["matrix_payload_bytes"] < rows["w4_lut_g8"]["matrix_payload_bytes"]
