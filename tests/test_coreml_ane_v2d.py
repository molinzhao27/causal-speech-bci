from pathlib import Path

import json

import numpy as np
import pytest
import torch
from torch import nn
from transformers import WhisperConfig, WhisperForConditionalGeneration

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

from bit_experiments import causal_fettuccine_whisper as cw
from bit_experiments import coreml_ane_v2d as ane

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    n = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(n)


def fixture(d=32, layers=1, heads=4, widths=(16, 12, 8, 4), channels=128, length=68, vocab=160, day_ids=(2,)):
    # The default fits four sinks and four complete 16-frame quanta.
    torch.manual_seed(41)
    cfg = WhisperConfig(d_model=d, encoder_layers=layers, decoder_layers=layers, encoder_attention_heads=heads,
        decoder_attention_heads=heads, encoder_ffn_dim=d*4, decoder_ffn_dim=d*4, vocab_size=vocab,
        max_source_positions=length, max_target_positions=128, pad_token_id=0, eos_token_id=1,
        decoder_start_token_id=2, bos_token_id=2)
    model = cw.CausalFettuccineWhisper(WhisperForConditionalGeneration(cfg), widths=widths, in_channels=channels,
        prefix_sink_bins=4, dual_mask_bidir_prob=.15, max_source_positions=length, unet_causal_mode="frame_ln",
        lora_rank=16, day_input_mode="shift_scale_ortho", day_ids=day_ids)
    model.configure("zero_shot", "off")
    with torch.no_grad():
        model.mode_embedding.weight.normal_(std=.1)
        for layer in model.whisper.model.encoder.layers:
            for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.out_proj):
                proj.b.weight.normal_(std=.01)
        adapter = model.day_input.maps["2"]
        adapter.bias.normal_(std=.1)
        adapter.delta_gain.normal_(std=.05)
        for p in adapter.parameters():
            if p.ndim > 1:
                p.normal_(std=.005)
    return model.eval()


def get_functions(model, arch="ane_bc1s", impl="matmul4d"):
    return ane.build_functions(model, arch, impl, pass2_bins=32, prefill_len=8, cache_size=32)


@pytest.fixture(scope="module")
def tiny_bundle(tmp_path_factory):
    model = fixture(vocab=256)
    out = tmp_path_factory.mktemp("v2d")/"models"
    ane.export_bundle(model, out, {}, {"is_architecture_stub": True}, pass2_bins=32, prefill_len=8, cache_size=32)
    return model, out


def _mil_ops(spec, name):
    return next(iter(spec.mlProgram.functions[name].block_specializations.values())).operations


def _blob_offsets(ops, pattern):
    return {op.outputs[0].name: op.attributes["val"].blobFileValue.offset for op in ops
            if op.type == "const" and pattern in op.outputs[0].name and op.attributes["val"].HasField("blobFileValue")}


def test_multifunction_state_and_blob_dedup(tiny_bundle):
    import coremltools as ct
    _, out = tiny_bundle
    specs = [ct.utils.load_spec(str(out/pkg)) for pkg in (ane.ENCODER, ane.DECODER)]
    enc, dec = specs
    assert set(enc.mlProgram.functions) == {"causal_step", "pass2_bidir"}
    enc_weights = [_blob_offsets(_mil_ops(enc, n), "frontend_down_0_convs_0_weight") for n in enc.mlProgram.functions]
    assert len(enc_weights[0]) == 1 and enc_weights[0] == enc_weights[1]
    from coremltools.proto import MIL_pb2
    step = _mil_ops(enc, "causal_step")
    assert not any(value.type.tensorType.dataType == MIL_pb2.FLOAT32
                   for op in step if op.type != "const" for value in op.outputs)
    step_types = {op.type for op in step}
    assert {"matmul", "softmax", "read_state", "write_state"} <= step_types
    assert "scaled_dot_product_attention" not in step_types
    assert sum(op.type == "write_state" for op in step) == 4
    for spec in specs:
        for name in spec.mlProgram.functions:
            ops = _mil_ops(spec, name)
            consts = {o.outputs[0].name for o in ops if o.type == "const"}
            for op in ops:
                if op.type == "slice_update":
                    assert op.inputs["begin"].arguments[0].name in consts
                    assert op.inputs["end"].arguments[0].name in consts
    assert {"cast", "equal"}.isdisjoint(op.type for op in _mil_ops(enc, "pass2_bidir"))
    shards = []
    for desc in dec.description.functions:
        assert {st.name for st in desc.state} == {"cross_k_cache", "cross_v_cache", "self_k_cache", "self_v_cache"}
        if desc.name == "ingest_cross_chunk":
            continue
        ops = _mil_ops(dec, desc.name)
        blobs = _blob_offsets(ops, "vocabulary_proj_out_")
        assert len(blobs) == len(set(blobs.values())) == 4
        for name in blobs:
            consumers = {op.type for op in ops for x in op.inputs.values() for arg in x.arguments if arg.name == name}
            assert {"gather", "conv"} <= consumers
        assert all(op.inputs["x"].arguments[0].name in blobs for op in ops if op.type == "gather")
        if desc.name == "prefill":
            vocab_convs = [op for op in ops if op.type == "conv" and op.inputs["weight"].arguments[0].name in blobs]
            assert len(vocab_convs) == 4
            assert all(op.outputs[0].type.tensorType.dimensions[-1].constant.size == 1 for op in vocab_convs)
        shards.append(blobs)
    assert shards[0] == shards[1] == shards[2]
    manifest = json.loads((out/"bundle_manifest.json").read_text())
    assert manifest["schema_version"] == 2
    with np.load(out/"sink_states.npz") as seeds:
        assert {"enc_embed_positions", "dec_embed_positions", "mode_embedding"} <= set(seeds.files)
    expected_inputs = {
        "causal_step": {"chunk_spikes", "chunk_pos_embed", "valid_mask", "day_blocks", "day_bias", "attn_mask"},
        "ingest_cross_chunk": {"chunk_cross_k", "chunk_cross_v"},
        "prefill": {"tokens", "prefill_pos_embed", "self_mask", "cross_mask"},
        "decode_step_b1": {"tokens", "pos_embed", "self_mask", "cross_mask"},
        "decode_step_b3": {"tokens", "pos_embed", "self_mask", "cross_mask", "parent_matrix"},
    }
    for name, keys in expected_inputs.items():
        assert set(manifest["functions"][name]["inputs"]) == keys
    assert all(field["shape"] for fn in manifest["functions"].values() for field in fn["outputs"].values())


@torch.no_grad()
def _runtime_parity(model, runtime, day=2, fp16_control=None):
    torch.manual_seed(312)
    trial = torch.randn(60, model.in_channels)
    trial[7] = -100
    trial[8, 0] = -100  # one sentinel-valued channel is still a valid frame
    runtime.reset(day)
    results = [runtime.causal_step(chunk.numpy()) for chunk in trial.split(16)]
    hidden = np.concatenate([o["encoder_hidden"] for o in results], axis=1)
    ref = model.encode([trial], day_ids=[day], apply_jitter=False)
    reference_hidden = ref.last_hidden_state[:, 4:].numpy()
    if fp16_control is None:
        np.testing.assert_allclose(hidden, reference_hidden, atol=.009, rtol=.004)
    else:
        # A single -100 channel is a large, valid input. Measure its FP16
        # rounding separately from the change from native SDPA to matmul4d.
        fp16_control.reset(day)
        matched = np.concatenate([fp16_control.causal_step(c.numpy())["encoder_hidden"]
                                  for c in trial.split(16)], axis=1)
        np.testing.assert_allclose(hidden, matched, atol=.002, rtol=0)
        np.testing.assert_allclose(hidden, reference_hidden, atol=.016, rtol=0)
        assert np.sqrt(np.mean((hidden - reference_hidden)**2)) < .003
    shape = (1, model.whisper.config.encoder_attention_heads, 16, 8)
    assert results[0]["chunk_cross_k"].shape == shape
    ck, cv = _project_ref(model, ref.last_hidden_state)
    for axis, expected in (("k", ck), ("v", cv)):
        value = np.concatenate([o["chunk_cross_"+axis] for o in results], axis=2)
        np.testing.assert_allclose(value, expected[:, :, 4:].numpy(), atol=.003, rtol=.006)
    prob = model.ctc_head(ref.last_hidden_state[:, 4:]).softmax(-1)[:, :, cw.CTC_BLANK_ID]
    np.testing.assert_allclose(np.concatenate([r["ctc_blank_prob"] for r in results],1), prob.numpy(),
                               atol=.002, rtol=.005)
    def expected(rows):
        return model.whisper(encoder_outputs=(ref.last_hidden_state.expand(len(rows), -1, -1),),
                             decoder_input_ids=torch.tensor(rows), use_cache=False).logits[:, -1].numpy()
    prompt = [1, 2, 3]
    np.testing.assert_allclose(runtime.prefill(prompt), expected([prompt])[0], atol=.003, rtol=.005)
    np.testing.assert_allclose(runtime.decode_step_b1(5,3), expected([prompt+[5]])[0], atol=.003, rtol=.005)
    runtime.prefill(prompt)
    rows = [prompt]*3
    for pos, tokens, parents in [(3,[9,13,27],[0,0,0]), (4,[2,7,15],[2,1,2])]:
        rows = [rows[i]+[t] for i,t in zip(parents, tokens)]
        np.testing.assert_allclose(runtime.decode_step_b3(tokens, parents, pos), expected(rows), atol=.003, rtol=.005)
    p2 = runtime.pass2_bidir(trial[:27].numpy())
    ref = model.encode([trial[:27]], day_ids=[day], bidirectional=True, apply_jitter=False)
    np.testing.assert_allclose(p2["encoder_hidden"], ref.last_hidden_state.numpy(), atol=.009, rtol=.005)
    long_prompt = list(range(15))
    np.testing.assert_allclose(runtime.prefill(long_prompt), expected([long_prompt])[0], atol=.003, rtol=.005)


def test_cpu_executes_state_graph_with_explicit_io(tiny_bundle):
    model, path = tiny_bundle
    runtime = ane.CoreMLV2dRuntime(path, "CPU_ONLY", cpu_state_io=True)
    _runtime_parity(model, runtime)
    _runtime_parity(model, runtime, day=98)
    chunk = np.random.default_rng(25).normal(size=(16,128)).astype(np.float32)
    runtime.reset(2)
    first = runtime.causal_step(chunk)
    chunk[7:] += 4.
    runtime.reset(2)
    second = runtime.causal_step(chunk)
    for name in first:
        axis = 2 if name.startswith("chunk_cross") else 1
        np.testing.assert_array_equal(first[name].take(range(7), axis=axis), second[name].take(range(7), axis=axis))


@torch.no_grad()
def test_all45_affine_export_and_cpu_loading(tmp_path):
    model = fixture(day_ids=range(45))
    model.day_input.maps["44"].bias.fill_(.25)
    model.day_input.maps["44"].delta_gain.fill_(.125)
    path = tmp_path / "all45"
    manifest = ane.export_bundle(model, path, {}, {}, pass2_bins=32, prefill_len=8, cache_size=32)
    assert manifest["day_affines"]["day_ids"] == list(range(45))
    assert (path / "day_affines.bin").stat().st_size == 45 * model.in_channels * 129 * 2
    runtime = ane.CoreMLV2dRuntime(path, "CPU_ONLY", cpu_state_io=True)
    for day in (44, 0, 2):
        runtime.reset(day)
        blocks, bias = ane.day_affine(model, day)
        np.testing.assert_array_equal(runtime.day["day_blocks"], blocks.half().numpy())
        np.testing.assert_array_equal(runtime.day["day_bias"], bias.half().numpy())


@pytest.mark.parametrize("arch", ("baseline_rank3", "ane_bc1s"))
def test_cpu_executes_matmul4d(tmp_path, arch):
    model = fixture()
    path = tmp_path/"models"
    ane.export_bundle(model, path, {}, {}, arch_variant=arch, attn_impl="matmul4d",
                      pass2_bins=32, prefill_len=8, cache_size=32)
    control = None
    if arch == "ane_bc1s":
        control_path = tmp_path/"sdpa"
        ane.export_bundle(model, control_path, {}, {}, arch_variant=arch, attn_impl="sdpa",
                          pass2_bins=32, prefill_len=8, cache_size=32)
        control = ane.CoreMLV2dRuntime(control_path, "CPU_ONLY", cpu_state_io=True)
    runtime = ane.CoreMLV2dRuntime(path, "CPU_ONLY", cpu_state_io=(arch == "ane_bc1s"))
    _runtime_parity(model, runtime, fp16_control=control)


def test_native_state_when_cpu_backend_supports_it(tiny_bundle):
    import coremltools as ct
    class Counter(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("counter", torch.zeros(1, dtype=torch.float16))
        def forward(self, x):
            self.counter.add_(x)
            return self.counter
    sample = torch.ones(1, dtype=torch.float16)
    control = ct.convert(torch.jit.trace(Counter().eval(), sample), inputs=[ct.TensorType(name="x", shape=(1,))],
        outputs=[ct.TensorType(name="count", dtype=np.float16)], states=[ct.StateType(name="counter", wrapped_type=ct.TensorType(shape=(1,), dtype=np.float16))],
        minimum_deployment_target=ct.target.iOS18, compute_units=ct.ComputeUnit.CPU_ONLY)
    try:
        state = control.make_state()
    except Exception as exc:
        if "not loaded with the Core ML Framework" not in str(exc):
            raise
        pytest.skip("Native CPU_ONLY MLState unavailable for standalone Apple accumulator on this host")
    control.predict({"x":np.ones(1, np.float16)}, state=state)
    model, path = tiny_bundle
    _runtime_parity(model, ane.CoreMLV2dRuntime(path, "CPU_ONLY"))


def test_norm_fp16_and_identity_stem():
    torch.manual_seed(8)
    norm = cw.FrameLayerNorm(64).half()
    exported = ane.LayerNormANE(norm)
    for scale in (0., .01, 1., 255., 2048., 16000.):
        x = (torch.randn(2, 64, 1, 9)*scale).clamp(-65504, 65504).half()
        ref = norm(x.squeeze(2)).unsqueeze(2)
        torch.testing.assert_close(exported(x), ref, atol=.005, rtol=.004)
    high_dc = torch.full((1, 64, 1, 4), 10000, dtype=torch.float16)
    high_dc[:, 0] += 8
    torch.testing.assert_close(exported(high_dc), norm(high_dc.squeeze(2)).unsqueeze(2), atol=.005, rtol=.004)
    model = fixture()
    enc = model.whisper.model.encoder
    x = torch.randn(1, 32, 16)
    torch.testing.assert_close(nn.functional.gelu(enc.conv2(nn.functional.gelu(enc.conv1(x)))),
                               nn.functional.gelu(nn.functional.gelu(x)), rtol=0, atol=0)
    with torch.no_grad():
        enc.conv2.weight[0, 1] = .001
    with pytest.raises(ValueError, match="identity"):
        ane.assert_identity_stem(enc)


def test_four_shard_tying_across_boundaries():
    torch.manual_seed(9)
    weight = torch.randn(51864, 16)
    vocab = ane.TiedVocabulary(weight, True)
    assert [p.weight.shape[0] for p in vocab.proj_out] == [16384]*3 + [2720]
    ids = torch.tensor([[0, 16383, 16384, 32767, 32768, 49151, 49152, 51863]])
    torch.testing.assert_close(vocab.embed(ids), weight[ids], rtol=0, atol=0)
    x = torch.randn(1, 3, 16)
    torch.testing.assert_close(vocab(ane._bc(x)), nn.functional.linear(x, weight), atol=3e-6, rtol=2e-5)


def _project_ref(model, hidden):
    layers = model.whisper.model.decoder.layers
    def project(layer, name):
        attn = layer.encoder_attn
        return getattr(attn, name)(hidden).reshape(1, -1, attn.num_heads, attn.head_dim).transpose(1, 2)
    return tuple(torch.cat([project(l, p) for l in layers], 0) for p in ("k_proj", "v_proj"))


class TorchGraphRuntime(ane.CoreMLV2dRuntime):
    """Exercise the production host ABI and exported modules in FP32 on CPU."""

    input_dtype = np.float32

    def __init__(self, model, functions):
        self.graphs = {}
        schema = {}
        for name, (fn, inputs) in functions.items():
            self.graphs[name] = ane.Function(name, fn.network, fn.states, False, fn.input_names,
                                             fn.outputs, fn.updates)
            schema[name] = dict(states={key: dict(shape=shape) for key, shape in fn.states.items()}, inputs={})
        enc = functions["causal_step"][0].network
        self.stateful, self.fifo, self.bc = False, True, enc.bc
        self.manifest = dict(functions=schema, in_channels=model.in_channels, prefix_sink_bins=4,
                             max_source_positions=model.max_source_positions,
                             prefill_len=functions["prefill"][1]["tokens"].numel(),
                             pass2_max_bins=functions["pass2_bidir"][1]["valid_mask"].shape[-1],
                             cache_size=functions["prefill"][0].states["self_k_cache"][2],
                             vocab_size=model.whisper.config.vocab_size)
        self.sinks = {k: v.detach().numpy() for k, v in enc.sinks().items()}
        tables = ane.position_tables(model)
        self.enc_positions = tables["enc_embed_positions"]
        self.dec_positions = tables["dec_embed_positions"]
        self.mode_embedding = tables["mode_embedding"]
        self.model = model
        self.days = []

    def reset(self, day_id=-1):
        blocks, bias = ane.day_affine(self.model, day_id)
        super().reset(day_id, day_blocks=blocks.detach().numpy(), day_bias=bias.detach().numpy())

    def _run(self, name, inputs, state=None):
        fn = self.graphs[name]
        data = [torch.from_numpy(inputs[k]) for k in fn.input_names]
        if state is not None:
            data += [torch.from_numpy(state[k]) for k in fn.states]
        outputs = fn(*(v.float() if v.is_floating_point() else v for v in data))
        result = dict(zip(fn.output_names, (v.detach().numpy() for v in outputs), strict=True))
        for key in fn.updates:
            state[key] = result.pop("next_" + key)
        return result


def _stream(runtime, trial, day):
    runtime.reset(day)
    chunks = [runtime.causal_step(chunk.numpy()) for chunk in trial.split(16)]
    return {key: torch.from_numpy(np.concatenate([row[key] for row in chunks],
                                                  axis=2 if key.startswith("chunk_cross") else 1))
            for key in chunks[0]}


def _compare_stream(model, runtime, trial, day):
    actual = _stream(runtime, trial, day)
    ref = model.encode([trial], day_ids=[day], apply_jitter=False)
    hidden = ref.last_hidden_state[:, 4:]
    k, v = _project_ref(model, hidden)
    expected = dict(chunk_cross_k=k, chunk_cross_v=v, encoder_hidden=hidden,
                    ctc_blank_prob=model.ctc_head(hidden).softmax(-1)[:, :, cw.CTC_BLANK_ID])
    for key, value in expected.items():
        torch.testing.assert_close(actual[key], value, atol=1e-4, rtol=0, msg=lambda m: key + ": " + m)
    return actual, ref


def _compare_search_logits(model, runtime, ref, prompt):
    def expected(rows):
        ids = torch.tensor(rows)
        return model.whisper(encoder_outputs=(ref.last_hidden_state.expand(len(rows), -1, -1),),
                             decoder_input_ids=ids, use_cache=False).logits[:, -1].numpy()
    p = len(prompt)
    np.testing.assert_allclose(runtime.prefill(prompt), expected([prompt])[0], atol=1e-4, rtol=0)
    np.testing.assert_allclose(runtime.decode_step_b1(8, p), expected([prompt+[8]])[0], atol=1e-4, rtol=0)
    runtime.prefill(prompt)
    rows = [prompt]*3
    for pos, tokens, parents in [(p, [8, 19, 31], [0, 0, 0]), (p+1, [1, 2, 3], [2, 0, 2])]:
        rows = [rows[i] + [t] for i, t in zip(parents, tokens)]
        np.testing.assert_allclose(runtime.decode_step_b3(tokens, parents, pos), expected(rows), atol=1e-4, rtol=0)


def _compare_pass2(model, runtime, trial, day):
    result = runtime.pass2_bidir(trial.numpy())
    ref = model.encode([trial], bidirectional=True, day_ids=[day], apply_jitter=False)
    for name, expected in zip(("pass2_cross_k", "pass2_cross_v", "encoder_hidden"),
                              (*_project_ref(model, ref.last_hidden_state), ref.last_hidden_state)):
        np.testing.assert_allclose(result[name], expected.numpy(), atol=1e-4, rtol=0)
    return ref


@torch.inference_mode()
def test_32_prompt_tokens_plus_96_steps_fill_self_cache():
    model = fixture()
    runtime = TorchGraphRuntime(model, ane.build_functions(model, "ane_bc1s", "matmul4d", pass2_bins=32))
    trial = torch.randn(23, 128)
    _, ref = _compare_stream(model, runtime, trial, 2)
    tokens = np.random.default_rng(11).integers(0, 160, size=128).tolist()
    runtime.prefill(tokens[:32])
    other_beams = runtime.decoder_state["self_k_cache"][:, 1:].copy()
    for pos in range(32, 128):
        logits = runtime.decode_step_b1(tokens[pos], pos)
    expected = model.whisper(encoder_outputs=ref, decoder_input_ids=torch.tensor([tokens]),
                             use_cache=False).logits[0, -1].numpy()
    np.testing.assert_allclose(logits, expected, atol=1e-4, rtol=0)
    np.testing.assert_array_equal(runtime.decoder_state["self_k_cache"][:, 1:], other_beams)
    with pytest.raises(ValueError, match="fit the cache"):
        runtime.decode_step_b1(1, 128)


@pytest.mark.parametrize("arch,impl", [(a, i) for a in ane.ARCHITECTURES for i in ane.ATTENTIONS])
@torch.inference_mode()
def test_streaming_pass2_and_beam_parity(arch, impl):
    model = fixture()
    runtime = TorchGraphRuntime(model, get_functions(model, arch, impl))
    trial = torch.randn(60, 128)
    trial[7] = -100
    actual, ref = _compare_stream(model, runtime, trial, 2)
    _compare_search_logits(model, runtime, ref, [3, 5, 7])
    perturbed = trial.clone()
    perturbed[23:] += 15*torch.randn_like(trial[23:])
    for key, value in _stream(runtime, perturbed, 2).items():
        axis = 2 if key.startswith("chunk_cross") else 1
        assert torch.equal(actual[key].narrow(axis, 0, 23), value.narrow(axis, 0, 23))
    ref = _compare_pass2(model, runtime, trial[:27], 2)
    _compare_search_logits(model, runtime, ref, [3, 5, 7])


@pytest.mark.parametrize("d,l,h,widths,total", [(512, 6, 8, (512,256,128,64), 4992),
                                               (768, 12, 12, (768,384,192,96), 7232)])
@torch.inference_mode()
def test_full_size_synthetic_pytorch(d, l, h, widths, total):
    model = fixture(d, l, h, widths, channels=512, vocab=51864)
    funcs = ane.build_functions(model, "ane_bc1s", "matmul4d", pass2_bins=32)
    enc = funcs["causal_step"][0]
    assert enc.states["unet_halos"] == (1, total // 64, 2, 64)
    assert enc.network.frontend.order[:128].tolist() == [*range(64), *range(256, 320)]
    runtime = TorchGraphRuntime(model, funcs)
    trial = torch.randn(29, 512)
    actual, ref = _compare_stream(model, runtime, trial, 2)
    _compare_search_logits(model, runtime, ref, [3, 5, 7])
    alt = trial.clone()
    alt[23:] += 8
    assert torch.equal(_stream(runtime, alt, 2)["encoder_hidden"][:, :23], actual["encoder_hidden"][:, :23])
    ref = _compare_pass2(model, runtime, trial, 2)
    for p in (1, 4, 17, 32):
        _compare_search_logits(model, runtime, ref, list(range(p)))


@torch.inference_mode()
def test_real_base_validation_trial():
    import h5py
    from bit_experiments import fettuccine_data as fd
    sys.path.insert(0, str(ROOT/"scripts"))
    import bench_coreml_v2d as bench
    directory = ROOT/"checkpoints/pilot2_causal_l0_v2d_base_s42_hillclimb"
    cache = ROOT/"data/processed/t15_b2t25_cache.h5"
    if not (cache.is_file() and (directory/"BEST.pt").is_file()):
        pytest.skip("Local T15 validation cache and Base weights required")
    model, tok, info, _ = bench.read_reference(directory)
    with h5py.File(cache, "r") as f:
        val = fd.CacheSplit(f, "val")
        assert val.signature() == info["manifest"]["val_index_sha256"]
        trial, day = val.spikes(130).float(), int(val.days[130])
        assert len(trial) == 332 and day == 13
    funcs = ane.build_functions(model, "ane_bc1s", "matmul4d", pass2_bins=336)
    runtime = TorchGraphRuntime(model, funcs)
    actual, ref = _compare_stream(model, runtime, trial, day)
    np.testing.assert_array_equal(np.flatnonzero(runtime._cross_mask().ravel() == 0),
                                  np.r_[0:4, 2224:2556])
    _compare_search_logits(model, runtime, ref, list(tok.prefix_tokens))
    ref = _compare_pass2(model, runtime, trial, day)
    np.testing.assert_array_equal(np.flatnonzero(runtime._cross_mask().ravel() == 0), np.arange(336))
    _compare_search_logits(model, runtime, ref, list(tok.prefix_tokens))

    for cut in (1, 15, 16, 31, 48, 95, 96, 159, 160, 325):
        # Complete the quantum containing the cut. Later calls cannot modify prior outputs.
        end = min(len(trial), ((cut // 16) + 1) * 16)
        alt = trial[:end].clone()
        alt[cut:] += 10 * torch.randn_like(alt[cut:])
        for key, value in _stream(runtime, alt, day).items():
            axis = 2 if key.startswith("chunk_cross") else 1
            assert torch.equal(actual[key].narrow(axis, 0, cut), value.narrow(axis, 0, cut)), (cut, key)

    pt, candidate = [bench.Replay(model, tok, runtime.manifest, flush_bins=24, max_tokens=96, runtime=r)
                     for r in (None, runtime)]
    for mode in ("greedy", "beam3", "pass2"):
        expected = pt.transcript(trial.numpy(), day, mode)
        assert expected.strip()
        assert candidate.transcript(trial.numpy(), day, mode) == expected, mode


@torch.inference_mode()
def test_sliding_fifo_preserves_sinks_absolute_positions_and_final_partial():
    model = fixture(d=16, length=2560)
    runtime = TorchGraphRuntime(model, get_functions(model))
    runtime.reset(2)
    trial = torch.randn(2588, 128)  # 161 full quanta + 12 valid final frames
    ref = model.init_incremental_state(day_id=2, max_neural_bins=16)
    # The reference uses a chronological K/V list and analytic absolute positions.
    table = model.whisper.model.encoder.embed_positions.weight
    extended = torch.cat((table, cw.whisper_sinusoids(2600, 16)[len(table):]))
    sink_k, sink_v = ref.enc_k_cache[:, :, :4], ref.enc_v_cache[:, :, :4]
    past_k, past_v = sink_k[:, :, :0], sink_v[:, :, :0]
    smooth, halos = ref.smooth_halo, ref.unet_halos
    history = {"k": [], "v": []}
    for start in range(0, len(trial), 16):
        chunk = trial[start:start+16]
        padded = nn.functional.pad(chunk, (0, 0, 0, 16-len(chunk)), value=-100.)
        x, _, smooth, halos = model._incremental_frontend(padded[None], smooth, halos, 2)
        x = x + extended[start+4:start+20] + model.mode_embedding.weight[0]
        keys = torch.cat((sink_k, past_k[:, :, -2540:]), dim=2)
        values = torch.cat((sink_v, past_v[:, :, -2540:]), dim=2)
        n = keys.shape[2]
        mask = torch.arange(n+16) <= n + torch.arange(16)[:, None]
        h, k, v = model._incremental_transformer(x, keys, values, mask)
        past_k = torch.cat((keys[:, :, 4:], k), dim=2)
        past_v = torch.cat((values[:, :, 4:], v), dim=2)
        result = runtime.causal_step(chunk.numpy())
        np.testing.assert_allclose(result["encoder_hidden"], h[:, :len(chunk)].numpy(), atol=1e-4, rtol=0)
        for axis in history:
            history[axis].append(result["chunk_cross_"+axis])
    occupied = np.flatnonzero(runtime._cross_mask().ravel() == 0)
    np.testing.assert_array_equal(occupied, np.arange(2556))  # 4 sinks + 2540 past + 12 current
    for axis, chunks in history.items():
        key = "cross_" + axis + "_cache"
        cache = runtime.decoder_state[key]
        np.testing.assert_array_equal(cache[:, :, :4], runtime.sinks[key])
        np.testing.assert_array_equal(cache[:, :, 4:2556], np.concatenate(chunks, axis=2)[:, :, -2552:])
    with pytest.raises(ValueError, match="partial"):
        runtime.causal_step(trial[:1].numpy())


@pytest.fixture(scope="module")
def decoder_unifunction():
    funcs = get_functions(fixture(vocab=256), impl="sdpa")
    return ane.convert_function(*funcs["decode_step_b1"])


@pytest.mark.parametrize("quant,bits,op_type", [
    ("w8", 8, "constexpr_blockwise_shift_scale"), ("w4_linear", 4, "constexpr_blockwise_shift_scale"),
    ("w6_lut", 6, "constexpr_lut_to_dense"), ("w4_lut", 4, "constexpr_lut_to_dense"),
    ("w4_mixed", 4, "constexpr_lut_to_dense")])
def test_unifunction_quantization(decoder_unifunction, quant, bits, op_type):
    from coremltools.proto import MIL_pb2
    model = ane.compress_function(decoder_unifunction, quant)
    ops = _mil_ops(model.get_spec(), "main")
    compressed = [op for op in ops if op.type == op_type]
    assert compressed
    for op in compressed:
        arg = "data" if quant in ("w8", "w4_linear") else "indices"
        data = op.inputs[arg].arguments[0].value.type.tensorType
        assert MIL_pb2.DataType.Name(data.dataType).endswith(str(bits))
    if quant == "w4_mixed":
        assert sum(op.type == "constexpr_blockwise_shift_scale" for op in ops) == 4
    assert all("embed_positions" not in op.outputs[0].name for op in compressed)


@pytest.mark.parametrize("quant", [q for q in ane.QUANTIZATIONS if q != "fp16"])
def test_compressed_dedup_and_execution(tmp_path, quant):
    import coremltools as ct
    model = fixture(vocab=256)
    path = tmp_path/"bundle"
    ane.export_bundle(model, path, {}, {}, quant=quant, attn_impl="matmul4d",
                      pass2_bins=32, prefill_len=8, cache_size=32)
    spec = ct.utils.load_spec(str(path/ane.DECODER))
    storage = []
    for name in ("prefill", "decode_step_b1", "decode_step_b3"):
        ops = _mil_ops(spec, name)
        lexical = [op for op in ops if op.type.startswith("constexpr_") and "vocabulary_proj_out" in op.outputs[0].name]
        storage_keys = ("indices", "lut") if quant in ("w6_lut", "w4_lut") else ("data",)
        matched = {op.outputs[0].name: tuple(op.inputs[k].arguments[0].value.blobFileValue.offset
                                             for k in storage_keys) for op in lexical}
        assert len(matched) == 4
        assert len(set(matched.values())) == 4
        storage.append(set(matched.values()))
    assert storage[0] == storage[1] == storage[2]
    enc = ct.utils.load_spec(str(path/ane.ENCODER))
    for name in ("causal_step", "pass2_bidir"):
        ops = _mil_ops(enc, name)
        compressed = [op for op in ops if op.type.startswith("constexpr_")]
        assert compressed
        assert all("smooth" not in op.outputs[0].name for op in compressed)
        first = [op for op in compressed if "frontend_down_0" in op.outputs[0].name]
        first_type = ("constexpr_lut_to_dense" if quant in ("w4_lut", "w6_lut")
                      else "constexpr_blockwise_shift_scale")
        assert first and all(op.type == first_type for op in first)
    runtime = ane.CoreMLV2dRuntime(path, "CPU_ONLY", cpu_state_io=True)
    trial = np.random.default_rng(19).normal(size=(27, 128)).astype(np.float16)
    for chunk in (trial[:16], trial[16:]):
        assert np.isfinite(runtime.causal_step(chunk)["encoder_hidden"]).all()
    for mode in ("live", "pass2"):
        if mode == "pass2":
            assert np.isfinite(runtime.pass2_bidir(trial)["encoder_hidden"]).all()
        assert np.isfinite(runtime.prefill([1, 2])).all()
        assert np.isfinite(runtime.decode_step_b1(13, 2)).all()
        runtime.prefill([1, 2])
        assert np.isfinite(runtime.decode_step_b3([13, 21, 105], [2, 0, 2], 2)).all()


def test_coreml_tied_vocabulary_high_token_ids():
    import coremltools as ct

    class LexicalRoundtrip(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = ane.TiedVocabulary(torch.randn(51864, 8)*.1, True)

        def forward(self, tokens):
            hidden = self.head.embed(tokens.view(1, -1))
            return hidden, self.head(ane._bc(hidden))

    torch.manual_seed(77)
    module = LexicalRoundtrip().eval()
    tokens = torch.tensor([16383, 16384, 32767, 32768, 49151, 49152, 50361, 51863], dtype=torch.int32)
    traced = torch.jit.trace(module, tokens)
    model = ct.convert(traced, minimum_deployment_target=ct.target.iOS18, compute_units=ct.ComputeUnit.CPU_ONLY,
        inputs=[ct.TensorType(name="tokens", shape=(len(tokens),), dtype=np.int32)],
        outputs=[ct.TensorType(name="embedding", dtype=np.float16), ct.TensorType(name="logits", dtype=np.float16)])
    result = model.predict({"tokens": tokens.numpy()})
    with torch.no_grad():
        hidden, logits = module(tokens)
    np.testing.assert_allclose(result["embedding"], hidden.numpy(), atol=.0002, rtol=.001)
    np.testing.assert_allclose(result["logits"], logits.numpy(), atol=.0005, rtol=.003)
