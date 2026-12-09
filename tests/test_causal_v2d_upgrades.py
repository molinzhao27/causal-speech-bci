"""CPU regressions for the long-window, frame-causal Whisper decoder."""
import gc
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import WhisperConfig, WhisperForConditionalGeneration
from transformers.modeling_outputs import BaseModelOutput

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import eval_causal_streaming as streaming
import train_causal_fettuccine as training
from bit_experiments import causal_fettuccine_whisper as cw


@pytest.fixture(autouse=True)
def cpu_threads():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            yield
        finally:
            torch.set_num_threads(threads)


def backbone(width=16, layers=2, heads=2):
    cfg = WhisperConfig(
        vocab_size=64, num_mel_bins=80, d_model=width, encoder_layers=layers, decoder_layers=layers,
        encoder_ffn_dim=4 * width, decoder_ffn_dim=4 * width,
        encoder_attention_heads=heads, decoder_attention_heads=heads, max_source_positions=1500,
        max_target_positions=32, pad_token_id=63, eos_token_id=61, bos_token_id=62,
        decoder_start_token_id=62, suppress_tokens=[], begin_suppress_tokens=[])
    return WhisperForConditionalGeneration(cfg)


def tiny(capacity, mode):
    return cw.CausalFettuccineWhisper(backbone(), widths=(12, 8, 8, 8), in_channels=8,
                                      prefix_sink_bins=4, unet_causal_mode=mode,
                                      max_source_positions=capacity).double().eval()


@pytest.mark.parametrize("mode,bins,cut", [("frame_ln", 80, 51), ("frame_ln", 1600, 1511), ("block", 1600, 1536)])
def test_future_jacobian_and_incremental_replay(mode, bins, cut):
    model = tiny(2560, mode)
    assert model.neural_capacity == 2556
    table = model.whisper.model.encoder.embed_positions.weight
    assert table.shape[0] == 2560
    torch.testing.assert_close(table[1500:], cw.whisper_sinusoids(2560, table.shape[1])[1500:].double(), rtol=0, atol=0)
    if mode == "frame_ln":
        assert any(isinstance(m, cw.FrameLayerNorm) for m in model.adapter.modules())
        assert not any(isinstance(m, (cw.ChannelGroupNorm, cw.BlockCausalConv1d)) for m in model.adapter.modules())
    raw = torch.randn(bins, 8, dtype=torch.float64, requires_grad=True)
    # Exercise the independent vectorized path, with a second padded row.
    enc = model.encode([raw, raw.detach()[:23]])
    vectorized = enc.last_hidden_state[0]
    last_frame = vectorized[4 + cut - 1]
    for i in range(last_frame.numel()):
        grad, = torch.autograd.grad(last_frame[i], raw, retain_graph=i + 1 < last_frame.numel())
        assert grad[:cut].abs().max() > 0
        assert grad[cut:].abs().max().item() == 0.0
    with torch.no_grad():
        replay = model.encode([raw]).last_hidden_state
        state = model.init_incremental_state(max_neural_bins=2556)
        assert state.enc_k_cache.shape[2] == 2560
        parts = [state.sink_hidden]
        for chunk in raw.split(16):
            h, _, state = model.encode_chunk_incremental(chunk.unsqueeze(0), state)
            parts.append(h)
        assert state.pos_offset == bins
        torch.testing.assert_close(torch.cat(parts, 1), replay, rtol=0, atol=0)
        torch.testing.assert_close(vectorized, replay[0], rtol=1e-12, atol=1e-12)
        changed = raw.clone()
        changed[cut:] *= -7.
        torch.testing.assert_close(model.encode([changed]).last_hidden_state[:, :4+cut], replay[:, :4+cut],
                                   rtol=0, atol=0)


def test_mid_chunk_updates_and_last_four_bins():
    model = tiny(2560, "frame_ln")
    raw = torch.randn(2556, 8, dtype=torch.double)
    with torch.no_grad():
        expected = model.encode([raw], strict_quantum=True).last_hidden_state
        state = model.init_incremental_state()
        parts = [state.sink_hidden]
        for block in (raw[:3], raw[3:13], *raw[13:].split(16)):
            h, _, state = model.encode_chunk_incremental(block[None], state)
            parts.append(h)
        torch.testing.assert_close(torch.cat(parts, 1), expected, rtol=0, atol=0)
        with pytest.raises(ValueError, match="capacity"):
            model.encode_chunk_incremental(raw[None, :1], state)


@pytest.mark.parametrize("logit_weight", [0., .25])
def test_long_window_hidden_kd_uses_only_native_teacher_frames(monkeypatch, logit_weight):
    student = tiny(2560, "frame_ln").float()
    teacher = training.FettuccineWhisper(backbone(), (12, 8, 8, 8), in_channels=8).eval().requires_grad_(False)
    assert student.neural_capacity == 2556 and teacher.whisper.model.encoder.embed_positions.num_embeddings == 1500
    long_window = (8, 1590) if logit_weight else (8, 36)
    examples = [dict(spikes=torch.randn(n, 8), target=[1, 61], crop_target=[], active_bins=window)
                for n, window in [(1600, long_window), (48, (4, 40)), (1500, (1400, 1480))]]

    def record_states(model):
        states = {}
        encode = model.encode
        def record(xs, **options):
            enc = encode(xs, **options)
            for trial, hidden in zip(xs, enc.last_hidden_state, strict=True):
                states[len(trial)] = hidden.detach()
            return enc
        monkeypatch.setattr(model, "encode", record)
        return states

    live, offline = record_states(student), record_states(teacher)
    stats = training.train_dual_view_batch(
        student, torch.optim.SGD(student.parameters(), lr=.001), examples, [62], 2, torch.device("cpu"),
        crop_weight=0., lambda_ctc=0., silence_ctc_weight=0., teacher=teacher, kd_hidden_weight=.5,
        kd_hidden_lag_bins=16, kd_logit_weight=logit_weight)
    assert set(live) == {48, 1500, 1600}
    assert set(offline) == ({48, 1500, 1600} if logit_weight else {48, 1500})
    # The short row has 28 eligible frames after the lag. The boundary row contributes 80.
    shift = 16 + student.prefix_sink_bins
    errors = [1 - torch.cosine_similarity(live[n][start+shift:stop+shift], offline[n][start:stop], dim=-1)
              for n, start, stop in [(48, 4, 32), (1500, 1400, 1480)]]
    assert stats["kd_hidden_loss"] == pytest.approx(torch.cat(errors).mean().item(), abs=1e-6)
    assert (stats["kd_logit_loss"] > 0) == bool(logit_weight)


def test_legacy_capacity_and_learned_keys(tmp_path):
    model = tiny(1500, "block")
    assert model.neural_capacity == 1488
    weights = cw.learned_state(model)
    cw.restore(tiny(1500, "block"), weights)
    assert not any(k.startswith(("phoneme_ctc_head", "mode_embedding", "day_input")) for k in weights)
    parent = tmp_path / "parent.pt"
    torch.save(dict(model=weights, manifest={"past": [0]}), parent)
    child = cw.CausalFettuccineWhisper(backbone(), widths=(12, 8, 8, 8), in_channels=8,
                                        prefix_sink_bins=4, unet_causal_mode="frame_ln",
                                        dual_mask_bidir_prob=.15, aux_phoneme_ctc_weight=.2).double()
    training.warm_start(child, parent, tmp_path, False, {"past": [0]})
    assert all(torch.equal(child.state_dict()[key], value) for key, value in weights.items())
    with pytest.raises(ValueError, match="missing"):
        cw.restore(child, weights)


class Letters:
    def decode(self, ids, **kwargs):
        return "".join({1: "a", 2: "b"}.get(i, "?") for i in ids)


def test_hybrid_ranking_only_uses_arrived_frames(monkeypatch):
    model = tiny(1500, "block").float()
    model.ctc_tap = "adapter"
    model.ctc_head = torch.nn.Identity()
    enc = BaseModelOutput(last_hidden_state=torch.zeros(1, 8, 16))
    enc.adapter_out = torch.full((1, 4, 28), -9.)
    enc.valid_lengths = torch.tensor([5])  # 4 sinks and 1 observed frame
    enc.adapter_out[0, 0, cw.encode_ctc_text("b")[0]] = 2.

    def decode(encoder_outputs, decoder_input_ids, **kwargs):
        logits = torch.full((*decoder_input_ids.shape, 64), -30.)
        if decoder_input_ids.shape[1] == 1:
            logits[:, -1, 1:3] = torch.tensor([2., 1.9])
        else:
            logits[:, -1, 61] = 4.
        return SimpleNamespace(logits=logits, past_key_values=None)

    monkeypatch.setattr(model.whisper, "forward", decode)
    def beam(**opts):
        return model.streaming_beam(enc, [62], [[]], 2, beam_size=2, **opts)

    original = beam()
    assert original.tokens == [[1]]
    assert beam(tokenizer=Letters(), ctc_beam_weight=0.) == original
    hybrid = beam(tokenizer=Letters(), ctc_beam_weight=.2)
    assert hybrid.tokens == [[2]]
    enc.adapter_out[:, 1:, cw.encode_ctc_text("a")[0]] = 100.
    assert beam(tokenizer=Letters(), ctc_beam_weight=.2) == hybrid
    assert beam(tokenizer=Letters(), lexicon={"b"}, bpe_lexicon_penalty=1.).tokens == [[2]]
    args = streaming.parser().parse_args(["--cache", "x", "--out", "x", "--checkpoint-dir", "x", "--val-only"])
    assert args.ctc_beam_weight == args.bpe_lexicon_penalty == 0.


def test_ctc_compression_preserves_repeat_separator():
    lp = torch.full((7, 28), -20.)
    lp[:, 0] = 0.
    lp[[0, 6], 0] = -20.
    lp[[0, 6], 2] = 0.
    scorer = cw.PrefixBeamScorer(Letters(), lp.log_softmax(-1), 1., None, 0.)
    assert scorer.frames.shape[0] == 3
    assert scorer.score([(1, 1)], terminal=True)[0] > -1e-4


def test_small_training_step_and_checkpoint_reload(tmp_path, monkeypatch):
    # Small's actual 12x768 encoder and decoder. A 64-token synthetic vocabulary
    # keeps this offline fixture independent of pretrained weights and tokenizers.
    widths = (768, 384, 192, 96)
    arch = dict(prefix_sink_bins=4, unet_causal_mode="frame_ln", aux_phoneme_ctc_weight=.2,
                dual_mask_bidir_prob=.15)
    config = dict(widths=widths, in_channels=8, max_source_positions=2560, config=arch)
    (tmp_path / "run.json").write_text(json.dumps(config))
    base = backbone(768, 12, 12)
    base.save_pretrained(tmp_path / "backbone")
    model = cw.CausalFettuccineWhisper(base, widths=widths, in_channels=8, max_source_positions=2560, **arch)
    optim = training.PilotAdamW(model, 2, 0, .001)
    example = dict(spikes=torch.randn(32, 8), target=[1, 2, 61], ctc_target=[2, 3],
                   crop_target=[1, 61], crop_bins=16, active_bins=(0, 16), phoneme_target=[3, 7, 40])
    torch.manual_seed(3)  # first uniform draw < .15; exercise both masks via the crop loss
    stats = training.train_dual_view_batch(model, optim, [example], [62], 1, torch.device("cpu"),
                                            crop_weight=.2, lambda_ctc=.3, silence_ctc_weight=.2,
                                            label_smoothing=.05)
    for k in ("phoneme_ctc_loss", "ctc_loss", "crop_ce_loss", "full_ce_loss"):
        assert 0 < stats[k] < float("inf")
    assert model.mode_embedding.weight.grad.abs().sum(1).gt(0).all()
    assert model.phoneme_ctc_head.out_features == 41
    assert model.phoneme_ctc_head.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.whisper.model.decoder.parameters())
    model.eval()
    with torch.no_grad():
        expected = model.encode([example["spikes"]], bidirectional=True).last_hidden_state
    training.fd.save_checkpoint(tmp_path / "BEST.pt", {"model": cw.learned_state(model)})
    del base, model, optim
    gc.collect()
    monkeypatch.setattr(cw, "load_tokenizer", lambda _: Letters())
    restored, _ = cw.load_causal_model(tmp_path)
    weights, _ = training.fd.load_checkpoint(tmp_path / "BEST.pt")
    cw.restore(restored, weights["model"])
    with torch.no_grad():
        actual = restored.eval().encode([example["spikes"]], bidirectional=True).last_hidden_state
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

def test_lexicon_reads_only_train_days(monkeypatch):
    corpus = SimpleNamespace(words=lambda: ["known"])
    monkeypatch.setitem(sys.modules, "cmudict", corpus)
    train = SimpleNamespace(group=SimpleNamespace(name="/train"), indices=Mock(return_value=[7]),
                            reference=Mock(return_value="PastOnly training"))
    assert streaming.historical_lexicon(train, [0, 1]) == {"known", "pastonly", "training"}
    train.indices.assert_called_once_with([0, 1])
    train.reference.assert_called_once_with(7)
    train.group.name = "/val"
    with pytest.raises(ValueError, match="training"):
        streaming.historical_lexicon(train, [0, 1])


def test_teacher_uses_own_backbone_and_weight_metadata(tmp_path, monkeypatch):
    directory = tmp_path / "teacher"
    directory.mkdir()
    config = dict(adapter_widths=[12, 8, 8, 8], lora_rank=7, aux_ctc_type="phoneme41",
                  aux_ctc_weight=.2, lora_dropout=.15, day_input_mode="ortho")
    (directory / "run.json").write_text(json.dumps({"in_channels": 8, "architecture": config}))
    own = backbone()
    own.save_pretrained(directory / "backbone")
    split = dict(past=[0, 1], train_index_sha256="train", val_index_sha256="val")
    path = directory / "BEST.pt"
    torch.save(dict(model={}, manifest=split, architecture={"lora_rank": 16}), path)
    seen = {}

    def construct(base, in_channels, **opts):
        seen.update(opts)
        assert base.config.d_model == 16 and in_channels == 8
        return cw.CausalFettuccineWhisper(base, widths=opts["widths"], in_channels=in_channels)

    # Capture the actual dispatch without importing the optional teacher extension.
    monkeypatch.delattr(training.fd, "teacher_from_metadata", raising=False)
    monkeypatch.setattr(training, "FettuccineWhisper", construct)
    monkeypatch.setattr(training.fd, "restore", lambda *a: None)
    teacher, digest = training.load_teacher(path, tmp_path / "missing-student", split, torch.device("cpu"), 8)
    assert not teacher.training and len(digest) == 64
    assert seen == dict(widths=(12, 8, 8, 8), day_ids=[0, 1], **{k: v for k, v in config.items()
                                                                if k not in ("adapter_widths", "lora_rank")},
                        lora_rank=16)
    with pytest.raises(ValueError, match="historical"):
        training.load_teacher(path, directory, dict(split, past=[0]), torch.device("cpu"), 8)
