"""CPU-only, synthetic Wave 7 search, checkpoint and corpus regressions."""
from __future__ import annotations

import io
import json
import math
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import h5py
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
pytest.importorskip("transformers")
from transformers import Olmo2Config, Olmo2ForCausalLM

import eval_surprisal_multilm as ref
import eval_wave7_shallow_fusion as wave
import train_spoken_olmo2_lora as train
import train_spoken_qwen_lora as corpus
from bit_experiments import whisper_ensemble as we
from bit_experiments.textmetrics import normalize


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    count = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(count)


def tiny(layers=2):
    torch.manual_seed(10)
    return Olmo2ForCausalLM(Olmo2Config(vocab_size=64, hidden_size=16, intermediate_size=32,
                                        num_attention_heads=2, num_key_value_heads=2,
                                        num_hidden_layers=layers, eos_token_id=1)).eval()


class Whisper:
    pieces = ["don", "'t", " i", "'m", " ready right now", " ", ",", " go", " home", " here"]

    def decode(self, ids, *, skip_special_tokens):
        return "".join(self.pieces[i] for i in ids)


class Tokenizer:
    bos_token_id = 1
    eos_token_id = 1

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        if text == ".":
            return [2]
        if text.endswith("."):
            return [63]  # Would be wrong if we merged the period into the body.
        if text.startswith("Don't I"):
            # Synthetic cross-word retokenization: replace the entire first word.
            return [62] + [3 + ord(c) % 55 for c in text[7:]]
        return [3 + ord(c) % 55 for c in text]


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-4), (torch.bfloat16, 1e-2)])
@pytest.mark.parametrize("bos", [1, None])
def test_kv_incremental_eos_contractions_rollback_and_wait(dtype, tol, bos):
    tok = Tokenizer()
    tok.bos_token_id = bos
    model = tiny().to(dtype)
    lm = we.OLMo2IncrementalScorer(model, tok, batch_size=2)
    bridge = we.WordBoundaryLMScorer(Whisper(), lm, wait_token_id=11)
    state = bridge.initial()
    total = 0
    for t in [0, 1, 2, 11, 3, 4, 5, 6, 7]:
        new, = bridge.extend_batch([(state, t)], 10)
        if t == 11:
            assert new is state
        if t == 2:
            assert new.words == ("don't",)
            assert new.olmo_token_ids[-1] != 2
        if t == 4:
            assert new.words == ("don't", "i'm", "ready", "right")
            assert new.olmo_token_ids[len(lm.prefix)] == 62
            assert state.olmo_token_ids[len(lm.prefix)] != 62
        total += new.olmo_lp - state.olmo_lp
        state = new
        bridge.retain([state])
        # Exercise every possible EOS point including a partial contraction.
        final, = bridge.extend_batch([(state, 10)], 10)
        ids, start = ref.encode_candidate_sequence(tok, normalize(state.text), lm.prefix)
        assert final.olmo_token_ids == tuple(ids) and ids[-1] == 2
        expected, = ref.score_sequences_exact_batches(model, [(ids, start)], "cpu")
        assert abs(total + (final.olmo_lp - state.olmo_lp) - expected) <= tol
        # Also check the KV result before the endpoint precision correction.
        assert abs(lm.scores[tuple(ids)] - expected) <= tol


def test_batch_unique_siblings_share_kv_and_pruning_releases_branches():
    model = tiny()
    calls = []

    def record(_, args, kwargs):
        calls.append((kwargs["input_ids"].tolist(), kwargs["past_key_values"].get_seq_length()))

    model.register_forward_pre_hook(record, with_kwargs=True)
    lm = we.OLMo2IncrementalScorer(model, Tokenizer())
    paths = [(1, 2, 3), (1, 2, 4), (1, 2, 4), (1, 3, 4)]
    scores = lm.incremental_scores([(p, 1, False) for p in paths])
    assert calls == [([[1]], 0), ([[2], [3]], 1)]
    assert scores[1] == scores[2]
    lm.retain([paths[0]])
    assert (1, 3) not in lm.kv and paths[-1] not in lm.scores
    lm.incremental_scores([((1, 2, 3, 4), 3, False)])
    assert calls[-1] == ([[3]], 2) and len(calls) == 3


class Fixed:
    hidden = torch.zeros(1, 1, 2)
    whisper = SimpleNamespace(config=SimpleNamespace(max_target_positions=12, vocab_size=8))
    eos, forbidden, initial, vocab_key = 4, [3], [4], None

    def __init__(self, rows):
        self.rows = rows
        self.step = 0

    def next_logprobs(self, ids, cache, *, step1):
        row = self.rows[min(self.step, len(self.rows) - 1)]
        self.step += 1
        return torch.tensor([row], dtype=torch.float32).expand(len(ids), -1)


class Words(Whisper):
    pieces = ["a ", "b ", "c ", "suppressed "]


def mock_scorer(wait=None):
    def score(ids, start):
        return -float(sum(10 if i != 3 + ord("C") % 55 else 1 for i in ids[start:] if i != 2))
    return we.WordBoundaryLMScorer(Words(), we.IncrementalOLMoScorer(Tokenizer(), score), wait_token_id=wait)


NEG = -math.inf
FIRST = [-1, -2, -3, NEG, NEG]
LAST = [NEG, NEG, NEG, NEG, -1]


def test_fusion_precedes_pruning_and_ilme_preserves_masks():
    view, bg = Fixed([FIRST, LAST]), Fixed([FIRST, LAST])
    found = we.ensemble_beam([view], [1], [7], width=2, background=bg, gamma_bg=0.5,
                             lm_scorer=mock_scorer(), lambda_lm=2, beta_word=0.5, length_penalty=0)
    assert found[0] == we.BeamPath((2,), -4.5, -4.5)
    assert all(3 not in p.tokens and math.isfinite(p.logprob) for p in found)
    narrow = we.ensemble_beam([Fixed([FIRST, LAST])], [1], [7], width=2, lm_scorer=mock_scorer(),
                              shortlist_mult=1)
    assert all((2,) != p.tokens for p in narrow)


def test_wait_outside_lexical_and_eos_outside_shortlist():
    first = FIRST + [-4]
    second = [NEG, NEG, -1, NEG, -20, NEG]
    last = LAST + [NEG]
    paths = we.ensemble_beam([Fixed([first, second, last])], [1], [7], width=1, lm_scorer=mock_scorer(5),
                             shortlist_mult=1, length_penalty=0)
    assert paths == [we.BeamPath((2,), -7, -7)]
    # EOS is worse than the lexical shortlist on step two, but wins overall.
    terminal = [NEG, NEG, -1, NEG, -2]
    found = we.ensemble_beam([Fixed([FIRST, terminal, LAST])], [1], [7], width=1,
                             lm_scorer=mock_scorer(), shortlist_mult=1, length_penalty=0)
    assert found == [we.BeamPath((0,), -13, -13)]


@pytest.mark.parametrize("lm", [True, False])
def test_positive_increments_disable_early_stopping(lm):
    rows = [[-1, NEG, NEG, NEG, NEG], [-9, NEG, NEG, NEG, -1], [NEG, NEG, NEG, NEG, -1]]
    # Width 2 fills finished slots after step 3. A later bonus must still be reachable.
    rows[2][0] = -9
    view = Fixed(rows + [LAST])
    bg = Fixed(rows + [[NEG, NEG, NEG, NEG, -100]])
    kwargs = dict(lm_scorer=mock_scorer()) if lm else dict(background=bg, gamma_bg=0.5)
    found = we.ensemble_beam([view], [1], [7], width=2, length_penalty=0, **kwargs)
    assert view.step == 4
    if not lm:
        assert found[0].tokens == (0, 0, 0)


@pytest.mark.parametrize("width", [1, 2, 3])
def test_none_bit_exact_legacy(width):
    def decode(**kwargs):
        return we.ensemble_beam([Fixed([FIRST, LAST])], [1], [7], width=width, **kwargs)
    expected = [we.BeamPath((i,), -2.0-i, (-2.0-i) / 2**0.2) for i in range(width)]
    assert decode() == decode(lm_scorer=None, lambda_lm=10, beta_word=-100) == expected
    assert decode(background=Fixed([FIRST, LAST]), gamma_step=0.22) == decode(
        background=Fixed([FIRST, LAST]), gamma_bg=0.22, lm_scorer=None)


def test_corpus_excludes_both_fourgrams_and_hashes(tmp_path, monkeypatch):
    cache = tmp_path / "fixture.h5"
    with h5py.File(cache, "w") as f:
        f["train/sentence"] = ["Take this red apple now!"]
        f["val/sentence"] = ["bring the blue book here"]
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        archive.writestr("dialogues_train.txt", "take this red apple now __eou__ take this red apple later "
                         "__eou__ bring the blue book tomorrow __eou__ where are you going today")
    ed = b"chat_history,sys_response,situation\n,bring the blue book here,can we still meet tonight\n"
    monkeypatch.setattr(corpus, "_download_bytes", lambda url, path: ed if path.suffix == ".csv" else payload.getvalue())
    spoken, heldout, stats = train.build_corpus(tmp_path, cache, num_sentences=2, holdout=1)
    assert set(spoken + heldout) == {"where are you going today", "can we still meet tonight"}
    assert stats["excluded_unique"] == 4
    for split in ("train", "val"):
        assert stats[f"excluded_t15_{split}_exact"] == stats[f"excluded_t15_{split}_4gram"] == 1
    assert len(stats["exclusion_sha256"]) == len(stats["corpus_sha256"]) == 64
    assert json.loads((tmp_path / "decontamination.json").read_text()) == stats


def test_lora_targets_native_trainable_count():
    with pytest.raises(ValueError, match="64"):
        train.select_lora_targets(tiny())
    # Materialize only metadata for native-width projections.
    with torch.device("meta"):
        model = Olmo2ForCausalLM(Olmo2Config(vocab_size=100352, hidden_size=2048, intermediate_size=8192,
                                             num_hidden_layers=16, num_attention_heads=16, num_key_value_heads=16))
        assert len(train.install_lora(model)) == 64
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 2_097_152


def test_fp32_merge_training_and_disk_invariance(tmp_path):
    model = tiny(16)
    targets = train.select_lora_targets(model)
    assert len(targets) == 64
    before = train.untouched_hashes(model, targets)
    adapters = train.install_lora(model)
    batch = train.collate_micro_batch([([1, 5, 7, 8], 1, 0.0), ([1, 3, 4], 2, 0.0)], 1, "cpu")
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.001)
    loss = train.spoken_loss(model, adapters, batch)
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
    assert any(torch.count_nonzero(a.b.weight) for a in adapters.values())
    ids = batch[0]
    logits = model.eval()(ids).logits.detach()
    expected = {n: a.base.weight + 2 * (a.b.weight @ a.a.weight) for n, a in adapters.items()}
    train.merge_lora(model, adapters, before)
    for name, weight in expected.items():
        assert torch.equal(model.get_submodule(name).weight, weight)
    assert train.untouched_hashes(model, targets) == before
    torch.testing.assert_close(model(ids).logits, logits, atol=1e-5, rtol=1e-5)
    train.save_merged(model, SimpleNamespace(save_pretrained=lambda d: None), tmp_path / "merged", before)
    restored = Olmo2ForCausalLM.from_pretrained(tmp_path / "merged", local_files_only=True)
    assert train.untouched_hashes(restored, targets) == before
    assert torch.equal(restored(ids).logits, model(ids).logits)


def test_shard_selection_is_causal_only_and_rejects_confirm(tmp_path):
    path = tmp_path / "shard-0.jsonl"
    manifest = dict(cal_select_ids=[4], split_sha256="abc")
    split = SimpleNamespace(reference=lambda i: "a cat")
    row = dict(val_only=True, split="cal_select", trial=4, split_sha256="abc", checkpoint_sha256="ckpt",
               width=32, beam={"C32": [0, 1], "F8": [2]}, texts=["a bat", "a rat", "a cat"],
               lp={"C": [-3, -4, 100], "bg": [-1, -1, 0], "F": [9, 11, 20]})
    path.write_text(json.dumps(row))
    pools, digest = train.load_cal_select([tmp_path], split, manifest)
    assert digest == "ckpt" and pools[0]["texts"] == ["a bat", "a rat"]
    assert pools[0]["scores"].tolist() == pytest.approx([-2.78, -3.78])
    for key, value in [("split", "cal_confirm"), ("trial", 5), ("split_sha256", "other")]:
        path.write_text(json.dumps({**row, key: value}))
        with pytest.raises(ValueError, match="cal_select"):
            train.load_cal_select([path], split, manifest)


def test_summary_word_weighting_and_spelling_marginalization():
    result = wave.decisions(["a", "b", "b"], [-1, -1.1, -1.2])
    assert result["texts"] == ["a", "b"] and result["map"] == result["mbr"] == 1
    rows = []
    for ref_text, ms in (("a", 2), ("b c d", 4)):
        stats = wave.measure(dict(**result, wall_ms=ms), ref_text)
        rows.append(dict(width=8, words=len(ref_text.split()), posthoc=stats, incremental=stats))
    summary = wave.summarize(rows)
    assert summary["posthoc_B8"] == summary["incremental_B8"]
    assert summary["posthoc_B8"]["map_wer_pct"] == 75.0
    assert summary["posthoc_B8"]["oracle_wer_pct"] == 50.0
    assert summary["posthoc_B8"]["wall_ms_per_trial"] == 3.0


def test_matched_arms_real_tiny_causal_decoder_and_every_final_path():
    from test_causal_fettuccine_whisper import TINY_PROMPT, _make_tiny_model

    class ToyWhisper(Whisper):
        prefix_tokens = TINY_PROMPT
        pieces = [" a", "b ", " c", " don't", " i", "'m", " here", " go"]

        def batch_decode(self, paths, **kwargs):
            return [self.decode(path, **kwargs) for path in paths]

    model = _make_tiny_model().eval()
    model.configure("zero_shot", adapt_augment="off")
    model.whisper.config.max_target_positions = len(TINY_PROMPT) + 4
    model.whisper.generation_config.suppress_tokens = list(range(8, 100))
    model.whisper.generation_config.begin_suppress_tokens = [100]
    tok = ToyWhisper()
    lm = we.OLMo2IncrementalScorer(tiny(), Tokenizer())
    bridge = we.WordBoundaryLMScorer(tok, lm)
    bg = we.ProjectedDecoder.silence(model)
    expert = wave.phase.Expert(model, tok, None, "toy", bg)
    raw = torch.randn(40, 16)
    args = SimpleNamespace(gamma_bg=0.22, lambda_lm=0.6, beta_word=1.0, shortlist_mult=4)
    for incremental in (False, True):
        result, pool = wave.run_arm(expert, raw, 0, 4, bridge, args, incremental=incremental)
        assert result["wall_ms"] > 0 and result["texts"]
        assert (pool is None) == incremental
    view = we.ProjectedDecoder.from_encoder(model, wave.phase.causal_encode(model, raw, 0))
    paths = we.ensemble_beam([view], [1], TINY_PROMPT, width=8, lm_scorer=bridge, background=bg, **vars(args))
    ids = [p.tokens for p in paths]
    texts = [normalize(t) for t in tok.batch_decode(ids, skip_special_tokens=True)]
    seqs = [ref.encode_candidate_sequence(lm.tokenizer, t, lm.prefix) for t in texts]
    exact = ref.score_sequences_exact_batches(lm.model, seqs, "cpu")
    ac = view.sequence_scores(ids, TINY_PROMPT)
    silence = bg.sequence_scores(ids, TINY_PROMPT)
    for path, t, a, b, score in zip(paths, texts, ac, silence, exact, strict=True):
        recovered = (path.logprob - a + 0.22 * b + len(t.split())) / 0.6
        assert abs(recovered - score) < 1e-4
