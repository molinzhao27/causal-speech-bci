"""CPU-only batch ownership, staging and end-to-end prefetch regressions."""
import json
import threading
import time
from contextlib import nullcontext
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from test_causal_future_recal import setup_run
from test_fettuccine_frontier_teacher import assert_state_equal, fake_g2p
import train_causal_fettuccine as causal
import train_fettuccine_whisper as frontier
from bit_experiments import causal_fettuccine_whisper as cw, fettuccine_data as fd


@pytest.mark.parametrize("depth", [-1, 0, 1, 2])
def test_prefetch_order_and_owner(depth, monkeypatch):
    owner = threading.current_thread()
    threads = []

    def batches():
        for i in range(17):
            threads.append(threading.current_thread())
            yield i

    if depth <= 0:
        monkeypatch.setattr(fd, "Thread", lambda **kw: pytest.fail("synchronous mode created a thread"))
    with fd.prefetch_iter(batches, depth) as stream:
        assert list(stream) == list(range(17))
    producer, = set(threads)
    assert (producer is owner) == (depth <= 0)
    assert producer is owner or not producer.is_alive()


@pytest.mark.parametrize("exit_mode", ["break", "exception", "interrupt"])
def test_full_queue_consumer_exit_joins_producer(exit_mode):
    ahead, closed = threading.Event(), threading.Event()
    producer = []

    def batches():
        producer.append(threading.current_thread())
        try:
            for i in range(100):
                if i == 2:
                    ahead.set()  # With capacity one, put(2) now needs a consumer.
                yield i
        finally:
            closed.set()

    error = {"exception": RuntimeError, "interrupt": KeyboardInterrupt}.get(exit_mode)
    with pytest.raises(error) if error else nullcontext():
        with fd.prefetch_iter(batches, 1) as stream:
            for item in stream:
                assert item == 0 and ahead.wait(1)
                start = time.monotonic()
                if error:
                    raise error()
                break
    assert not producer[0].is_alive() and closed.is_set()
    assert time.monotonic() - start < 1


@pytest.mark.parametrize("depth", [0, 2])
def test_producer_error_before_first_item(depth):
    failure = ValueError("failed to open batch source")

    def batches():
        raise failure

    with pytest.raises(ValueError) as caught:
        with fd.prefetch_iter(batches, depth) as stream:
            next(stream)
    assert caught.value is failure


@pytest.mark.parametrize("read_next", [True, False])
def test_producer_failure_preempts_backlog_and_joins(read_next):
    failed = threading.Event()
    producer = []
    failure = RuntimeError("bad training example")

    def batches():
        producer.append(threading.current_thread())
        yield 1
        yield 2
        raise failure

    # Notify when the exception handler publishes the end marker, with both slots occupied.
    put = fd.Queue.put
    def observe_put(self, item, *args, **kwargs):
        if item not in (1, 2):
            failed.set()
        return put(self, item, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(fd.Queue, "put", observe_put)
        if read_next:
            with fd.prefetch_iter(batches) as stream:
                assert failed.wait(1)
                with pytest.raises(RuntimeError) as caught:
                    next(stream)
        else:
            with pytest.raises(RuntimeError) as caught:
                with fd.prefetch_iter(batches):
                    assert failed.wait(1)
    assert caught.value is failure and not producer[0].is_alive()


@pytest.mark.parametrize("kind", ["frontier", "dual", "legacy"])
def test_cuda_staging_uses_pinned_nonblocking_copies_on_cpu(monkeypatch, kind):
    from test_causal_fettuccine_whisper import (
        TINY_EOS, TINY_IN_CHANNELS, TINY_PAD, TINY_PROMPT, TINY_WIDTHS, _make_tiny_backbone, _make_tiny_model,
    )

    cuda = torch.device("cuda")  # Only the requested destination. Every tensor stays on CPU.
    owner = threading.current_thread()
    pinned, copied = [], []
    original_to = torch.Tensor.to

    def pin(tensor):
        assert tensor.device.type == "cpu" and threading.current_thread() is not owner
        pinned.append(tensor)
        return tensor

    def transfer(tensor, *args, **kwargs):
        if any(x is tensor for x in pinned):
            assert threading.current_thread() is owner and kwargs["non_blocking"] is True
            # The simulated encoder produces CPU logits, so decoder IDs follow it to CPU.
            assert args[0] == (cuda if tensor.is_floating_point() else torch.device("cpu"))
            copied.append(tensor)
            return tensor
        if args and isinstance(args[0], torch.device) and args[0].type == "cuda":
            pytest.fail("a CUDA transfer bypassed host staging")
        return original_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "pin_memory", pin)
    monkeypatch.setattr(torch.Tensor, "to", transfer)
    monkeypatch.setattr(fd, "autocast", lambda _: nullcontext())
    trials = [torch.zeros(n, TINY_IN_CHANNELS) for n in (33, 45)]
    targets = [[1, TINY_EOS], [2, 3, TINY_EOS]]
    assert fd.pin_for_training(trials[0], torch.device("cpu")) is trials[0] and not pinned
    model = (fd.FettuccineWhisper(_make_tiny_backbone(), TINY_WIDTHS, in_channels=TINY_IN_CHANNELS)
             if kind == "frontier" else _make_tiny_model())
    optimizer = torch.optim.SGD(model.parameters(), lr=.01)

    def batches():
        xs = [fd.pin_for_training(x, cuda) for x in trials]
        examples = [dict(spikes=x, target=t, crop_bins=16, crop_target=[TINY_EOS] if i == 0 else [],
                         jitter=False, ctc_target=[2]) for i, (x, t) in enumerate(zip(xs, targets, strict=True))]
        staged = (causal.prepare_decoder_batches(examples, 2, TINY_PROMPT, TINY_PAD, 32, .25, cuda)
                  if kind == "dual" else None)
        yield xs, examples, staged

    with fd.prefetch_iter(batches) as stream:
        xs, examples, staged = next(stream)
        if kind == "frontier":
            fd.train_batch(model, optimizer, xs, targets, TINY_PROMPT, 2, cuda)
        elif kind == "dual":
            assert staged[0][0].tolist() == [
                [[*TINY_PROMPT, 1, TINY_PAD], [*TINY_PROMPT, 2, 3]],
                [[-100, -100, 1, TINY_EOS, -100], [-100, -100, 2, 3, TINY_EOS]],
            ]
            causal.train_dual_view_batch(model, optimizer, examples, TINY_PROMPT, 2, cuda, crop_weight=.25,
                                         lambda_ctc=.1, silence_ctc_weight=.2, decoder_batches=staged)
        else:
            causal.train_causal_batch(model, optimizer, examples, TINY_PROMPT, 2, cuda,
                                      lambda_ctc=.1, silence_ctc_weight=.2)
    assert [id(x) for x in pinned] == [id(x) for x in copied]


def write_intervals(cache, aligner, path, *, all_days):
    """Six aligned words with pre-onset silence for both word transforms and Conv-FT probes."""
    arrays = {}
    with h5py.File(cache, "r+") as f:
        tr, va = (fd.CacheSplit(f, name) for name in ("train", "val"))
        manifest = fd.manifest(tr, va, all_days=all_days, pretrain_max_day=None if all_days else 15)
        for split in (tr, va):
            ids = split.indices(manifest["past"])
            sentences = [" world today now world today now"] * len(ids)
            split.group["sentence"][ids] = sentences
            intervals = [(560 + 140*i, 640 + 140*i) for i in range(6)]
            for key, value in dict(trial_ids=ids, days=split.days[ids], n_bins=np.diff(split.offsets)[ids],
                                   word_intervals_ms=intervals * len(ids), sentences=sentences,
                                   word_intervals_offsets=np.arange(len(ids)+1)*6,
                                   word_intervals_valid=[1]*len(ids)).items():
                arrays[split.group.name.strip("/") + "/" + key] = value
    np.savez(path, **arrays)
    fd.write_json(path.with_suffix(".json"), dict(scope="past_only_from_scratch", manifest=manifest,
                  pretrain_max_day=max(manifest["past"]), ctc_checkpoint_sha256=causal.align_mod.file_sha256(aligner),
                  npz_sha256=causal.align_mod.file_sha256(path)))


def compare_training(trainer, argv, directory, monkeypatch):
    """Compare raw and EMA weights, optimizer slots, batch metrics, validation and complete model state."""
    results = []
    for depth in (0, 2):
        out = directory / str(depth)
        models = []
        namespace, name = (cw, "load_causal_model") if trainer is causal else (fd, "load_model")
        load = getattr(namespace, name)

        def capture(*args, **kw):
            model, tokenizer = load(*args, **kw)
            models.append(model)
            return model, tokenizer

        prefetch = fd.prefetch_iter
        producers = []

        def check_owner(produce, maxsize):
            def checked():
                source = produce()
                while True:
                    producers.append(threading.current_thread())
                    # Synchronous preparation is isolated from updates, so its RNG can be checked directly.
                    before = torch.get_rng_state() if depth == 0 else None
                    batch = next(source, None)
                    if before is not None:
                        assert torch.equal(torch.get_rng_state(), before)
                    if batch is None:
                        return
                    yield batch
            assert maxsize == depth
            return prefetch(checked, maxsize)

        with monkeypatch.context() as patch:
            patch.setattr(namespace, name, capture)
            patch.setattr(fd, "prefetch_iter", check_owner)
            args = trainer.parser().parse_args([*argv, "--prefetch-batches", str(depth), "--out", str(out)])
            summary = trainer.run(args)
        assert producers and all((p is threading.current_thread()) == (depth == 0) for p in producers)
        assert depth == 0 or all(not p.is_alive() for p in producers)
        assert len(models) == 1
        state = torch.load(out / "LAST.pt", weights_only=True)
        info = fd.read_run_info(out)
        assert "prefetch_batches" not in info["settings"]
        assert len(state["history"]) == 2
        for row in state["history"]:
            row.pop("wall_s", None)
            assert row["steps"] >= 3 and row["val"]["trials"] > 0
        marker = (json.loads((out / "sync_meta.json").read_text())["run_id"] if trainer is causal
                  else state["run_id"])
        results.append((summary, info, marker, state, models[0].state_dict()))
    for a, b in zip(*results, strict=True):
        assert_state_equal(a, b)
    # A prefetch change on resume must accept a checkpoint written with the other setting.
    args.prefetch_batches, args.resume = 0, True
    assert trainer.run(args) == summary
    return results[0][3]["history"], directory / "0" / "BEST.pt"


@pytest.mark.parametrize("setup_run", ["asymmetric_t12"], indirect=True)
def test_two_epoch_frontier_dual_view_and_convft(setup_run, fake_g2p, tmp_path, monkeypatch):
    # Exercise the production word cache with different phoneme targets after cropping or splicing.
    fake_g2p.side_effect = lambda: SimpleNamespace(cmu={
        "hello": [["HH", "AH0", "L", "OW1"]], "world": [["W", "ER1", "L", "D"]],
        "today": [["T", "AH0", "D", "EY1"]], "now": [["N", "AW1"]],
    })
    argv, aligner = setup_run
    cache = argv[argv.index("--cache") + 1]
    source = tmp_path / "gate1"
    monkeypatch.setattr(cw, "WHISPER_WAIT_ID", fd.read_run_info(source)["wait_token_id"])
    path = tmp_path / "aligned.npz"
    write_intervals(cache, aligner, path, all_days=True)
    common = ["--cache", cache, "--all-days", "--val-only", "--device", "cpu", "--alignments", str(path),
              "--hf-model", str(source / "backbone"), "--adapter-widths", "16,12,12,12", "--epochs", "2",
              "--batch-size", "3", "--micro-batch-size", "2", "--eval-every", "1", "--lora-start-epoch", "0",
              "--word-splice-prob", ".6", "--word-gain-sd", ".2", "--word-warp-prob", ".8", "--word-crop-prob", ".4",
              "--day-input-mode", "shift_scale_ortho", "--day-identity-dropout", ".2", "--ema-decay", ".9",
              "--max-tokens", "2"]
    _, teacher = compare_training(frontier, [*common, "--dataset-preset", "t12", "--aux-ctc-type", "phoneme41",
                                             "--aux-ctc-weight", ".2"], tmp_path / "teacher", monkeypatch)
    opts = [*common, "--teacher-ckpt", str(teacher), "--kd-logit-weight", ".25", "--kd-hidden-weight", ".2",
            "--kd-hidden-lag-bins", "2", "--aux-phoneme-ctc-weight", ".1", "--dual-view-crop-weight", ".3",
            "--prefix-sink-bins", "4", "--unet-causal-mode", "frame_ln", "--ctc-tap", "adapter",
            "--max-source-positions", "400", "--full-jitter-max", "2", "--final-flush-pad-ms", "80",
            "--dual-mask-bidir-prob", ".3", "--stop-token", "nocaptions", "--prefix-eval-max-trials", "2"]
    history, parent = compare_training(causal, opts, tmp_path / "student", monkeypatch)
    for row in history:
        assert min(row[key] for key in ("kd_logit_loss", "kd_hidden_loss", "phoneme_ctc_loss", "crop_ce_loss")) > 0
    opts += ["--init-from-ckpt", str(parent), "--midpause-aug-prob", ".2", "--twoturn-aug-prob", ".3",
             "--long-silence-neg-prob", ".25", "--long-silence-quanta-range", "1,2"]
    composite_source_counts = set()
    example = causal.ConversationalMixture.example

    def observe(*args, **kwargs):
        ex = example(*args, **kwargs)
        if not ex["standard"]:
            composite_source_counts.add(len(ex["kd_sources"]))
        return ex

    monkeypatch.setattr(causal.ConversationalMixture, "example", observe)
    history, _ = compare_training(causal, opts, tmp_path / "child", monkeypatch)
    assert composite_source_counts == {0, 1, 2}  # silence, midpause, two turns
    assert all("conv_eligible" in row and row["val_prefix"]["long_silence_wait_rate_n"] > 0 for row in history)


@pytest.mark.parametrize("setup_run", ["historical_t12"], indirect=True)
def test_two_epoch_chronological_legacy_batches(setup_run, tmp_path, monkeypatch):
    argv, aligner = setup_run
    cache = argv[argv.index("--cache") + 1]
    source = tmp_path / "gate1"
    monkeypatch.setattr(cw, "WHISPER_WAIT_ID", fd.read_run_info(source)["wait_token_id"])
    path = tmp_path / "aligned.npz"
    write_intervals(cache, aligner, path, all_days=False)
    args = ["--cache", cache, "--val-only", "--device", "cpu", "--alignments", str(path), "--pretrain-max-day", "15",
            "--hf-model", str(source / "backbone"), "--adapter-widths", "16,12,12,12", "--epochs", "2",
            "--batch-size", "4", "--micro-batch-size", "2", "--max-tokens", "2", "--eval-every", "1",
            "--max-source-positions", "128", "--prefix-eval-max-trials", "2"]
    history, _ = compare_training(causal, args, tmp_path / "student", monkeypatch)
    assert all(0 < row["crop_frac"] < 1 and "kd_logit_loss" not in row for row in history)
