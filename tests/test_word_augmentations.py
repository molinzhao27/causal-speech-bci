"""CPU tests for shared aligned word augmentation and per-day array maps."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bit_experiments.word_augmentations import (
    DayInputAlignment, SameDaySplicePool, augment_words, bins_to_ms, ms_to_bins,
)


@pytest.fixture(scope="module", autouse=True)
def cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def apply(x, text, intervals, seed=0, **opts):
    params = dict(word_warp_prob=0, word_crop_prob=0, word_gain_sd=0)
    params.update(opts)
    return augment_words(x, text, intervals, rng=np.random.default_rng(seed), **params)


def assert_aligned(x, text, intervals):
    assert len(text.split()) == len(intervals)
    last = 0
    for a, b in intervals:
        assert last <= a < b <= len(x)
        last = b


def test_verified_loader_units_and_missing():
    # Half-open endpoints as returned by load_and_verify_alignments, sampled at 80 ms.
    ms = [(80, 320), (400, 560)]
    assert ms_to_bins(ms) == [(4, 16), (20, 28)]
    assert bins_to_ms(ms_to_bins(ms)) == ms
    assert ms_to_bins([(39, 81)]) == [(1, 5)]
    assert ms_to_bins(None) is None and bins_to_ms(None) is None


@pytest.mark.parametrize("text,intervals", [
    ("some words", None), ("two words", []), ("single", [(0, 4)]),
    ("too many words", [(0, 4), (4, 6)]), ("bad overlap", [(1, 4), (3, 6)]),
    ("outside right", [(1, 4), (5, 20)]), ("outside left", [(-1, 2), (3, 4)]),
    ("empty interval", [(0, 0), (1, 2)]), ("fractional bins", [(0.1, 2), (3, 5)]),
    ("malformed pair", [(0,), (3, 5)]),
])
def test_invalid_alignment_passes_through(text, intervals):
    x = torch.randn(10, 2)
    rng = np.random.default_rng(42)
    prior = rng.bit_generator.state
    y, t, iv = augment_words(x, text, intervals, rng=rng, word_splice_prob=1)
    assert y is x and t == text and iv is intervals
    assert rng.bit_generator.state == prior


def test_disabled_and_unit_warp_preserve_data():
    x = torch.randn(12, 2)
    iv = [(0, 2), (2, 3), (6, 12)]
    for p in (0, 1):
        y, t, new = apply(x, "a b c", iv, word_warp_prob=p, word_warp_range=(1, 1))
        assert y is x and t == "a b c" and new == iv


@pytest.mark.parametrize("opts", [
    {"word_gain_sd": float("nan")}, {"word_warp_range": (1.2, .9)},
    {"word_splice_prob": 2}, {"max_bins": 0}, {"margin_bins": (4, 3)},
])
def test_reject_invalid_augmentation_configuration(opts):
    with pytest.raises(ValueError):
        apply(torch.ones(8, 2), "one two", [(1, 2), (4, 6)], **opts)


def test_warp_interpolates_every_word_and_silence_independently():
    x = torch.arange(10, dtype=torch.float32)[:, None]
    iv = [(2, 4), (6, 8)]
    y, t, new = apply(x, "A  B!", iv, word_warp_prob=1, word_warp_range=(2, 2))
    expected = torch.tensor([0., .25, .75, 1.]).repeat(5) + torch.arange(0, 10, 2).repeat_interleave(4)
    torch.testing.assert_close(y[:, 0], expected, rtol=0, atol=0)
    assert new == [(4, 8), (12, 16)] and t == "A  B!"
    torch.testing.assert_close(x[:, 0], torch.arange(10.))
    assert_aligned(y, t, new)


@pytest.mark.parametrize("iv", [[(0, 1), (1, 2), (8, 12)], [(1, 2), (3, 7), (7, 11)]])
def test_random_warp_monotonic_reproducible_and_capped(iv):
    x = torch.randn(12, 3, dtype=torch.float64)
    for seed in range(40):
        opts = dict(word_warp_prob=1, word_warp_range=(.1, 3), max_bins=18)
        y, t, new = apply(x, "a b c", iv, seed, **opts)
        y2, t2, new2 = apply(x, "a b c", iv, seed, **opts)
        assert y.dtype == x.dtype and len(y) <= 18
        assert torch.equal(y, y2) and t == t2 and new == new2
        assert_aligned(y, t, new)
    y, _, new = apply(x, "a b c", iv, word_warp_prob=1, word_warp_range=(1e30, 1e30), max_bins=12)
    assert y is x and new == iv


def test_gain_matches_expected_clamped_word_scalars_preserves_silence():
    iv = [(1, 3), (4, 6), (6, 9), (11, 13)]
    x = torch.rand(16, 4) + .1
    for sd in (.6, 2000):
        y, t, mapped = apply(x, "A B C D", iv, seed=3, word_gain_sd=sd)
        expected = torch.ones(16)
        factors = np.exp(np.clip(np.random.default_rng(3).normal(0, sd, 4), -np.log(4), np.log(4)))
        for (a, b), f in zip(iv, factors, strict=True):
            expected[a:b] = f
        torch.testing.assert_close(y, x * expected[:, None], atol=0, rtol=0)
        assert t == "A B C D" and mapped == iv and y.data_ptr() != x.data_ptr()
        if sd > 1:
            assert expected.min() == .25 and expected.max() == 4


@pytest.mark.parametrize("margin", [3, 48])
def test_contiguous_crop_preserves_original_substring_and_limits_margin_to_silence(margin):
    x = torch.arange(68)[:, None].float()
    iv = [(8, 12), (24, 28), (40, 44), (56, 60)]
    y, t, mapped = apply(x, "One  Two Three! Four.", iv, word_crop_prob=1, margin_bins=(margin, margin))
    lo = max(0, 8 - margin)
    hi = min(56, 44 + margin)
    assert t == "One  Two Three!"
    assert torch.equal(y, x[lo:hi]) and mapped == [(a - lo, b - lo) for a, b in iv[:3]]
    assert_aligned(y, t, mapped)


class TrainFixture:
    """CacheSplit interface with split-local IDs. Record all lazy donor reads."""

    def __init__(self, iv=None):
        self.group = SimpleNamespace(name="/train")
        self.days = [7, 7, 8, 7]
        self.texts = ["One  Two Three! Four.", "Five Six Seven Eight", "Wrong Day Words Here", "Outside The Allowed Set"]
        self.iv = iv if iv is not None else [(8, 12), (24, 28), (40, 44), (56, 60)]
        self.signals = [torch.full((max(b for a, b in self.iv) + (8 if iv is None else 0), 3), k * 100.)
                        for k in range(len(self.days))]
        for k, x in enumerate(self.signals):
            for i, (a, b) in enumerate(self.iv):
                x[a:b] = 10 * k + i + 1
        self.reads = []

    def reference(self, i):
        self.reads.append(("text", i))
        return self.texts[i]

    def spikes(self, i):
        self.reads.append(("spikes", i))
        return self.signals[i]

    def pool(self, ids=(0, 1, 2)):
        return SameDaySplicePool(self, ids, {i: bins_to_ms(self.iv) for i in range(len(self.days))})

    def splice(self, pool, seed=0, **opts):
        params = dict(splice_pool=pool, word_splice_prob=1, split="train", day_idx=7, trial_id=0)
        params.update(opts)
        return apply(self.signals[0], self.texts[0], self.iv, seed, **params)


@pytest.mark.parametrize("seed,expected,intervals", [
    (0, "One Five Two Three! Six Four.", [(8,12), (18,22), (28,32), (44,48), (54,58), (64,68)]),
    (2, "One Six Seven Eight Two Three! Four.", [(8,12), (18,22), (34,38), (50,54), (60,64), (76,80), (92,96)]),
])
def test_one_and_two_spliced_spans_with_exact_crossfades(seed, expected, intervals):
    cache = TrainFixture()
    pool = cache.pool()
    assert not cache.reads
    y, t, mapped = cache.splice(pool, seed)
    assert t == expected and mapped == intervals
    assert cache.reads == [("spikes", 1), ("text", 1)]
    expected_values = dict(zip((cache.texts[0] + " " + cache.texts[1]).split(), [1, 2, 3, 4, 11, 12, 13, 14]))
    for word, (lo, hi) in zip(t.split(), mapped, strict=True):
        assert torch.all(y[lo:hi] == expected_values[word])
    torch.testing.assert_close(y[14:18, 0], torch.tensor([20., 40., 60., 80.]))
    torch.testing.assert_close(y[22:26, 0], torch.tensor([80., 60., 40., 20.]) if seed == 0 else torch.full((4,), 100.))
    if seed == 0:
        torch.testing.assert_close(y[50:54, 0], y[14:18, 0])
        torch.testing.assert_close(y[58:62, 0], y[22:26, 0])
    assert_aligned(y, t, mapped)


def test_splice_requires_train_pool_and_known_same_day_train_recipient():
    cache = TrainFixture()
    pool = cache.pool()
    for opts in ({"split": "val"}, {"split": None}, {"day_idx": 8}, {"trial_id": 3},
                 {"trial_id": 2, "day_idx": 8}, {"day_idx": None}, {"trial_id": None}):
        y, text, new = cache.splice(pool, **opts)
        assert y is cache.signals[0] and text == cache.texts[0] and new == cache.iv
    assert not cache.reads
    cache.group.name = "/val"
    with pytest.raises(ValueError, match="train"):
        cache.pool()


def test_splice_handles_touching_words_cap_and_invalid_donor():
    cache = TrainFixture([(0, 1), (1, 2), (2, 3), (3, 4)])
    pool = cache.pool()
    for seed in range(30):
        y, t, new = cache.splice(pool, seed)
        assert len(new) > 4
        assert_aligned(y, t, new)
        assert all(b - a == 1 for a, b in new)
    y, t, new = cache.splice(pool, max_bins=4)
    assert y is cache.signals[0] and t == cache.texts[0] and new == cache.iv
    cache.texts[1] = "mismatch"
    assert cache.splice(pool)[0] is cache.signals[0]


def test_all_transforms_compose_deterministically_without_changing_sources():
    cache = TrainFixture()
    pool = cache.pool()
    original = [s.clone() for s in cache.signals]
    for seed in range(20):
        opts = dict(word_crop_prob=1, word_warp_prob=1, word_gain_sd=.6, max_bins=100)
        y, t, new = cache.splice(pool, seed, **opts)
        y2, t2, new2 = cache.splice(pool, seed, **opts)
        assert torch.equal(y, y2) and t == t2 and new == new2 and len(y) <= 100
        assert_aligned(y, t, new)
    assert all(torch.equal(s, initial) for s, initial in zip(cache.signals, original, strict=True))


def perturb(adapter, seed=32):
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in adapter.parameters():
            param.normal_(std=.06, generator=gen)


@pytest.mark.parametrize("channels", [256, 512])
@pytest.mark.parametrize("mode", ["ortho", "shift_scale_ortho"])
def test_exact_identity_physical_blocks_and_fused_export(channels, mode):
    module = DayInputAlignment(channels, day_ids=[2, 9], mode=mode)
    x = torch.randn(4, 9, channels)
    x[..., :2] = torch.tensor([0., -0.])
    days = torch.tensor([9, 2, 99, 9])
    for dtype in (torch.float32, torch.float64, torch.bfloat16):
        xx = x.to(dtype)
        assert torch.equal(module(xx, days).contiguous().view(torch.uint8), xx.view(torch.uint8))
    w, b = module.export_effective_affine(9)
    assert torch.equal(w, torch.eye(channels)) and torch.count_nonzero(b) == 0
    fitted = module.maps["9"]
    perturb(fitted)

    # Independent physical map in native TX-then-SBP order.
    electrodes = ([list(range(32, 96)), [*range(32), *range(96, 128)]] if channels == 256 else
                  [list(range(i, i + 64)) for i in range(0, 256, 64)])
    groups = torch.tensor([e + [i + channels // 2 for i in e] for e in electrodes])
    ids = torch.empty(channels, dtype=torch.long)
    ids[groups] = torch.arange(len(groups))[:, None]
    w, b = module.export_effective_affine(9)
    assert torch.count_nonzero(w[ids[:, None] != ids]) == 0
    rotation = w / (1 + fitted.delta_gain.detach()) if mode.startswith("shift") else w
    assert torch.linalg.norm(rotation.T @ rotation - torch.eye(channels)).item() < 1e-5
    for g in groups:
        assert (rotation[g[:, None], g] - torch.eye(128)).abs().max() > .01
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = module(x, days)
    torch.testing.assert_close(y[[0, 3]], fitted(x[[0, 3]]), atol=1e-5, rtol=0)
    torch.testing.assert_close(y[[0, 3]], F.linear(x[[0, 3]], w, b), atol=1e-5, rtol=0)
    assert torch.equal(y[1:3], x[1:3])
    unknown_w, unknown_b = module.export_effective_affine(99)
    assert torch.equal(unknown_w, torch.eye(channels)) and torch.count_nonzero(unknown_b) == 0


def test_selected_days_get_gradients_at_identity():
    m = DayInputAlignment(256, 3, mode="shift_scale_ortho")
    x = torch.randn(4, 5, 256, requires_grad=True)
    (m(x, [1, 99, 1, 2]) * torch.randn_like(x)).sum().backward()
    assert torch.all(x.grad.abs().sum(-1) > 0)
    for day in ("1", "2"):
        assert all(p.grad is not None and torch.count_nonzero(p.grad) for p in m.maps[day].parameters())
    assert all(p.grad is None for p in m.maps["0"].parameters())


def test_dropout_bypasses_per_sample_only_during_training():
    m = DayInputAlignment(256, 1, mode="ortho", identity_dropout=1)
    perturb(m.maps["0"])
    x = torch.randn(1, 3, 256).expand(64, -1, -1)
    ids = [0] * len(x)
    assert m.train()(x, ids) is x
    y = m.eval()(x, ids)
    assert torch.all((x != y).any(-1))
    m.identity_dropout = .5
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        mixed = m.train()(x, ids)
    skipped = (mixed == x).all(-1).all(-1)
    assert 0 < skipped.sum() < len(x)
    torch.testing.assert_close(mixed[~skipped], y[~skipped], rtol=0, atol=0)


def test_none_mode_sparse_day_checkpoint_and_native_state_dict(tmp_path):
    identity = DayInputAlignment(3, 2)
    assert not list(identity.parameters())
    x = torch.randn(2, 3)
    assert identity(x, [0, 99]) is x
    w, b = identity.export_effective_affine(0)
    assert torch.equal(F.linear(x, w, b), x)

    m = DayInputAlignment(256, day_ids=[9, 42], mode="shift_scale_ortho", identity_dropout=.25)
    perturb(m.maps["42"])
    x = torch.randn(3, 4, 256)
    days = [42, 8, 9]
    y = m.eval()(x, days)
    path = tmp_path / "days.pt"
    m.save(path)
    restored = DayInputAlignment.load(path).eval()
    assert (restored.day_ids, restored.identity_dropout, restored.mode) == ((9, 42), .25, "shift_scale_ortho")
    assert torch.equal(restored(x, days), y)
    specific = DayInputAlignment(256, day_ids=[42, 9], mode=m.mode).eval()
    specific.load_state_dict(m.state_dict())
    assert torch.equal(specific(x, days), y)


@pytest.mark.parametrize("opts", [
    {}, {"day_ids": []}, {"day_ids": [2, 2]}, {"num_days": 1, "day_ids": [0]},
    {"num_days": 1, "mode": "affine"}, {"num_days": 1, "identity_dropout": 1.1},
    {"num_days": 2, "mode": "ortho", "in_channels": 127},
])
def test_invalid_day_configuration(opts):
    with pytest.raises(ValueError):
        DayInputAlignment(**opts)


def test_batch_shape_validation():
    m = DayInputAlignment(3, 1)
    with pytest.raises(ValueError, match="in_channels"):
        m(torch.ones(2, 3, 4), [0, 0])
    with pytest.raises(ValueError, match="per sample"):
        m(torch.ones(2, 3), [0])
