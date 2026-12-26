"""CPU oracles for Qwen3.5 prefix reuse, scoring boundaries and live decisions.

Keep the actual head geometry. Only the toy transformer's residual stream,
MLP and vocabulary are small. No model assets, recordings or GPU are needed.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mobile/iphone_causal_bci/Verification"))
from qwen35_reference import FORMATS, sentence, tokenize


PREFIXES = (0, 1, 2, 3, 4, 12, 64, 70)
FORKS = [(1,), (1, 2, 3), (1, 2, 4), (1, 5), (6, 7), (1, 2, 3)]
TOL = {np.float64: 9e-14, np.float32: 9e-6}


def trie(paths):
    """The root (-1) represents the entire prefix already in the cache."""
    rows, parents = {(): -1}, []
    for path in paths:
        for i in range(1, len(path) + 1):
            if path[:i] not in rows:
                rows[path[:i]] = len(parents)
                parents.append(rows[path[:i - 1]])
    return rows, parents


def ancestors(parents, row):
    while row != -1:
        yield row
        row = parents[row]


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def rms(x, weight):
    return x * (1 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)) * weight


def delta_prep(mixed, parents, conv, ab, gate, cache=None):
    """q35DeltaPrep[Cached]. ab contains the two per-head projection results."""
    y = np.zeros_like(mixed)
    if cache is None:
        # Full-trie convolution. A zero sentinel is its own parent.
        source = np.vstack((mixed, np.zeros_like(mixed[:1])))
        parent = np.array([*parents, -1])
        row = np.arange(len(parents))
        for weight in conv[::-1]:
            y += source[row] * weight
            row = parent[row]
    else:
        for t in range(len(parents)):
            row = t
            tail_steps = 0
            for tap in range(4):
                if row != -1:
                    y[t] += mixed[row] * conv[3 - tap]
                    row = parents[row]
                    tail_steps += 1
                elif tap - tail_steps < min(cache.length, 3):
                    y[t] += cache.history[2 - (tap - tail_steps)] * conv[3 - tap]

    q, k, v = silu(y).reshape(len(y), 3, 16, 128).transpose(1, 0, 2, 3)
    q *= 0.08838834764831845 / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6)
    k *= 1 / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
    a, b = np.split(ab, 2, axis=-1)
    u = a + gate[16:32]
    z = np.exp(-np.abs(u))
    dt = np.maximum(u, 0) + np.where(z < 1e-4, z, np.log(1 + z))
    decay = np.exp(-np.exp(gate[:16]) * dt)
    return q, k, v, decay[..., None], sigmoid(b)[..., None]


def delta_read(factors, parents, z, gate, cache=None, start=0):
    q, k, v, decay, beta = factors
    output = np.zeros_like(q[start:])
    for t, y in enumerate(output, start):
        query = q[t]
        for i in ancestors(parents, t):
            c = beta[i] * (query * k[i]).sum(-1, keepdims=True)
            y += c * v[i]
            query = decay[i] * (query - c * k[i])
        if cache is not None and cache.length:
            y += np.einsum("hi,hij->hj", query, cache.state)
    return rms(output, gate[32:]) * silu(z[start:].reshape(output.shape))


def dense_step(state, k, v, decay, beta):
    s = decay[..., None] * state
    error = v - np.einsum("hi,hij->hj", k, s)
    return s + (beta * k)[..., None] * error[:, None, :]


class DeltaCache:
    def __init__(self, dtype):
        # Poison uninitialized storage. Multiplying by zero cannot hide a bad read.
        self.state = np.full((16, 128, 128), np.nan, dtype)
        self.history = np.full((3, 6144), np.nan, dtype)
        self.length = 0

    def update(self, mixed, factors, count):
        _, k, v, decay, beta = factors
        if count and not self.length:
            self.state.fill(0)
        for t in range(count):
            s = self.state * decay[t, :, :, None]
            # Eight SIMD groups share a column tile. Each owns 16 key rows
            # and contributes one vector to k^T s before any rank-one writes.
            partial_ks = np.einsum("hgr,hgrj->ghj", k[t].reshape(16, 8, 16),
                                   s.reshape(16, 8, 16, 128))
            error = v[t] - partial_ks.sum(axis=0)
            self.state = s + k[t, :, :, None] * (beta[t] * error)[:, None, :]
        if count:
            # Snapshot before writing any destination (overlap for count 1, 2).
            old = self.history.copy() if self.length else np.zeros_like(self.history)
            for slot in range(3):
                source = slot + count
                self.history[slot] = old[source] if source < 3 else mixed[source - 3]
            self.length += count


@pytest.fixture(scope="module", params=[np.float64, np.float32])
def delta_data(request):
    """Amortize the long, identical prefix across the boundary grid."""
    dtype = request.param
    rng = np.random.default_rng(655)
    mixed = rng.normal(size=(84, 6144)).astype(dtype)
    z = rng.normal(size=(84, 2048)).astype(dtype)
    conv = rng.normal(0, .5, (4, 6144)).astype(dtype)
    ab = rng.normal(size=(84, 32)).astype(dtype)
    gate = np.r_[rng.uniform(-3, 0, 16), rng.uniform(-3, 1, 16), rng.uniform(.7, 1.3, 128)].astype(dtype)
    gate[16:18] = [-12, 12]  # both tails of the kernel's softplus approximation
    factors = delta_prep(mixed, list(range(-1, len(mixed) - 1)), conv, ab, gate)
    state = np.zeros((16, 128, 128), dtype)
    states = {0: state}
    for pos in range(max(PREFIXES)):
        state = dense_step(state, *(x[pos] for x in factors[1:]))
        if pos + 1 in PREFIXES:
            states[pos + 1] = state
    return dtype, mixed, z, conv, ab, gate, states


@pytest.mark.parametrize("prefix_len", PREFIXES)
@pytest.mark.parametrize("delta_l", [0, 1, 2, 3, 5])
def test_delta_fused_advance_and_branching_score(delta_data, prefix_len, delta_l):
    dtype, mixed, z, conv, ab, gate, states = delta_data
    trunk = tuple(range(10, 10 + delta_l))
    paths = [trunk + fork for fork in FORKS]
    rows, parents = trie(paths)
    assert len(rows) - 1 == delta_l + 7 and rows[paths[0]] == parents[rows[trunk + (1, 2)]]
    stop = prefix_len + len(parents)
    full = list(range(-1, prefix_len - 1)) + [prefix_len + p for p in parents]
    reference = delta_prep(mixed[:stop], full, conv, ab[:stop], gate)
    expected = delta_read(reference, full, z[:stop], gate, start=prefix_len)
    cache = DeltaCache(dtype)
    if prefix_len:
        cache.state = states[prefix_len].copy()
    cache.length = prefix_len
    cache.history[max(0, 3 - prefix_len):] = mixed[:prefix_len][-3:]

    def read_tail(offset, tree):
        span = slice(prefix_len + offset, stop)
        factors = delta_prep(mixed[span], tree, conv, ab[span], gate, cache)
        actual = delta_read(factors, tree, z[span], gate, cache)
        assert actual.dtype == dtype and np.isfinite(actual).all()
        np.testing.assert_allclose(actual, expected[offset:], rtol=0, atol=TOL[dtype])
        return factors

    factors = read_tail(0, parents)
    cache.update(mixed[prefix_len:stop], factors, delta_l)
    assert cache.length == prefix_len + delta_l
    history = mixed[:cache.length][-3:]
    np.testing.assert_array_equal(cache.history[3 - len(history):], history)
    # Rerun the forks from the advanced state. No branch may enter the cache.
    read_tail(delta_l, trie(FORKS)[1])


def test_delta_eight_simd_groups_match_sequential_dense_state(delta_data):
    dtype, mixed, _, conv, ab, gate, states = delta_data
    n = max(PREFIXES)
    factors = delta_prep(mixed[:n], list(range(-1, n - 1)), conv, ab[:n], gate)
    cache = DeltaCache(dtype)
    for stop in PREFIXES[1:]:
        span = slice(cache.length, stop)
        cache.update(mixed[span], tuple(x[span] for x in factors), stop - cache.length)
        np.testing.assert_allclose(cache.state, states[stop], rtol=0, atol=TOL[dtype])


def rotary(x, depth, norm):
    a = rms(x, norm)
    angle = np.asarray(depth, x.dtype)[:, None, None] * np.exp2(
        np.arange(32, dtype=x.dtype) * (-23.253496664211536 / 32))
    left, right = a[..., :32].copy(), a[..., 32:64].copy()
    a[..., :32] = left * np.cos(angle) - right * np.sin(angle)
    a[..., 32:64] = right * np.cos(angle) + left * np.sin(angle)
    return a


class KVCache:
    def __init__(self, dtype):
        self.kv = np.full((64, 2, 2, 256), np.nan, dtype)  # position, K/V, head, channel
        self.length = 0

    def append(self, rows):
        end = self.length + len(rows)
        if end > len(self.kv):
            grown = np.full((2 * len(self.kv), 2, 2, 256), np.nan, self.kv.dtype)
            grown[:self.length] = self.kv[:self.length]
            self.kv = grown
        self.kv[self.length:end] = rows
        self.length = end


def gqa(mixed, parents, norm, cache=None, advance=0):
    n = len(parents)
    base = 0 if cache is None else cache.length
    depth = []
    for p in parents:
        depth.append(base if p == -1 else depth[p] + 1)
    q, gate = mixed[:, :4096].reshape(n, 8, 2, 256).transpose(2, 0, 1, 3)
    kv = mixed[:, 4096:].reshape(n, 2, 2, 256).copy()
    q = rotary(q, depth, norm[0])
    kv[:, 0] = rotary(kv[:, 0], depth, norm[1])
    result = np.zeros_like(q)
    for t, y in enumerate(result):
        peak = np.full((8, 1), -np.inf, mixed.dtype)
        total = np.zeros_like(peak)
        tail = (kv[i] for i in ancestors(parents, t))
        prefix = (cache.kv[i] for i in range(base - 1, -1, -1))
        for k, v in chain(tail, prefix):
            score = (q[t] * k.repeat(4, axis=0)).sum(-1, keepdims=True) * .0625
            mx = np.maximum(peak, score)
            a, b = np.exp(peak - mx), np.exp(score - mx)
            y[:] = y * a + v.repeat(4, axis=0) * b
            total = total * a + b
            peak = mx
        y /= total
    if cache is not None:
        cache.append(kv[:advance])
    return result * sigmoid(gate)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_gqa_cached_reverse_scan_bit_exact_across_growth(dtype):
    rng = np.random.default_rng(320)
    mixed = rng.normal(size=(77, 5120)).astype(dtype)
    norm = rng.uniform(.7, 1.3, (2, 256)).astype(dtype)
    forks = trie(FORKS)[1]
    full = list(range(-1, 69)) + [70 + p for p in forks]
    expected = gqa(mixed, full, norm)
    cache = KVCache(dtype)
    for end in PREFIXES[1:]:
        begin = cache.length
        steps = end - begin
        prior = cache.kv[:begin].copy()
        tree = list(range(-1, steps - 1)) + [steps + p for p in forks]
        # Probe every seam with a fork. Only the linear advance is persisted.
        sample = np.concatenate((mixed[begin:end], mixed[70:]))
        actual = gqa(sample, tree, norm, cache, steps)
        ref = expected[begin:] if end == 70 else gqa(
            np.concatenate((mixed[:end], mixed[70:])),
            list(range(-1, end - 1)) + [end + p for p in forks], norm)[begin:]
        assert actual.dtype == dtype and np.isfinite(actual).all()
        assert actual.tobytes() == ref.tobytes()
        assert len(cache.kv) == (64 if end <= 64 else 128)
        np.testing.assert_array_equal(cache.kv[:begin], prior)
        assert np.isnan(cache.kv[end:]).all()
    replay = gqa(mixed[70:], forks, norm, cache)
    assert replay.tobytes() == expected[70:].tobytes()
    # Independent dense softmax for a leaf whose sibling is not an ancestor.
    t = 73
    path = list(ancestors(full, t))[::-1]
    q = mixed[t, :4096].reshape(8, 2, 256)
    kv = mixed[path, 4096:].reshape(len(path), 2, 2, 256)

    def rotate(x, positions, weight):
        a = rms(x, weight)
        angles = np.outer(positions, 1e7 ** (-np.arange(32) / 32))[:, None, :]
        pair = (a[..., :32] + 1j * a[..., 32:64]) * np.exp(1j * angles)
        return np.concatenate((pair.real, pair.imag, a[..., 64:]), axis=-1)

    query = rotate(q[None, :, 0], [len(path) - 1], norm[0])[0]
    keys = rotate(kv[:, 0], range(len(path)), norm[1])
    heads = np.arange(8) // 4
    scores = np.einsum("hd,thd->th", query, keys[:, heads]) / 16
    prob = np.exp(scores - scores.max(0))
    dense = np.einsum("th,thd->hd", prob / prob.sum(0), kv[:, 1, heads])
    np.testing.assert_allclose(replay[t - 70], dense * sigmoid(q[:, 1]), rtol=0,
                               atol=9e-15 if dtype == np.float64 else 9e-7)


class ToyQwen:
    """Three DeltaNet layers and one GQA layer, each with a SwiGLU MLP."""

    def __init__(self):
        rng = np.random.default_rng(809)
        self.embedding = rng.normal(0, .25, (160, 16))
        self.norm = rng.uniform(.8, 1.2, 16)
        self.layers = []
        for i in range(4):
            self.layers.append(dict(
                pre=rng.uniform(.8, 1.2, 16), post=rng.uniform(.8, 1.2, 16),
                proj=rng.normal(0, .25, (16, 8192 if i < 3 else 5120)),
                out=rng.normal(0, .02, (2048, 16)),
                ff=rng.normal(0, .2, (16, 64)), down=rng.normal(0, .1, (32, 16)),
            ))
            if i < 3:
                self.layers[i].update(
                    ab=rng.normal(0, .25, (16, 32)), conv=rng.normal(0, .5, (4, 6144)),
                    gate=np.r_[rng.uniform(-2, 0, 32), rng.uniform(.8, 1.2, 128)])
            else:
                self.layers[i]["qk"] = rng.uniform(.8, 1.2, (2, 256))

    def forward(self, rows, parents, caches=None, advance=0):
        x = self.embedding[[path[-1] for path in rows if path]]
        for i, w in enumerate(self.layers):
            cache = None if caches is None else caches[i]
            h = rms(x, w["pre"])
            proj = h @ w["proj"]
            if i < 3:
                mixed, z = proj[:, :6144], proj[:, 6144:]
                factors = delta_prep(mixed, parents, w["conv"], h @ w["ab"], w["gate"], cache)
                attn = delta_read(factors, parents, z, w["gate"], cache)
                if cache is not None:
                    cache.update(mixed, factors, advance)
            else:
                attn = gqa(proj, parents, w["qk"], cache, advance)
            x += attn.reshape(len(x), 2048) @ w["out"]
            ff = rms(x, w["post"]) @ w["ff"]
            hidden = silu(ff[:, ::2]) * ff[:, 1::2]
            if i == 3 and caches is not None:
                # Leave two projection slabs pending for the final gather.
                return x, [hidden[:, k::2] @ w["down"][k::2] for k in range(2)]
            x += hidden @ w["down"]
        return x

    def log_probs(self, x):
        logits = rms(x, self.norm) @ self.embedding.T
        return logits - np.logaddexp.reduce(logits, axis=-1, keepdims=True)

    def stateless(self, sequences):
        rows, parents = trie(ids[:-1] for ids, start in sequences if len(ids) > start)
        if not parents:
            return [[] for _ in sequences]
        logits = self.log_probs(self.forward(rows, parents))
        return [[logits[rows[ids[:i]], ids[i]] for i in range(start, len(ids))]
                for ids, start in sequences]


class PrefixSession:
    def __init__(self, model):
        self.model = model
        self.reset()

    def reset(self):
        self.prefix = ()
        self.terms = []
        self.last_residual = np.full(16, np.nan)
        self.layers = [DeltaCache(np.float64) for _ in range(3)] + [KVCache(np.float64)]

    def advance_and_score(self, sequences, target):
        active = [(ids, start) for ids, start in sequences if len(ids) > start]
        self.rolled_back = any(ids[:len(self.prefix)] != self.prefix for ids, _ in active)
        if self.rolled_back:
            self.reset()
        base = len(self.prefix)
        advance = max(0, target - base)
        stem = active[0][0][base:base + advance] if advance else ()
        assert len(stem) == advance and all(ids[base:base + advance] == stem for ids, _ in active)
        # Insert the advancing chain first. The terminal token is otherwise
        # only an edge, even if it is one position past the cached boundary.
        rows, parents = trie([stem] + [ids[base:-1] for ids, _ in active])
        self.total_nodes = n = len(parents)
        scratch = np.empty((n + 1, 16))
        scratch[n] = self.last_residual
        if n:
            scratch[:n], partials = self.model.forward(rows, parents, self.layers, advance)
            if advance:
                # q35FoldResidual must never modify a row that q35Norm will fold.
                self.last_residual[:] = sum((p[advance - 1] for p in partials), scratch[advance - 1])
        else:
            partials = []

        def edge(ids, i):
            return (n if i == base else rows[ids[base:i]], ids[i])

        routes = [[edge(ids, i) for i in range(max(base, start), len(ids))] for ids, start in sequences]
        logits = {}
        for r in sorted({r for path in routes for r, _ in path}):
            if r < n:
                for slab in partials:
                    scratch[r] += slab[r]
            logits[r] = self.model.log_probs(scratch[r])
        terms = [self.terms + [logits[r][token] for r, token in path] if len(ids) > start else []
                 for (ids, start), path in zip(sequences, routes)]
        if advance:
            self.prefix += stem
            self.terms = terms[sequences.index(active[0])][:max(0, target - active[0][1])]
        assert all(layer.length == len(self.prefix) for layer in self.layers)
        return terms


@pytest.fixture(scope="module")
def model():
    return ToyQwen()


def check_scores(session, sequences, target):
    expected = session.model.stateless(sequences)
    terms = session.advance_and_score(sequences, target)
    scores = []
    for got, ref in zip(terms, expected, strict=True):
        np.testing.assert_allclose(got, ref, atol=2e-12, rtol=0)
        scores.append(sum(got) if got else -50.)
        assert scores[-1] == pytest.approx(sum(ref) if ref else -50., abs=3e-12, rel=0)
    return scores


def test_progressive_fused_advance_boundary_and_rollback(model):
    session = PrefixSession(model)
    body = tuple(range(10, 19))
    sequences = [(body + fork, 1) for fork in FORKS]
    full = model.forward(*trie([body]))
    for length in (0, 2, 5, 9):
        scores = check_scores(session, sequences, length)
        assert scores[1] == scores[-1] and not session.rolled_back
        assert session.prefix == body[:length]
        if length:
            np.testing.assert_allclose(session.last_residual, full[length - 1], rtol=0, atol=2e-12)
    # A shorter LCP, even if nonzero, invalidates *all* the hybrid state.
    divergent = [sequences[0], (body[:4] + (87, 88, 89), 1)]
    check_scores(session, divergent, 0)
    assert session.rolled_back and not session.prefix and not session.terms
    check_scores(session, divergent, 4)
    assert not session.rolled_back and session.prefix == body[:4]


class TinyBPE:
    """A ranked ASCII merge fixture. Preserve Qwen's separate contraction pieces."""
    bos_token_id = None
    eos_token_id = 0
    merges = {"in": 128, "co": 129, "coo": 130, "coop": 131, "coope": 132,
              "cooper": 133, "coopera": 134, "cooperat": 135, "cooperate": 136,
              "do": 137, "don": 138, "'t": 139, '."': 140, " i": 141, " I": 142}

    def encode(self, text, *, add_special_tokens=False):
        assert not add_special_tokens
        ids = []
        for piece in re.findall(r"'t| ?[a-zA-Z]+|[^a-zA-Z ]+| ", text):
            parts = list(piece)
            while len(parts) > 1:
                rank, i = min((self.merges.get(a + b, 999), i)
                              for i, (a, b) in enumerate(zip(parts, parts[1:])))
                if rank == 999:
                    break
                parts[i:i + 2] = [parts[i] + parts[i + 1]]
            ids.extend(ord(p) if len(p) == 1 else self.merges[p] for p in parts)
        return ids


def sequence(text, fmt, suffix):
    tok = TinyBPE()
    prefix, end = FORMATS[fmt]
    head = [tok.eos_token_id] + tok.encode(prefix)
    body = tok.encode(text if fmt == "rawLower" else sentence(text))
    return tuple(head + body + (tok.encode(end) if suffix else [])), len(head)


@pytest.mark.parametrize("fmt", FORMATS)
def test_covered_body_empty_and_suffix_only_fast_path(model, fmt):
    session = PrefixSession(model)
    body, start = sequence("i think", fmt, False)
    end = sequence("i think", fmt, True)
    suffix = TinyBPE().encode(FORMATS[fmt][1])
    assert end == (body + tuple(suffix), start)
    score, = check_scores(session, [(body, start)], len(body))
    old = session.last_residual.copy()
    final, = check_scores(session, [end], len(body))
    assert session.total_nodes == 0 and not session.rolled_back
    np.testing.assert_array_equal(session.last_residual, old)
    assert score != -50.
    if suffix:
        assert len(suffix) == 1
        assert final == pytest.approx(score + model.log_probs(old)[suffix[0]], rel=0, abs=1e-12)
    else:
        assert score == final
    mixed = [end, sequence("i think so", fmt, True), sequence("", fmt, True)]
    covered, _, empty = check_scores(session, mixed, 0)
    assert covered == pytest.approx(final, abs=1e-12, rel=0)
    if fmt == "rawLower":
        assert empty == -50. and not session.rolled_back and session.prefix == body
        assert check_scores(session, [mixed[-1]], 0) == [-50.]
        assert not session.rolled_back and session.prefix == body and session.total_nodes == 0
    else:
        assert session.rolled_back and session.prefix == ()
        assert mixed[-1][0][start:] == tuple(suffix) and -50. < empty < 0.


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("partial,extension", [("i", "n"), ("co", "operate"), ("don", "'t"), ("i", " agree")])
def test_safe_word_holdback_and_independent_bpe_seams(fmt, partial, extension):
    committed = ["we", "say", partial]
    live = " ".join(committed)
    completed = live + extension
    safe, start = sequence(" ".join(committed[:-1]), fmt, False)
    unsafe, _ = sequence(live, fmt, False)
    assert len(safe) > start and len(safe) < len(unsafe)
    for text in (live, completed):
        ids, offset = sequence(text, fmt, False)
        final, _ = sequence(text, fmt, True)
        expected, head = tokenize(TinyBPE(), fmt, text)
        assert list(final) == expected and offset == start == head
        assert ids[:len(safe)] == safe and final[:len(ids)] == ids
    if extension in ("n", "operate"):
        assert ids[:len(unsafe)] != unsafe  # stale BPE token or standalone I
    if partial == "i" and fmt != "rawLower":
        assert unsafe[-1] == TinyBPE.merges[" I"]
        assert sentence("we say in") == "We say in"
    if partial == "don":
        assert ids == unsafe + (TinyBPE.merges["'t"],)


def test_word_holdback_keeps_cache_through_case_change_and_release(model):
    session = PrefixSession(model)
    fmt = "sentPeriod"
    committed = ["we", "say", "i"]
    safe, _ = sequence(" ".join(committed[:-1]), fmt, False)
    check_scores(session, [sequence("we say i", fmt, False)], len(safe))
    assert session.prefix == safe
    for suffix in (False, True):
        candidates = [sequence(s, fmt, suffix) for s in ("we say in time", "we say i agree")]
        check_scores(session, candidates, len(safe))
        assert not session.rolled_back and session.prefix == safe


@dataclass(frozen=True)
class LivePath:
    # One lexical Whisper token per word here. Acoustic sums include the stop.
    words: tuple[str, ...]
    acoustic: float
    lm: float
    confidence: tuple[float, ...]

    @property
    def joint(self):
        return self.acoustic + .60 * self.lm


def joint_proposal(beam):
    best = max(beam, key=lambda p: p.joint)
    weights = np.exp([p.joint - best.joint for p in beam])
    mass = [sum(w for w, p in zip(weights, beam) if p.words[:i] == best.words[:i]) / weights.sum()
            for i in range(1, len(best.words) + 1)]
    return best, np.maximum(best.confidence, mass)


class ConfLA3:
    def __init__(self, display):
        self.display = display
        self.committed = ()
        self.recent = []

    def arrive(self, proposal, confidence, previous, joint):
        assert proposal.words[:len(self.committed)] == self.committed
        self.recent = self.recent[-2:] + [proposal.words]
        if proposal.words[:len(self.display)] != self.display:
            assert previous.words == self.display
            if joint:
                gain = (proposal.joint - previous.joint) / (len(proposal.words) - len(self.committed) + 1)
            else:
                def mean_tail(p):
                    return p.acoustic / (len(p.words) - len(self.committed) + 1)
                gain = mean_tail(proposal) - mean_tail(previous)
            if gain < .15:
                return False
        self.display = proposal.words
        if len(self.recent) == 3:
            for i in range(len(self.committed) + 1, len(self.display)):
                prefix = self.display[:i]
                if confidence[i - 1] < .75 or any(ids[:i] != prefix for ids in self.recent):
                    break
                self.committed = prefix
        return True


def test_joint_rewrite_and_three_arrival_prefix_mass_commit():
    also = LivePath(("also", "depletion"), -2., -17.26, (.45, .61))
    ozone = LivePath(("ozone", "depletion"), -2.78, -1., (.55, .37))
    layer = LivePath(("ozone", "layer"), -3., -12., (.55, .22))
    acoustic = ConfLA3(also.words)
    live = ConfLA3(also.words)
    # The prior display is a forced comparator, absent from the current beam.
    proposal, confidence = joint_proposal([ozone, layer])
    assert proposal == ozone and confidence[0] == 1.
    assert not acoustic.arrive(proposal, proposal.confidence, also, joint=False)
    assert acoustic.display == also.words and acoustic.committed == ()
    assert live.arrive(proposal, confidence, also, joint=True)
    assert live.display == ozone.words and live.committed == ()

    # Isolate the commit gate by also giving an acoustic-only display the
    # corrected words. Keep the accepted live rewrite as agreement one.
    raw = ConfLA3(())
    assert raw.arrive(proposal, proposal.confidence, also, joint=False)
    assert raw.committed == ()
    # On the next arrivals neither individual ozone path reaches 0.75 alone.
    beam = [LivePath(p.words, -3., np.log(prob) / .60, p.confidence)
            for p, prob in zip((ozone, layer, also), (.60, .38, .02))]
    for arrival in (2, 3):
        proposal, confidence = joint_proposal(beam)
        assert proposal.words == ozone.words and proposal.confidence[0] == .55
        # "also depletion" shares the second token but not its whole prefix.
        np.testing.assert_allclose(confidence, [.98, .60], atol=1e-14, rtol=0)
        assert raw.arrive(proposal, proposal.confidence, ozone, joint=False)
        assert live.arrive(proposal, confidence, ozone, joint=True)
        assert raw.committed == ()
        assert live.committed == (("ozone",) if arrival == 3 else ())


@pytest.mark.parametrize("gain,accepted", [(.12, False), (.149, False), (.151, True)])
def test_joint_rewrite_margin_counts_stop(gain, accepted):
    ozone = LivePath(("ozone", "depletion"), -2.78, -1., (.55, .37))
    also = LivePath(("also", "depletion"), -2., (ozone.joint - gain * 3 + 2) / .60, (.45, .61))
    proposal, confidence = joint_proposal([also, ozone])
    assert proposal == ozone
    display = ConfLA3(also.words)
    assert display.arrive(proposal, confidence, also, joint=True) is accepted
    assert display.display == (ozone.words if accepted else also.words)
    assert display.committed == ()
