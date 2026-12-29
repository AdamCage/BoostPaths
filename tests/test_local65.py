"""Independent finite-sample and trajectory checks of the local 065 rule."""

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "research" / "decision065")
)
from local65 import adjacent, conditional, delay, paths_local, smooth_sign, threshold

from boostpaths.pair_kernel import train
from boostpaths.pairboost import encode, paths, schedule


def template(col, width, k):
    cuts = np.arange(max(0, k - 1), min(k + 2, width - 1))
    return np.average(
        np.where(col[:, None] > cuts, 1.0, -1.0), axis=1, weights=1 + (cuts == k)
    )


def explicit_score(x, bins, y, a, b, u, v):
    """Project with least squares on individual bin dummies."""
    f = template(x[a], bins[a], u) * template(x[b], bins[b], v)
    scores = []
    for j in (a, b):
        design = np.eye(bins[j])[x[j]]
        r = f - design @ np.linalg.lstsq(design, f, rcond=None)[0]
        if np.linalg.norm(r) < 1e-10:
            return 0.0
        scores.append((2 * y - 1) @ r / np.linalg.norm(r))
    return 0.0 if scores[0] * scores[1] <= 0 else min(np.square(scores))


def single_scores(x, bins, y):
    output = []
    for col, w in zip(x, bins, strict=True):
        vals = [0.0]
        for k in range(w - 1):
            cut = (col > k).astype(float)
            cut -= cut.mean()
            vals.append(4 * (cut @ y) ** 2 / (cut @ cut))
        output.append(max(vals))
    return np.array(output)


def test_soft_edges_and_signed_scores():
    rng = np.random.default_rng(116)
    for count in (2, 3, 4, 8):
        col = np.arange(count, dtype=np.uint8)
        for k in range(count - 1):
            actual = [smooth_sign(count, k, int(i)) for i in col]
            np.testing.assert_allclose(actual, template(col, count, k))
    x = rng.integers(8, size=(2, 70), dtype=np.uint8)
    x[0] //= 2
    bins = np.array([4, 8])
    y = rng.integers(2, size=70).astype(float)
    expected = []
    for u, v in product(range(3), range(7)):
        ref = explicit_score(x, bins, y, 0, 1, u, v)
        expected.append(ref)
        assert conditional(x, bins, y, 0, 1, u, v) == pytest.approx(ref, abs=1e-12)
        assert conditional(x, bins, 1 - y, 1, 0, v, u) == pytest.approx(ref, abs=1e-12)
        for axis in (0, 1):
            main = (x[axis] > 1).astype(float)
            assert conditional(x, bins, main, 0, 1, u, v) < 1e-20
    assert max(expected) > 0
    x[1] = x[0]
    assert conditional(x, bins, y, 0, 1, 0, 2) == 0.0


def test_opposite_signs_are_rejected():
    # Unequal binary margins and additive probabilities 1/2, 0, 1, 1/2.
    # Residualizing the parity template on either side gives opposite signs.
    x = np.repeat([[0, 0], [0, 1], [1, 0], [1, 1]], [8, 4, 4, 2], axis=0).T
    y = np.r_[np.arange(8) % 2, np.zeros(4), np.ones(4), [0, 1]]
    f = (2 * x[0] - 1) * (2 * x[1] - 1)
    dots = []
    for row in x:
        fitted = np.where(row == 0, f[row == 0].mean(), f[row == 1].mean())
        dots.append((f - fitted) @ y)
    assert dots[0] * dots[1] < 0
    assert conditional(x, np.array([2, 2]), y, 0, 1, 0, 0) == 0.0


@pytest.mark.parametrize("p", [1, 2, 3, 8, 17, 128])
def test_delay_from_actual_chain(p):
    edges, _ = schedule(p, 67, [110, p])
    graph = adjacent(edges, p)
    blocks = [set(map(tuple, block)) for block in edges]
    cycle = (p + 1) // 2
    for t, block in enumerate(blocks):
        for a, b in block:
            assert b in graph[t, a] and a in graph[t, b]
            first = next(
                (k - t for k in range(t + 1, len(edges)) if (a, b) in blocks[k]), cycle
            )
            assert delay(graph, t, a, b) == min(cycle, first)
            assert delay(graph, t, b, a) == min(cycle, first)


def test_own_axes_excluded_from_competition():
    scores = np.array([6.0, 18.0, 22.0, 11.0])
    assert threshold(scores, 1, 2, 9.0) == 11.0
    assert threshold(scores, 2, 1, 14.0) == 14.0
    assert threshold(scores, 1, 3, 9.0) == 22.0


@pytest.mark.parametrize("clock", [False, True])
def test_path_decisions_against_explicit_projection_and_native_search(clock):
    rng = np.random.default_rng(65031)
    raw = rng.normal(size=(96, 13))
    raw[:, 1] = 1.0
    raw[:, 3] = np.sign(raw[:, 3])
    y = ((raw[:, 0] > 0.4) ^ (raw[:, 2] > -0.5) ^ (rng.random(len(raw)) < 0.15)).astype(
        float
    )
    totals = []
    for member, f in enumerate(paths_local(raw, y, 65537, members=2, clock=clock)):
        x = encode(raw, f.active, f.cuts)
        bins = np.array([len(row) + 1 for row in f.cuts])
        margins = single_scores(x, bins, y)
        edges, spare = schedule(len(bins), 128, [65537, 63071, member])
        blocks = [set(map(tuple, block)) for block in edges]
        cycle = (len(bins) + 1) // 2
        allowed = np.zeros(129, bool)
        prior = None
        for t, (a, b, u, v) in enumerate(f.splits):
            reuse = allowed[t] and prior not in blocks[t]
            assert f.trace[t, 9] == int(reuse)
            if b >= 0:
                next_round = next(
                    (j for j in range(t + 1, 128) if (a, b) in blocks[j]), t + cycle
                )
                gap = min(next_round - t, cycle) if clock else cycle
                limit = max(
                    2 * np.log(2 * sum(bins - 1) * cycle / gap),
                    np.delete(margins, [a, b]).max(),
                )
                tested = explicit_score(x, bins, y, a, b, u, v) > limit
                allowed[t + 1] = (reuse and prior == (a, b)) or tested
            prior = (a, b)
        np.testing.assert_array_equal(f.trace[:, 7], allowed[1:])
        np.testing.assert_array_equal(f.trace[:, 8], allowed[:-1])
        ref = train(
            x, bins, y, edges, spare, True, False, f.init, 0.04, True, allowed[:-1]
        )
        np.testing.assert_array_equal(f.splits, ref[0])
        np.testing.assert_array_equal(f.values, ref[1])
        np.testing.assert_array_equal(f.trace[:, :7], ref[2][:, :7])
        np.testing.assert_array_equal(f.trace[:, 8:], ref[2][:, 8:])
        totals.append(allowed[:-1].sum())
    assert 0 < sum(totals) < 256


@pytest.mark.parametrize("active", [0, 1, 6])
def test_no_interaction_matches_fresh(active):
    x = np.array(list(product(range(2), repeat=6)), float)
    y = x[:, 0].copy()
    x[:, active:] = 0
    for f, ref in zip(
        paths_local(x, y, 42), paths(x, y, 42, policy="fresh", members=2), strict=True
    ):
        assert not f.trace[:, 7:].any()
        np.testing.assert_array_equal(f.splits, ref.splits)
        np.testing.assert_array_equal(f.values, ref.values)


def test_xor_revisited_across_cycles():
    x = np.array(list(product(range(2), repeat=7)), float)
    y = (x[:, 0] != x[:, 1]).astype(float)
    for f in paths_local(x, y, 644, members=2):
        hit = np.all(f.columns() == [0, 1], axis=1)
        first = np.flatnonzero(hit)[0]
        assert first < 4 and hit[first:].all()
        assert f.trace[first:, 7].all()
        assert 0 < f.trace[:, 9].sum() < f.trace[:, 8].sum()
