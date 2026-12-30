"""Synthetic, independent checks of proposal and held-out context selection."""

from itertools import combinations, product
from math import comb

import numpy as np
import pytest

from boostpaths.context_paths.gate import gate
from boostpaths.fork_table import ForkTable, coordinates


def _fit(ids, rows, g, h, ridge):
    child = [rows[ids[rows] == bit] for bit in (0, 1)]
    sums = np.array([g[ix].sum() for ix in child])
    masses = np.array([h[ix].sum() for ix in child])
    if masses.min() <= 1.e-10:
        return -1., None
    prediction = sums / (ridge + masses)
    return sums @ prediction, prediction


def _direct(x, sizes, coords, cols, rows, check, g, h, ridge, allow):
    # Refit each candidate from its row sets separately, without histograms.
    empty = np.zeros(max(31, int(max(sizes))), np.uint8)
    best, axis = -1., None
    for j in cols:
        for cut in range(sizes[j]-1):
            ids = (x[j] > cut).astype(np.int64)
            score, pred = _fit(ids, rows, g, h, ridge)
            if score > best + 1.e-12:
                route = empty.copy()
                route[cut+1:sizes[j]] = 1
                axis, apred, best = (1, j, 0, route, ids), pred, score
    if axis is None:
        return 0, 0, 0, empty, np.zeros(len(g), np.int64), 0, False, 0.
    best = max(best, g[rows].sum()**2 / (ridge + h[rows].sum()))
    pair, offered = None, 0
    for j, k in combinations(cols[:8] if allow else [], 2):
        offered += 1
        codes = 4 * (coords[j, x[j]] // 4) + coords[k, x[k]] // 4
        rates = np.full(16, g[rows].sum() / h[rows].sum())
        used = np.unique(codes[rows])
        for c in used:
            ix = rows[codes[rows] == c]
            rates[c] = g[ix].sum() / h[ix].sum()
        distinct = np.unique(rates[used])
        for threshold in .5 * (distinct[1:] + distinct[:-1]):
            route = empty.copy()
            route[:16] = rates > threshold
            ids = route[codes].astype(np.int64)
            score, pred = _fit(ids, rows, g, h, ridge)
            if score > best + 1.e-10:
                pair, ppred, best = (2, j, k, route, ids), pred, score
    if pair is None:
        return *axis, offered, False, 0.

    def quality(split, pred):
        y = pred[split[-1][check]]
        return 2 * g[check] @ y - h[check] @ (y*y)

    delta = quality(pair, ppred) - quality(axis, apred)
    return *(pair if delta > 1.e-10 else axis), offered, True, delta


def _compare(x, sizes, cols, rows, check, g, h, ridge=3., allow=True):
    args = x, sizes, coordinates(sizes), cols, rows, check, g, h, ridge, allow
    expected = _direct(*args)
    result = gate(*args)
    kind, j, k, route, ids, offered, won, delta = result
    assert (kind, j, k, offered, won) == (*expected[:3], *expected[5:7])
    assert route.dtype == np.uint8 and ids.dtype == np.int64
    np.testing.assert_array_equal(route, expected[3])
    np.testing.assert_array_equal(ids, expected[4])
    assert delta == pytest.approx(expected[7], abs=1.e-10, rel=1.e-11)
    if kind:
        # Feed the exact returned map to the production single-level table.
        table = ForkTable(np.array([[kind, j, k, 0, 0]], np.int32), route[None, :],
                          np.array([2]), np.array([0., 1.]), np.array([j, k])[:kind], args[2])
        np.testing.assert_array_equal(table.indices(x), ids)
    return result


@pytest.mark.parametrize("seed", [237011, 237012, 237013, 237014])
@pytest.mark.parametrize("allow", [False, True])
def test_noncontiguous_proposal_and_unseen_rows(seed, allow):
    rng = np.random.default_rng(seed)
    sizes = np.array([256, 1, 23, 3, 5, 65, 99, 2, 17, 7, 42])
    x = rng.integers(0, sizes, size=(160, len(sizes))).astype(np.uint8).T.copy()
    rows, check, unused = np.split(rng.permutation(x.shape[1]), [88, 123])
    cols = rng.permutation(len(sizes))
    g, h = rng.normal(size=x.shape[1]), rng.uniform(.02, .25, x.shape[1])
    result = _compare(x, sizes, cols, rows, check, g, h, 1.7, allow)
    assert result[5] == (28 if allow else 0)
    g[unused], h[unused] = 100., 1.e-6
    again = _compare(x, sizes, cols, rows, check, g, h, 1.7, allow)
    assert result[:3] == again[:3] and result[5:] == again[5:]
    np.testing.assert_array_equal(result[4], again[4])


@pytest.mark.parametrize("ridge", [.25, 3., 12.])
def test_optimum_allowing_no_split_by_all_unordered_bipartitions(ridge):
    rng = np.random.default_rng(237021)
    grid = np.array(list(product(range(4), repeat=2)), np.uint8).T
    x = np.tile(grid, 2)
    rows, check = np.arange(16), np.arange(16, 32)
    g = np.tile((-1.)**grid.sum(axis=0) + rng.normal(0., .15, 16), 2)
    h = np.tile(rng.uniform(.04, .25, 16), 2)
    result = _compare(x, np.array([4, 4]), np.arange(2), rows, check, g, h, ridge)
    assert result[:3] == (2, 0, 1)
    # Fix the final cell in the left child to remove complementary duplicates.
    masks = ((np.arange(1, 1 << 15)[:, None] >> np.arange(16)) & 1).astype(float)
    G, H = masks @ g[rows], masks @ h[rows]
    score = G**2/(H+ridge) + (g[rows].sum()-G)**2/(h[rows].sum()-H+ridge)
    achieved = _fit(result[4], rows, g, h, ridge)[0]
    constant = g[rows].sum()**2 / (ridge + h[rows].sum())
    assert achieved == pytest.approx(max(constant, score.max()), abs=1.e-11, rel=1.e-13)


def _two_samples(cells, counts, successes):
    features = np.repeat(np.array(cells, np.uint8), counts, axis=0)
    labels = np.concatenate([np.arange(n) < v for n, v in zip(counts, successes, strict=True)])
    size = len(labels)
    return (np.tile(features.T, 2), features.max(axis=0).astype(np.int64) + 1,
            np.arange(2), np.arange(size), size + np.arange(size),
            np.tile(labels.astype(float) - .5, 2), np.full(2*size, .25))


def test_sorted_gaps_miss_the_best_mandatory_nonempty_split():
    args = _two_samples([(0, 0), (1, 1), (2, 2)], [100, 4, 100], [74, 3, 76])
    x, _, _, rows, _, g, h = args
    groups = [rows[x[0, rows] == i] for i in range(3)]
    G, H = np.array([[g[r].sum(), h[r].sum()] for r in groups]).T
    np.testing.assert_array_equal(G, [24, 1, 26])
    np.testing.assert_array_equal(H, [25, 1, 25])
    assert np.all(np.diff(G / H) > 0)
    # With three cells each unordered nonempty split isolates a single cell.
    # A sorted cut cannot isolate the middle one.
    scores = [_fit(x[0] == i, rows, g, h, 3.)[0] for i in range(3)]
    assert scores[1] == pytest.approx(1/4 + 2500/53)
    assert max(scores[0], scores[2]) < 46 < scores[1]
    constant = g[rows].sum()**2 / (3. + h[rows].sum())
    assert constant == pytest.approx(2601/54)
    assert max(scores) < constant
    result = _compare(*args)
    assert result[0] == 1 and result[5:] == (1, False, 0.)


def test_constant_vetoes_a_pair_that_beats_the_axis_on_both_samples():
    args = _two_samples(list(product(range(2), repeat=2)), [20]*4, [14, 15, 15, 14])
    x, _, _, rows, check, g, h = args
    axis, pair = x[0], x[0] ^ x[1]
    axis_score, a = _fit(axis, rows, g, h, 3.)
    pair_score, b = _fit(pair, rows, g, h, 3.)
    constant = g[rows].sum()**2 / (3. + h[rows].sum())
    assert axis_score < pair_score < constant

    def quality(split, pred):
        y = pred[split[check]]
        return (2*g[check]*y - h[check]*y*y).sum()

    assert quality(pair, b) > quality(axis, a)
    result = _compare(*args)
    assert result[:3] == (1, 0, 0) and result[5:] == (1, False, 0.)
    np.testing.assert_array_equal(result[4], axis)


@pytest.mark.parametrize("extra", [0, 1, 2])
def test_empty_cells_use_training_mean_including_exact_midpoint(extra):
    # Diagonal targets are positive. One extra occupied cell moves the mean.
    corners = np.array([[0, 0], [0, 3], [3, 0], [3, 3]], np.uint8)
    proposal = np.vstack((corners, corners[extra-1:extra])) if extra else corners
    x = np.vstack((proposal, corners, list(product(range(4), repeat=2)))).astype(np.uint8).T.copy()
    rows = np.arange(len(proposal))
    check = len(proposal) + np.arange(4)
    g, h = np.where(x[0] == x[1], .5, -.5), np.full(x.shape[1], .25)
    result = _compare(x, np.array([4, 4]), np.arange(2), rows, check, g, h)
    assert result[0] == 2 and result[5:7] == (1, True)
    expected = np.full(16, int(extra == 1))
    expected[[0, 15]], expected[[3, 12]] = 1, 0
    np.testing.assert_array_equal(result[3][:16], expected)
    np.testing.assert_array_equal(result[4][-16:], expected)


def test_validation_veto_keeps_training_winner_and_frozen_leaf_predictions():
    x = np.tile(np.array([[0, 0, 1, 1], [0, 1, 0, 1]], np.uint8), 2)
    rows, check = np.arange(4), np.arange(4, 8)
    g, h = np.array([.5, -.5, -.5, .5] * 2), np.full(8, .25)
    args = x, np.array([2, 2]), np.arange(2), rows
    accepted = _compare(*args, check, g, h)
    assert accepted[:3] == (2, 0, 1)
    assert accepted[7] == pytest.approx(4 * (1/3.5 - .25/3.5**2))
    axis = _compare(*args, check, g, h, allow=False)
    assert axis[:3] == (1, 0, 0) and axis[5:] == (0, False, 0.)
    g[check] *= -1.
    veto = _compare(*args, check, g, h)
    assert veto[:3] == axis[:3] and veto[5:7] == (1, True)
    assert veto[7] == pytest.approx(4 * (-1/3.5 - .25/3.5**2))
    np.testing.assert_array_equal(veto[3], axis[3])
    np.testing.assert_array_equal(veto[4], axis[4])
    tied = _compare(*args, check[:0], g, h)
    assert tied[:3] == axis[:3] and tied[5:] == (1, True, 0.)
    for advantage, kind in ((5.e-11, 1), (2.e-10, 2)):
        g[check] = np.sign(g[rows]) * (.25/3.5 + 3.5*advantage/4) / 2
        result = _compare(*args, check, g, h)
        assert result[0] == kind and result[6]
        assert result[7] == pytest.approx(advantage, abs=1.e-15)


def test_eight_column_prefix_and_axis_tie_priority():
    bits = np.array(list(product((0, 1), repeat=9)), np.uint8)
    x = np.tile(bits.T, 2)
    n = len(bits)
    sizes, cols = np.full(9, 2), np.arange(9)
    rows, check = np.arange(n), n + np.arange(n)
    h = np.full(2*n, .25)
    g = np.where(x[0] == x[8], .25, -.25)
    missed = _compare(x, sizes, cols, rows, check, g, h)
    assert missed[0] == 1 and missed[5:] == (comb(8, 2), False, 0.)
    offered = _compare(x, sizes, np.roll(cols, 1), rows, check, g, h)
    assert offered[:3] == (2, 8, 0)
    # Every pair containing the last field could reproduce this axis.
    g = np.where(x[8], .25, -.25)
    for order in (cols, np.roll(cols, 1)):
        result = _compare(x, sizes, order, rows, check, g, h)
        assert result[:3] == (1, 8, 0) and result[5:] == (28, False, 0.)


def test_constant_if_no_training_axis_splits():
    x = np.array([[1, 1, 1, 2, 3], [1, 1, 1, 0, 1]], np.uint8)
    g, h = np.arange(5, dtype=float), np.full(5, .25)
    for cols in (np.arange(2), np.arange(0)):
        result = _compare(x, np.array([4, 2]), cols, np.arange(3), np.arange(3, 5), g, h)
        assert result[:3] == (0, 0, 0) and result[5:] == (0, False, 0.)
        assert not result[3].any() and not result[4].any()
