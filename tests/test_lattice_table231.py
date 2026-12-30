"""Independent direct binary addressing and reference-game tests for study 231."""
from itertools import product
from math import comb

import numpy as np
import pytest

from boostpaths.fast_routes import CompiledAligned
from boostpaths.fork_table import ForkTableBoost, coordinates
from boostpaths.lattice_paths.table import pack


def _address(grid, cols, cuts):
    ids = np.zeros(grid.shape[1], dtype=np.int64)
    for j, a in zip(cols, cuts, strict=True):
        ids = 2 * ids + (grid[j] > a)
    return ids


@pytest.mark.parametrize("depth", range(7))
def test_every_bin_width_and_depth(depth):
    cols = np.array([0, 1, 1, 0, 0, 1], np.int64)[:depth]
    values = np.arange(1 << depth, dtype=float)[::-1].copy()
    before = values.copy()
    for k in range(1, 257):
        sizes = np.array([k, 256])
        coords = coordinates(sizes)
        grid = np.array([np.arange(256) % k, np.arange(256)], np.uint8)
        # Both fields appear in three pairs, with thresholds in different orders.
        cuts = np.array([k//2, 250, 1, 0, max(0, k-2), 122], np.int64)[:depth]
        tree = pack(cols, cuts, values, sizes, coords)
        ids = _address(grid, cols, cuts)
        np.testing.assert_array_equal(tree.indices(grid), ids)
        np.testing.assert_array_equal(tree.predict(grid, sizes), before[ids])
        np.testing.assert_array_equal(coords, coordinates(sizes))
        assert np.array_equal(tree.fields, np.unique(cols))
        assert tuple(tree.fanout) == (4,)*(depth//2) + (2,)*(depth % 2)
        assert len(tree.nodes) == sum(4**l for l in range(len(tree.fanout)))
        assert tree.values is values and np.array_equal(values, before)


def test_first_threshold_is_most_significant_on_all_64_leaves():
    grid = np.array(list(product((0, 1), repeat=6)), np.uint8).T
    sizes = np.full(6, 2)
    coords = coordinates(sizes)
    tree = pack(np.arange(6), np.zeros(6, np.int64), np.arange(64.), sizes, coords)
    assert tree.coords is coords
    np.testing.assert_array_equal(tree.indices(grid), np.arange(64))
    np.testing.assert_array_equal(tree.predict(grid, sizes), np.arange(64.))


@pytest.mark.parametrize("cuts,changed", [
    ([63, 1, 63, 18, 127, 3], False),
    ([70, 1, 70, 70, 70, 1], True),
    ([70, 1, 153, 7, 92, 3], True),
])
def test_one_field_shared_by_grid_and_axis_nodes(cuts, changed):
    sizes = np.array([256, 8])
    coords = coordinates(sizes)
    grid = np.array(list(product(range(256), range(8))), np.uint8).T
    cols = np.array([0, 1, 0, 0, 0, 1])
    tree = pack(cols, np.array(cuts), np.arange(64.), sizes, coords)
    assert (tree.coords is not coords) == changed
    np.testing.assert_array_equal(coords, coordinates(sizes))
    np.testing.assert_array_equal(tree.nodes[:, 0], [2] + [1]*4 + [2]*16)
    np.testing.assert_array_equal(tree.indices(grid), _address(grid, cols, cuts))
    for row, n in zip(tree.coords, sizes, strict=True):
        assert row[0] >= 0 and row[n-1] <= 15 and (np.diff(row[:n]) >= 0).all()


@pytest.mark.parametrize("depth", range(7))
def test_compiled_snapshot_and_exact_games(depth):
    rng = np.random.default_rng(231011 + depth)
    sizes = np.array([256, 9, 37, 2, 1, 5, 4])
    bounds = [np.arange(1, k) - .5 for k in sizes]
    coords = coordinates(sizes)
    # One tree per path. Include a repeated cut, a singleton column, and
    # several coordinate maps for column zero within the same snapshot.
    specs = [
        ([0, 1, 2, 3, 5, 6], [3, 2, 21, 0, 1, 0]),
        ([0, 1, 1, 0, 0, 1], [70, 5, 1, 3, 120, 6]),
        ([0, 1, 0, 0, 0, 1], [185, 7, 92, 7, 185, 7]),
        ([0, 0, 0, 0, 0, 0], [1, 4, 33, 161, 99, 254]),
        ([3, 3, 5, 5, 2, 2], [0, 0, 1, 2, 3, 34]),
        ([2, 4, 0, 2, 0, 6], [6, 0, 23, 18, 160, 1]),
    ]
    model = ForkTableBoost()
    model.weights_ = np.array([.5, .25, .125, .0625, .03125, .03125])
    model.n_features_in_, model.classes_ = len(sizes), np.array([0, 1])
    model.center_ = (sizes - 1.) / 2
    model.estimators_ = []
    parts = []
    for c, a in specs:
        cols, cuts = np.array(c)[:depth], np.array(a)[:depth]
        values = rng.normal(size=1 << depth)
        bias = float(rng.normal())
        parts.append((bias, cols, cuts, values.copy()))
        tree = pack(cols, cuts, values, sizes, coords)
        model.estimators_.append((bias, bounds, sizes, [tree]))
    snapshot = CompiledAligned().capture(model)
    query = rng.random((16, len(sizes))) * sizes
    query[:3] = [np.zeros(len(sizes)), sizes-1, [.5, 1.5, 2.5, .5, 0., 1.5, .5]]
    reference = np.array([70.5, 5.5, 10., 1., 0., .5, 2.])

    def direct(x):
        bins = np.array([np.searchsorted(b, v) for b, v in zip(bounds, x.T, strict=True)])
        out = np.zeros(len(x))
        for w, (bias, c, a, v) in zip(model.weights_, parts, strict=True):
            out += w * (bias + v[_address(bins, c, a)])
        return out

    expected = direct(query)
    for estimator in (model, snapshot):
        np.testing.assert_array_equal(estimator.decision_function(query), expected)
    for groups in (np.arange(7), np.array([2, 0, 1, 4, 3, 0, 1])):
        d = int(groups.max()) + 1
        game = np.array([direct(np.where(mask & (1 << groups), query, reference))
                         for mask in range(1 << d)])
        exact = np.zeros((len(query), d))
        for j in range(d):
            for mask in range(1 << d):
                if not mask & (1 << j):
                    delta = game[mask | (1 << j)] - game[mask]
                    exact[:, j] += delta / (d * comb(d-1, mask.bit_count()))
        for estimator in (model, snapshot):
            base, phi = estimator.explain(query, reference=reference, groups=groups)
            np.testing.assert_allclose(base, game[0], rtol=0., atol=1e-13)
            np.testing.assert_allclose(phi, exact, rtol=0., atol=1e-13)
            np.testing.assert_allclose(base + phi.sum(axis=1), expected, rtol=0., atol=1e-13)
    model.estimators_[0][3][0].values[:] = 100.
    np.testing.assert_array_equal(snapshot.decision_function(query), expected)


def test_reject_invalid_tree():
    sizes = np.array([4, 9])
    coords = coordinates(sizes)
    for cols, cuts, values in (([0]*7, [1]*7, np.zeros(128)), ([2], [1], np.zeros(2)),
                               ([-1], [1], np.zeros(2)), ([0], [1], np.zeros(1)),
                               ([1], [0], [0., np.inf]), ([0], [1, 2], np.zeros(2))):
        with pytest.raises(ValueError):
            pack(np.array(cols), np.array(cuts), np.array(values), sizes, coords)
