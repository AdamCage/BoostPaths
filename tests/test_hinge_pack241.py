"""Check conditional addresses and their exact grouped reference games."""

from itertools import product
from math import comb

import numpy as np
import pytest

from boostpaths.fast_routes import CompiledAligned
from boostpaths.fork_table import ForkTableBoost, coordinates
from boostpaths.hinge_paths.pack import pack
from boostpaths.lattice_paths.table import pack as original


def _address(bins, fields, cuts, other):
    out = np.zeros(bins.shape[1], dtype=np.int64)
    for i, j in enumerate(fields):
        threshold = np.where(out & 1, other[i], cuts[i]) if i % 2 else cuts[i]
        out = 2 * out + (bins[j] > threshold)
    return out


@pytest.mark.parametrize("depth", range(7))
def test_random_thresholds_depths_and_repeated_fields(depth):
    rng = np.random.default_rng(241011 + depth)
    for _ in range(60):
        sizes = np.array([256, 2, 3, 5, rng.integers(2, 257), 1])
        coords = coordinates(sizes)
        grid = rng.integers(0, sizes[:, None], size=(len(sizes), 180)).astype(np.uint8)
        grid[:, 0], grid[:, 1] = 0, sizes-1
        fields = rng.integers(0, 5, size=depth)
        cuts = rng.integers(0, sizes[fields]-1)
        other = cuts.copy()
        for i in range(1, depth, 2):
            if fields[i] == fields[i-1]:
                continue
            if i == 3 and fields[3] == fields[1] and cuts[1] != other[1]:
                continue
            other[i] = rng.integers(sizes[fields[i]]-1)
        values = rng.normal(size=1 << depth)
        before = values.copy()
        expected = _address(grid, fields, cuts, other)
        tree = pack(fields, cuts, other, values, sizes, coords)
        np.testing.assert_array_equal(tree.indices(grid), expected)
        np.testing.assert_array_equal(tree.predict(grid, sizes), before[expected])
        np.testing.assert_array_equal(tree.fields, np.unique(fields))
        np.testing.assert_array_equal(coords, coordinates(sizes))
        assert tree.values is values and len(tree.fanout) <= 4
        assert np.prod(tree.fanout) == 1 << depth
        if np.array_equal(cuts, other):
            ref = original(fields, cuts, values, sizes, coords)
            for name in ("fanout", "nodes", "routes", "coords"):
                np.testing.assert_array_equal(getattr(tree, name), getattr(ref, name))


def test_independent_conditional_pairs_reach_all_64_addresses():
    sizes = np.full(6, 4)
    coords = coordinates(sizes)
    grid = np.array(list(product(range(4), repeat=6)), np.uint8).T
    fields = np.arange(6)
    cuts = np.array([1, 0, 1, 2, 1, 0])
    other = np.array([1, 2, 1, 0, 1, 2])
    tree = pack(fields, cuts, other, np.arange(64.), sizes, coords)
    expected = _address(grid, fields, cuts, other)
    assert tree.coords is coords and tuple(tree.fanout) == (4, 4, 4)
    np.testing.assert_array_equal(np.unique(expected), np.arange(64))
    np.testing.assert_array_equal(tree.indices(grid), expected)


@pytest.mark.parametrize("fields,cuts,other,overflow,remap", [
    # Field zero has three grid boundaries. A direct axis reads the original bin.
    ([1, 0, 0, 1, 0, 0], [1, 63, 192, 0, 43, 252], [1, 127, 192, 3, 43, 252], False, True),
    ([1, 0, 0, 0, 1, 0], [1, 63, 7, 182, 0, 191], [1, 127, 7, 182, 0, 63], False, False),
    # Reuse of the same cut leaves room for the second threshold of the last pair.
    ([1, 0, 0, 1, 1, 0], [1, 2, 17, 0, 0, 2], [1, 17, 17, 0, 0, 254], False, True),
    # Either member of the last pair can overflow the grid.
    ([1, 0, 0, 1, 1, 0], [1, 63, 191, 0, 0, 0], [1, 127, 191, 0, 0, 254], True, False),
    ([1, 0, 0, 1, 0, 1], [1, 7, 89, 0, 254, 3], [1, 45, 89, 1, 254, 0], True, True),
])
def test_all_bins_across_the_grid_limit(fields, cuts, other, overflow, remap):
    sizes = np.array([256, 5])
    coords = coordinates(sizes)
    grid = np.array(list(product(range(256), range(5))), np.uint8).T
    tree = pack(fields, cuts, other, np.arange(64.), sizes, coords)
    assert (tree.coords is not coords) == remap
    np.testing.assert_array_equal(coords, coordinates(sizes))
    assert tuple(tree.fanout) == ((4, 4, 2, 2) if overflow else (4, 4, 4))
    if overflow:
        assert np.all(tree.nodes[5:, 0] == 1)
        assert np.all(tree.nodes[5:21, 1] == fields[4])
        assert np.all(tree.nodes[21:, 1] == fields[5])
    np.testing.assert_array_equal(tree.indices(grid), _address(grid, fields, cuts, other))


def test_snapshot_and_grouped_shapley_against_raw_thresholds():
    rng = np.random.default_rng(241012)
    sizes = np.array([256, 5, 6, 2, 7, 12])
    bounds = [np.arange(1, k) - .5 for k in sizes]
    coords = coordinates(sizes)
    specs = [
        ([1, 0, 0, 3, 2, 0], [1, 2, 8, 0, 0, 11], [1, 16, 8, 0, 0, 254]),
        ([0, 2, 3, 1, 4, 5], [33, 2, 0, 1, 3, 8], [33, 4, 0, 2, 3, 2]),
        ([3, 2, 1, 0, 0], [0, 1, 1, 48, 235], [0, 4, 1, 119, 235]),
        ([3, 0, 0, 0], [0, 245, 253, 81], [0, 0, 253, 81]),
        ([1, 0], [1, 63], [1, 191]),
        ([], [], []),
    ]
    model = ForkTableBoost()
    model.weights_ = np.array([.5, .25, .125, .0625, .03125, .03125])
    model.n_features_in_, model.classes_ = len(sizes), np.array([0, 1])
    model.center_ = (sizes-1.) / 2
    model.estimators_ = []
    parts = []
    for spec in specs:
        arrays = [np.array(x, dtype=np.int64) for x in spec]
        values = rng.normal(size=1 << len(spec[0]))
        bias = float(rng.normal())
        parts.append((bias, spec, values.copy()))
        tree = pack(*arrays, values, sizes, coords)
        model.estimators_.append((bias, bounds, sizes, [tree]))
    snapshot = CompiledAligned().capture(model)
    query = rng.random((23, len(sizes))) * sizes
    query[:3] = [np.zeros(len(sizes)), sizes-1, [16.5, 1.5, 2.5, .5, 3.5, 8.5]]
    reference = np.array([13., 3., 1., 0., 4., 7.])

    def direct(x):
        bins = np.array([np.searchsorted(b, v) for b, v in zip(bounds, x.T, strict=True)])
        out = np.zeros(len(x))
        for w, (bias, spec, v) in zip(model.weights_, parts, strict=True):
            out += w * (bias + v[_address(bins, *spec)])
        return out

    expected = direct(query)
    for groups in (np.arange(6), np.array([1, 1, 2, 3, 0, 0])):
        d = int(groups.max()) + 1
        game = np.array([direct(np.where(mask & (1 << groups), query, reference))
                         for mask in range(1 << d)])
        exact = np.zeros((len(query), d))
        for j in range(d):
            for s in range(1 << d):
                if not s & (1 << j):
                    exact[:, j] += (game[s | (1 << j)] - game[s]) / (d * comb(d-1, s.bit_count()))
        for estimator in (model, snapshot):
            np.testing.assert_array_equal(estimator.decision_function(query), expected)
            base, phi = estimator.explain(query, reference=reference, groups=groups)
            np.testing.assert_allclose(base, game[0], rtol=0., atol=1e-13)
            np.testing.assert_allclose(phi, exact, rtol=0., atol=1e-13)
            np.testing.assert_allclose(base + phi.sum(axis=1), expected, rtol=0., atol=1e-13)
    model.estimators_[0][3][0].values[:] = 700.
    np.testing.assert_array_equal(snapshot.decision_function(query), expected)


@pytest.mark.parametrize("fields,cuts,other", [
    ([0, 1], [0, 1], [0]),
    ([0, 1], [0, 1], [1, 1]),
    ([0, 0], [0, 1], [0, 2]),
    ([0, 1], [0, 1], [0, 7]),
    ([0], [-1], [-1]),
    ([0, 1, 0, 1], [0, 1, 0, 3], [0, 2, 0, 4]),
    ([0] * 7, [0] * 7, [0] * 7),
])
def test_invalid_pairs(fields, cuts, other):
    sizes = np.array([8, 8])
    with pytest.raises(ValueError):
        pack(fields, cuts, other, np.zeros(1 << len(fields)), sizes, coordinates(sizes))
