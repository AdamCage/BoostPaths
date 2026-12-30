"""Direct branch addresses and complete single-reference games for study 237."""
from itertools import product
from math import comb

import numpy as np
import pytest

from boostpaths.context_paths.pack import pack_branch
from boostpaths.fast_routes import CompiledAligned
from boostpaths.fork_table import ForkTable, ForkTableBoost, coordinates


def _root(kind, sizes):
    j, k = (0, 0) if kind == 1 else (3, 0)
    coords = coordinates(sizes)
    if kind == 2:
        # A noncanonical grid must survive local remapping elsewhere.
        coords[k, :sizes[k]] = 4*np.searchsorted([5, 39, 203], np.arange(sizes[k]))
    x = np.arange(max(31, sizes.max()))
    route = ((x*x+3*x+1) % 11 < 6).astype(np.uint8)
    return (kind, j, k, route), coords


def _side(root, coords, grid):
    kind, j, k, route = root
    if kind == 1:
        return route[grid[j]]
    a, b = coords[j, grid[j]], coords[k, grid[k]]
    return route[4*(a//4)+b//4]


def _local(grid, fields, cuts, values):
    ids = np.zeros(grid.shape[1], dtype=np.int64)
    for col, threshold in zip(fields, cuts, strict=True):
        ids = ids*2 + (grid[col] > threshold)
    return values[ids]


@pytest.mark.parametrize("kind,depth", [(k, d) for k in (1, 2) for d in range(7-k)])
@pytest.mark.parametrize("side", (0, 1))
def test_direct_addresses_every_depth(kind, depth, side):
    sizes = np.array([256, 57, 8, 11])
    root, coords = _root(kind, sizes)
    original = coords.copy()
    # Two distinct paired thresholds on the axis root or on local fields.
    fields = ([0, 1, 1, 0, 2] if kind == 1 else [1, 2, 1, 2])[:depth]
    cuts = ([71, 3, 44, 8, 4] if kind == 1 else [12, 4, 18, 2])[:depth]
    values = np.arange(1 << depth) + .25
    rng = np.random.default_rng(237011)
    grid = rng.integers(0, sizes, size=(256*11, len(sizes))).astype(np.uint8).T.copy()
    grid[[0, 3]] = np.array(list(product(range(256), range(11))), dtype=np.uint8).T
    tree = pack_branch(*root, side, fields, cuts, values, sizes, coords)
    assert isinstance(tree, ForkTable)
    assert tuple(tree.fanout) == (2,) + (4,)*(depth//2) + (2,)*(depth % 2)
    assert len(tree.nodes) == 1+2*sum(4**level for level in range((depth+1)//2))
    assert tuple(tree.fields) == tuple(sorted(set(fields) | set(root[1:1+kind])))
    if kind == 2:
        np.testing.assert_array_equal(tree.coords[[3, 0]], original[[3, 0]])
    elif depth >= 2:
        assert not np.array_equal(tree.coords[0], original[0])
    np.testing.assert_array_equal(coords, original)
    selected = _side(root, original, grid) == side
    assert selected.any() and not selected.all()
    expected = np.where(selected, _local(grid, fields, cuts, values), 0.)
    np.testing.assert_array_equal(tree.predict(grid, sizes), expected)
    # Mutating transient route or leaf buffers after packing must be safe.
    root[3][:] = 0
    values[:] = -1
    np.testing.assert_array_equal(tree.predict(grid, sizes), expected)


@pytest.mark.parametrize("kind", [1, 2])
def test_maximum_distinct_support_and_small_grid(kind):
    sizes = np.full(6, 2)
    coords = coordinates(sizes)
    grid = np.array(list(product(range(2), repeat=6)), np.uint8).T
    fields = np.arange(kind, 6)
    cuts = np.zeros(len(fields), dtype=np.int64)
    route = np.zeros(31, np.uint8)
    if kind == 1:
        route[1] = 1
    else:
        route[:16] = [int((i//4 >= 2) != (i%4 >= 2)) for i in range(16)]
    leaves = np.arange(1 << len(fields), dtype=float) + 1
    tree = pack_branch(kind, 0, kind-1, route, 1, fields, cuts, leaves, sizes, coords)
    active = grid[0] if kind == 1 else grid[0] ^ grid[1]
    expected = active * (1+np.arange(64) % len(leaves))
    np.testing.assert_array_equal(tree.fields, np.arange(6))
    np.testing.assert_array_equal(tree.predict(grid, sizes), expected)


def _shapley(predict, x, ref, groups):
    d = int(groups.max())+1
    games = np.array([predict(np.where(mask & (1 << groups), x, ref))
                      for mask in range(1 << d)])
    exact = np.zeros((len(x), d))
    for j in range(d):
        for mask in range(1 << d):
            if not mask & (1 << j):
                exact[:, j] += ((games[mask | (1 << j)]-games[mask])
                                / (d*comb(d-1, mask.bit_count())))
    return games[0], exact


@pytest.mark.parametrize("kind", [1, 2])
@pytest.mark.parametrize("constant", [False, True])
def test_branch_sum_exact_group_games_and_snapshot(kind, constant):
    rng = np.random.default_rng(237012)
    sizes = np.array([256, 67, 9, 13, 31, 5, 2, 8])
    root, coords = _root(kind, sizes)
    if kind == 1:
        specs = [([0, 1, 2, 2, 3], [170, 22, 7, 0, 9]), ([4, 5, 6, 7], [8, 1, 0, 6])]
    else:
        specs = [([1, 2, 1, 4], [42, 3, 16, 5]), ([5, 1, 6, 7], [3, 54, 0, 2])]
    if constant:
        specs = [([], []), ([], [])]
    parts = [(f, c, rng.integers(-64, 64, size=1 << len(f))/32) for f, c in specs]
    trees = [pack_branch(*root, side, *params, sizes, coords) for side, params in enumerate(parts)]
    bounds = [np.arange(1, n)-.5 for n in sizes]
    bias = .125
    model = ForkTableBoost()
    model.n_features_in_, model.classes_ = len(sizes), np.arange(2)
    model.center_ = (sizes-1.)/2
    model.weights_ = np.full(6, .125)
    model.weights_[0] = .375
    model.estimators_ = [(bias, bounds, sizes, trees)]*6
    snapshot = CompiledAligned().capture(model)

    def direct(x):
        grid = np.array([np.searchsorted(b, v) for b, v in zip(bounds, x.T, strict=True)])
        return bias + np.where(_side(root, coords, grid),
                               _local(grid, *parts[1]), _local(grid, *parts[0]))

    x = rng.random((24, len(sizes))) * sizes
    ref = np.array([68.5, 8.5, 3., 9.5, 7., .5, 0., 4.])
    x[:4] = [np.zeros(len(sizes)), sizes-1, ref, ref+.0001]
    expected = direct(x)
    for groups in (np.arange(len(sizes)), np.array([1, 2, 0, 3, 2, 4, 1, 3])):
        zero, exact = _shapley(direct, x, ref, groups)
        for estimator in (model, snapshot):
            np.testing.assert_array_equal(estimator.decision_function(x), expected)
            baseline, contributions = estimator.explain(x, reference=ref, groups=groups)
            np.testing.assert_array_equal(zero, baseline)
            np.testing.assert_allclose(contributions, exact, rtol=0., atol=1e-13)
            np.testing.assert_allclose(baseline+contributions.sum(axis=1), expected, rtol=0., atol=1e-13)


@pytest.mark.parametrize("changes", [
    {"kind": 3}, {"kind": True}, {"side": -1}, {"side": 2}, {"j": -1}, {"k": 3},
    {"kind": 1, "k": 1}, {"fields": [0]}, {"fields": [1]}, {"fields": [3]},
    {"route": np.zeros(30, np.uint8)}, {"route": np.zeros(31, np.int32)},
    {"route": np.full(31, 2, np.uint8)}, {"values": [0., np.inf]}, {"values": [0.]},
    {"fields": [2]*5, "cuts": [0]*5, "values": np.arange(32.)},
    {"kind": 1, "k": 0, "fields": [2]*6, "cuts": [0]*6, "values": np.arange(64.)},
])
def test_invalid_branches(changes):
    sizes = np.array([2, 7, 3])
    args = dict(kind=2, j=0, k=1, side=0, route=np.zeros(31, np.uint8), fields=[2],
                cuts=[1], values=[.5, .25], sizes=sizes, coords=coordinates(sizes))
    with pytest.raises(ValueError):
        pack_branch(**{**args, **changes})
