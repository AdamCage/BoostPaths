"""Independent predicate and whole-game checks with hand-built trees only."""

from itertools import product
from math import factorial

import numpy as np
import pytest

from boostpaths.geometry import GeometryBoost, GeometryTree
from boostpaths import geometry_kernel as kernel


def _tree(depth, nodes, leaves):
    """Heap positions map to (family, columns, cut[, projection weights])."""
    n = 2**(depth + 1) - 1
    tree = GeometryTree(np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64),
                        np.full((n, 4), -1, dtype=np.int64), np.zeros((n, 4)),
                        np.zeros(n), np.zeros(n))
    for j, (kind, cols, cut, *weights) in nodes.items():
        tree.kind[j], tree.arity[j], tree.cuts[j] = kind, len(cols), cut
        tree.columns[j, :len(cols)] = cols
        if weights:
            tree.weights[j, :len(cols)] = weights[0]
    for j, value in leaves.items():
        tree.leaves[j] = value
    return tree


def _score(kind, values, coef):
    """Evaluate the surface from its formula using all observations at once."""
    if kind == 1:
        return values[:, 0]
    if kind == 2:
        return np.sum(values*coef, axis=1)
    if kind == 3:
        return np.sum(values*values, axis=1)
    if kind == 4:
        return values[:, 0]*values[:, 1]
    assert kind == 5
    return np.where(np.sum(values <= 0, axis=1) % 2, -1., 1.)


def _traverse(tree, x, node=0):
    """Vectorized recursive oracle, independent of both Numba traversal routines."""
    if tree.kind[node] == 0:
        return np.full(len(x), tree.leaves[node])
    n = tree.arity[node]
    cols = tree.columns[node, :n]
    score = _score(tree.kind[node], x[:, cols], tree.weights[node, :n])
    return np.where(score <= tree.cuts[node], _traverse(tree, x, 2*node+1),
                    _traverse(tree, x, 2*node+2))


def _whole_game(trees, intercept, z, ref, groups):
    """Enumerate all players globally, including dummy groups and disjoint branches."""
    n = int(np.max(groups)) + 1
    masks = np.arange(2**n)
    switch = (masks[:, None] & (1 << groups)) != 0
    mixed = np.where(switch[:, None, :], z[None, :, :], ref)
    logits = np.full(mixed.shape[:2], intercept)
    for tree in trees:
        logits += _traverse(tree, mixed.reshape(-1, z.shape[1])).reshape(logits.shape)
    phi = np.zeros((len(z), n))
    for i in range(n):
        for size in range(n):
            without = [m for m in masks if m.bit_count() == size and not m & (1 << i)]
            factor = factorial(size)*factorial(n-size-1) / factorial(n)
            with_i = np.asarray(without) + (1 << i)
            phi[:, i] += factor*np.sum(logits[with_i] - logits[without], axis=0)
    return logits[0, 0], phi, logits[-1]


def _check(trees, z, ref, groups):
    # Use nontrivial translation and scale to catch incorrect handling of references.
    model = GeometryBoost()
    model.n_features_in_ = z.shape[1]
    model.estimators_ = trees
    model.intercept_ = .1875
    model.center_ = np.arange(z.shape[1], dtype=float) - 2
    model.scale_ = 2.**(np.arange(z.shape[1]) % 4 - 1)
    x = model.center_ + z*model.scale_
    reference = None if ref is None else model.center_ + ref*model.scale_
    groups = np.asarray(groups, dtype=np.int64)
    base, phi = model.explain(x, reference=reference, groups=groups)
    expected = _whole_game(trees, model.intercept_, z,
                           np.zeros(z.shape[1]) if ref is None else ref, groups)
    np.testing.assert_allclose(base, expected[0], rtol=0., atol=1e-13)
    np.testing.assert_allclose(phi, expected[1], rtol=0., atol=2e-12)
    np.testing.assert_allclose(base + phi.sum(axis=1), expected[2], rtol=0., atol=2e-12)
    np.testing.assert_allclose(model.decision_function(x), expected[2], rtol=0., atol=1e-13)
    return phi


@pytest.mark.parametrize("groups", [
    np.arange(7), [2, 0, 2, 1, 0, 3, 4], [0, 0, 0, 0, 0, 0, 0],
])
def test_repeated_fields_crossing_branches_and_groups(groups):
    # Group 2 can enter twice in a predicate and again at a different depth.
    first = _tree(3, {
        0: (5, [0, 2, 1], 0.),
        1: (2, [0, 3], .25, [.5, -.25]),
        2: (3, [1, 2], 1.),
        3: (4, [2, 0], -.25),
        4: (1, [0], 0.),
        6: (5, [5, 1, 2, 4], 0.),
    }, {5: .375, 7: -1., 8: .5, 9: .125, 10: -.625, 13: .875, 14: 0.})
    second = _tree(2, {0: (1, [3], -.5), 1: (1, [3], -1.), 2: (4, [1, 5], 0.)},
                   {3: .4, 4: -.3, 5: 1.25, 6: -.75})
    trees = [first, second, _tree(0, {}, {0: -.125}), _tree(0, {}, {0: 0.})]
    rng = np.random.default_rng(117)
    ref = np.array([-.5, 0., 1., -1., -.25, 1., .75])
    z = np.vstack([ref, np.zeros(7), rng.integers(-8, 9, (11, 7))/4])
    phi = _check(trees, z, ref, groups)
    np.testing.assert_array_equal(phi[0], 0.)
    if groups[-1] not in groups[:-1]:
        np.testing.assert_array_equal(phi[:, -1], 0.)


def test_maximum_path_length_and_eight_players():
    # Eight repeated right turns exercise 2**8 coalitions and heap index 510.
    nodes, leaves = {}, {}
    for j in range(8):
        pos = 2**(j+1)-2
        nodes[pos] = (1, [7-j], 0.)
        leaves[2*pos+1] = -j/8.
    leaves[510] = 2.
    z = np.vstack([np.ones(8), -np.ones(8), [1., -1.]*4, np.zeros(8)])
    _check([_tree(8, nodes, leaves)], z, None, np.arange(8))


def test_more_than_eight_global_players_on_disjoint_paths():
    tree = _tree(2, {0: (5, [0, 1], 0.), 1: (5, [2, 3, 4, 5], 0.),
                     2: (5, [6, 7, 8, 9], 0.)}, {3: 1., 4: -2., 5: .5, 6: .75})
    z = np.array([[1., -1.]*5, [1.]*10, [-1., 1.]*5])
    _check([tree], z, -np.ones(10), np.arange(10))


@pytest.mark.parametrize("kind, cols, cut, weights", [
    (1, [0], 0., ()), (2, [1, 0], 0., (.5, -.5)), (3, [0, 1], 1., ()),
    (4, [1, 0], 0., ()), (5, [0, 1], 0., ()), (5, [1, 2, 0], 0., ()),
    (5, [1, 0, 3, 2], 0., ()),
])
def test_surfaces_ties_signed_zeros_and_partition(kind, cols, cut, weights):
    # Include signed zeros, equal operands, and values on both sides of a radial cut.
    grid = [-1., -0., 0., 1.]
    z = np.asarray(list(product(grid, repeat=4)) +
                   [[np.nextafter(1., direction), 0., -1., 1.] for direction in (0., 2.)] +
                   [[np.nextafter(0., direction), 1., 0., -1.] for direction in (-1., 1.)])
    tree = _tree(1, {0: (kind, cols, cut, weights)} if weights else {0: (kind, cols, cut)},
                 {1: -.75, 2: 1.25})
    ids, coef = tree.columns[0], tree.weights[0]
    score = _score(kind, z[:, cols], coef[:len(cols)])
    actual = [kernel._scalar(kind, row, ids, coef, len(cols)) for row in z]
    np.testing.assert_array_equal(actual, score)
    np.testing.assert_array_equal(tree.predict_standardized(z), np.where(score > cut, 1.25, -.75))
    rows = np.arange(len(z)-1, -1, -1)
    expected = score[rows] > cut
    left, right = rows[~expected], rows[expected]
    m = kernel._partition(z, rows, kind, ids, coef, len(cols), cut)
    assert m == len(left)
    np.testing.assert_array_equal(rows, np.r_[left, right])


@pytest.mark.parametrize("kind", [2, 3, 4, 5])
def test_grid_winner_matches_direct_sum_at_inclusive_cuts(kind):
    # Projection/product grids share 32 upper bounds. The radial grid starts at .25.
    cuts = {2: .1875*np.arange(-15, 17), 3: .25*np.arange(1, 33),
            4: .1875*np.arange(-15, 17), 5: np.array([0.])}[kind]
    # 1e20 would overflow an int64 conversion before saturation to the edge bins.
    v = np.r_[np.nextafter(cuts, -np.inf), cuts, np.nextafter(cuts, np.inf),
              -1e4, 1e4, -1e20, 1e20]
    z = np.column_stack((v if kind != 3 else np.sqrt(np.abs(v)),
                         np.ones(len(v)) if kind == 4 else np.zeros(len(v))))
    ids = np.array([0, 1, -1, -1])
    w = np.array([1., 0., 0., 0.])
    rows = np.random.default_rng(71).permutation(len(z))
    n = len(rows)-1
    g = ((np.arange(len(z))*7) % 11 - 5) / 8.
    h = (np.arange(len(z)) % 3 + 1.) / 16.
    score = _score(kind, z[rows[:n]], w[:2])
    expected = np.searchsorted(cuts, score, side="left")
    counts = np.full(65, -1, dtype=np.int64)
    gain, cut = kernel._candidate(z, rows, g, h, n, kind, ids, w, 2, 2, .5, counts,
                                  np.zeros(65), np.zeros(65))
    np.testing.assert_array_equal(counts[:len(cuts)+1],
                                  np.bincount(expected, minlength=len(cuts)+1))
    best = -1.
    for t in cuts:
        left, right = rows[:n][score <= t], rows[:n][score > t]
        if min(len(left), len(right)) < 2:
            continue
        value = sum(g[i].sum()**2 / (.5+h[i].sum()) for i in (left, right))
        if value > best:
            best, best_cut = value, t
    assert gain == pytest.approx(best, abs=1e-14)
    if best >= 0:
        assert cut == best_cut


def test_histogram_sparse_bins_ties_and_minimum():
    counts = np.zeros(65, dtype=np.int64)
    counts[[0, 32, 64]] = 3
    g = np.zeros(65)
    g[[0, 32, 64]] = [-.25, 0., .25]
    h = counts/4.
    gain, index = kernel._best(counts, g, h, 65, 3, .5)
    assert index == 0  # equal gains, choose first occupied left endpoint
    assert gain == pytest.approx(.25**2*(1/1.25 + 1/2.))
    assert kernel._best(counts, g, h, 65, 4, .5) == (-1., -1)


@pytest.mark.parametrize("width", [2, 3, 4])
def test_bit_parity_equals_direct_histogram(width):
    rng = np.random.default_rng(116)
    z = rng.integers(-2, 3, size=(137, 6)).astype(float)
    rows = rng.permutation(len(z))
    cols = np.array([4, 2, 5, 0])
    g = rng.normal(size=len(z))
    h = rng.uniform(.01, .25, size=len(z))
    bits = np.zeros((z.shape[1]+1, len(z)), dtype=np.uint8)
    bits[:-1] = z[rows].T <= 0
    predicted = _score(5, z[rows][:, cols[:width]], None)
    groups = rows[predicted < 0], rows[predicted > 0]
    expected = sum(g[i].sum()**2 / (.5+h[i].sum()) for i in groups)
    args = (bits, g[rows], h[rows], (g[rows].sum(), h[rows].sum()), cols, width)
    minimum = min(map(len, groups))
    assert kernel._parity(*args, minimum, .5) == pytest.approx(expected, abs=1e-12)
    assert kernel._parity(*args, minimum+1, .5) == -1.


@pytest.mark.parametrize("problem", ["depth", "support"])
def test_invalid_manual_paths_rejected_before_fixed_buffer_overrun(problem):
    if problem == "depth":
        nodes = {2**j-1: (1, [0], 0.) for j in range(9)}
        tree = _tree(9, nodes, {511: 1.})
    else:
        nodes = {0: (5, [0, 1, 2, 3], 0.), 1: (5, [4, 5, 6, 7], 0.), 3: (1, [8], 0.)}
        tree = _tree(3, nodes, {7: 1.})
    with pytest.raises(ValueError, match=problem):
        _check([tree], np.ones((1, 9)), None, np.arange(9))


@pytest.mark.parametrize("factor", [1e-200, 1e200])
def test_invalid_scale_detected_before_any_trees(factor):
    x = factor*np.array([[-1.], [-2.], [1.], [2.]])
    with pytest.raises(ValueError, match="Rescale"):
        GeometryBoost()._train(x, np.array([0., 0., 1., 1.]), 0, 0)


def test_overflow_after_standardizing_input_validation_or_reference():
    model = GeometryBoost()
    model.n_features_in_ = 1
    model.estimators_ = []
    model.center_ = np.zeros(1)
    model.scale_ = np.array([1e-100])
    x = np.array([[1e300]])
    with np.errstate(over="ignore"):
        with pytest.raises(ValueError, match="standardized input"):
            model.decision_function(x)
        with pytest.raises(ValueError, match="standardized reference"):
            model.explain(np.zeros((1, 1)), reference=x[0])
        tr = 1e-100*np.array([[-1.], [-2.], [1.], [2.]])
        with pytest.raises(ValueError, match="standardized validation"):
            model._train(tr, np.array([0., 0., 1., 1.]), 0, 0, (x, np.ones(1)))
