"""Exhaustive, dense reference for the direction-regularized tree builder.

The reference reassigns every row, constructs the full n x n penalty, solves
for every leaf jointly and evaluates the original quadratic at the solution.
It deliberately shares no sorting, histogram or solve code with the builder.
"""

import numpy as np
import pytest


TOL = 1e-12


@pytest.fixture(scope="module")
def builder():
    from boostpaths.direction import fit_tree

    return fit_tree


def _minimum(labels, gradient, metric, beta):
    """Return minus min Q and the minimizer in the numeric order of the leaves."""
    z = np.eye(labels.max() + 1)[labels]
    matrix = z.T @ metric @ z + beta * np.eye(z.shape[1])
    weights = np.linalg.solve(matrix, -(z.T @ gradient))
    update = z @ weights
    value = gradient @ update + (update @ metric @ update + beta * (weights @ weights)) / 2
    return -value, weights


def _dense_tree(x, gradient, hessian, factor, beta, strength, min_leaf, depth):
    metric = np.diag(hessian) + strength * (factor @ factor.T)
    labels = np.zeros(len(x), dtype=int)
    levels = [0]
    splits = []
    score, weights = _minimum(labels, gradient, metric, beta)
    while True:
        candidates = []
        for leaf, level in enumerate(levels):
            mask = labels == leaf
            if level >= depth or mask.sum() < 2 * min_leaf:
                continue
            for j in range(x.shape[1]):
                values = np.unique(x[mask, j])
                for lo, hi in zip(values[:-1], values[1:], strict=True):
                    cut = (lo + hi) / 2
                    right = mask & (x[:, j] > cut)
                    if min(right.sum(), mask.sum() - right.sum()) < min_leaf:
                        continue
                    trial = labels.copy()
                    trial[right] = len(levels)
                    value, w = _minimum(trial, gradient, metric, beta)
                    if value - score > TOL:
                        candidates.append(((j, cut, leaf), value, w, trial))
        if not candidates:
            return splits, weights, score, labels
        top = max(c[1] for c in candidates)
        key, score, weights, labels = min(
            (c for c in candidates if top - c[1] <= TOL), key=lambda c: c[0]
        )
        j, cut, leaf = key
        splits.append((leaf, j, cut))
        levels[leaf] += 1
        levels.append(levels[leaf])


def _check(builder, x, gradient, hessian, factor, beta, strength, min_leaf, depth):
    inputs = x, gradient, hessian, factor, beta, strength, min_leaf, depth
    splits, weights, score, labels = _dense_tree(*inputs)
    tree = builder(*inputs)
    assert len(tree.splits) == len(splits)
    for (leaf, j, cut), (i, k, border) in zip(tree.splits, splits, strict=True):
        assert (leaf, j) == (i, k)
        assert cut == pytest.approx(border, abs=1e-14, rel=1e-14)
    assert tree.score == pytest.approx(score, abs=2e-11, rel=2e-11)
    np.testing.assert_allclose(tree.weights, weights, atol=2e-11, rtol=2e-11)
    np.testing.assert_allclose(tree.predict(x), weights[labels], atol=2e-11, rtol=2e-11)
    return tree


@pytest.mark.parametrize("seed", range(48))
def test_greedy_path_matches_exhaustive_dense_search(builder, seed):
    rng = np.random.default_rng(600101 + seed)
    n, p, rank = rng.integers(8, 24), rng.integers(2, 6), rng.integers(1, 7)
    x = rng.normal(size=(n, 2 * p))[:, ::2]  # strided
    if seed % 3 == 0:
        x[:] = np.rint(x)
    if seed % 3 == 1:
        x = np.asfortranarray(x)
    if seed % 3 == 2:
        x = np.ascontiguousarray(x)
    if seed % 4 == 0:
        x[:, -1] = x[:, 0]
    if seed % 7 == 0:
        x[:, -1] = 1.0
    g = rng.uniform(-1, 1, n)
    h = rng.uniform(.002, .25, n) if seed % 4 else np.full(n, .25)
    factor = rng.normal(size=(n, rank))
    if seed % 5:
        factor -= factor.mean(axis=0)
    if rank > 1 and seed % 2:
        factor[:, -1] = factor[:, 0]
    factor /= 1 + np.linalg.norm(factor, 2)
    beta = (.1, 1., 3.)[seed % 3]
    strength = (1., 0., 4., .1, 12.)[seed % 5]
    min_leaf = 1 + seed % 4
    for depth in (1, 2):
        _check(builder, x, g, h, factor, beta, strength, min_leaf, depth)


def _sibling_case():
    x = np.repeat([0., 1., 2.], 2)[:, None]
    g = np.repeat([-.9, .5, .7], 2)
    h = np.full(6, .25)
    factor = (x - 1) / 2
    return x, g, h, factor, .5, 1., 2


def test_dense_reference_has_a_split_that_requires_refitting_its_sibling():
    args = _sibling_case()
    _, w1, s1, _ = _dense_tree(*args, 1)
    splits, w2, s2, _ = _dense_tree(*args, 2)
    assert splits == [(0, 0, .5), (1, 0, 1.5)]
    np.testing.assert_allclose(w1, [.525, -.75])
    np.testing.assert_allclose(w2, [11/15, -1., -1/3])
    assert s1 == pytest.approx(1.3725)
    assert s2 == pytest.approx(209/150)
    # Hand-derived quadratic for the three groups. With w[0] frozen at .525
    # the other two coefficients minimize Q at -1 and (.525 - 1.4) / 2.
    fixed = np.array([w1[0], -1., (w1[0] - 1.4)/2])
    frozen_score = -np.dot([-1.8, 1., 1.4], fixed) - (
        fixed @ fixed + (fixed[2] - fixed[0])**2
    ) / 2
    assert frozen_score == pytest.approx(1.36078125)
    assert frozen_score < s1 < s2


def test_global_gain_reoptimizes_the_unsplit_leaf(builder):
    args = _sibling_case()
    stump = _check(builder, *args, 1)
    tree = _check(builder, *args, 2)
    assert tree.weights[0] - stump.weights[0] == pytest.approx(5/24)
    # Querying exactly on the threshold must retain the existing leaf.
    xt = np.array([-.5, .5, np.nextafter(.5, 1.), 1.5, np.nextafter(1.5, 2.)])[:, None]
    np.testing.assert_allclose(tree.predict(xt), [11/15, 11/15, -1., -1., -1/3])


def test_direction_can_reverse_the_root_winner(builder):
    a = np.repeat([-1., 1.], 4)
    b = np.tile([-1., 1.], 4)
    x = np.column_stack((a, b))
    g, h = -.5*a - .4*b, np.full(8, .25)
    factor = a[:, None] / np.sqrt(8)
    plain = _check(builder, x, g, h, factor, .5, 0., 2, 1)
    coupled = _check(builder, x, g, h, factor, .5, 1., 2, 1)
    assert plain.splits[0][1] == 0
    assert coupled.splits[0][1] == 1


@pytest.mark.parametrize(
    "columns, second",
    [
        ([[0, 0, 0, 1], [0, 1, 0, 0]], (1, 1, .5)),  # feature before leaf
        ([[2, 3, 0, 1]], (1, 1, .5)),                  # threshold before leaf
        ([[0, 1, 0, 1]], (0, 1, .5)),                  # then leaf
    ],
)
def test_equal_gain_priority_across_leaves(builder, columns, second):
    x = np.repeat(np.array([[0, 0, 1, 1], *columns], dtype=float).T, 2, axis=0)
    g = np.repeat([-.75, -.25, .25, .75], 2)
    tree = _check(builder, x, g, np.full(8, .25), np.zeros((8, 2)), .1, 2., 2, 2)
    assert tuple(tree.splits[1]) == second


@pytest.mark.parametrize("delta, winner", [(0., 0), (1e-13, 0), (1e-11, 1)])
def test_absolute_tie_tolerance(builder, delta, winner):
    # Scores are (1-delta)^2 and (1+delta)^2, differing by 4*delta.
    x = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    g = np.array([-1., delta, -delta, 1.])
    tree = _check(builder, x, g, np.full(4, .25), np.zeros((4, 1)), .5, 0., 2, 1)
    assert tree.splits[0][1] == winner


@pytest.mark.parametrize("scale, count", [(.5e-6, 0), (2e-6, 1)])
def test_positive_gain_floor(builder, scale, count):
    x = np.array([[0.], [1.]])
    g = np.array([-scale, scale])
    tree = _check(builder, x, g, np.full(2, .25), np.zeros((2, 1)), .75, 0., 1, 1)
    assert len(tree.splits) == count  # the only possible gain is scale**2


@pytest.mark.parametrize("case", ["constant_x", "zero_g", "small_leaf", "negative_gain"])
def test_stopping_retains_one_optimized_leaf(builder, case):
    x = np.arange(6, dtype=float)[:, None]
    factor = (x - 2.5) / 5
    g = np.linspace(-.75, .5, 6)
    if case == "constant_x":
        x[:] = 1.
    if case == "zero_g":
        g[:] = 0.
    if case == "negative_gain":
        g[:] = .3  # splitting duplicates the L2 cost
    m = 4 if case == "small_leaf" else 1
    tree = _check(builder, x, g, np.full(6, .25), factor, 3., 1., m, 2)
    assert len(tree.splits) == 0
    np.testing.assert_allclose(tree.weights, [-g.sum()/4.5], atol=1e-13)
