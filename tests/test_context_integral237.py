"""Joint dense Gaussian integration over actual small trees with one binary root."""

from collections import defaultdict
from itertools import combinations, product
from math import log, prod

import numpy as np
import pytest

from boostpaths.context_paths.kernel import combine, histogram
from boostpaths.lattice_paths.integral import solve


def _contrast(children, mass):
    """Derive a unit vector in child coordinates using weighted null spaces."""
    h = np.array([mass[c].sum() for c in children])
    nuisance = np.ones((len(h), 1))
    if len(h) == 4:
        nuisance = np.column_stack((nuisance, list(product((0, 1), repeat=2))))
    basis, _ = np.linalg.qr(h[:, None] * nuisance, mode="complete")
    column = np.zeros_like(mass)
    for cell, value in zip(children, basis[:, -1], strict=True):
        column[cell] = value
    return column


def _trees(bits, mass, cells, free, prior):
    """Enumerate local hierarchies. Empty addresses inherit all parent effects."""
    families = []
    for order in (1, 2):
        choices = []
        for selected in combinations(free, order):
            patterns = product((0, 1), repeat=order)
            tests = bits[cells][:, selected]
            children = [cells[(tests == b).all(axis=1)] for b in patterns]
            if all(mass[c].sum() > 0. for c in children):
                choices.append((selected, children))
        if choices:
            families.append(choices)
    if not families:
        yield 1., ()
        return
    yield 1. - prior, ()
    for family in families:
        for selected, children in family:
            available = tuple(j for j in free if j not in selected)
            split = (tuple(cells), len(selected), _contrast(children, mass))
            parts = [_trees(bits, mass, c, available, prior) for c in children]
            for subtrees in product(*parts):
                weight = prior * prod(p for p, _ in subtrees) / (len(families) * len(family))
                yield weight, (split,) + tuple(s for _, tree in subtrees for s in tree)


def _dense(regions, pair, ridge, power, prior):
    """Fit the intercept and every node jointly for each fully specified tree."""
    g, h = [np.concatenate([region[i] for region in regions]) for i in (0, 1)]
    cells = np.split(np.arange(len(h)), [len(regions[0][0])])
    choices = []
    for address in cells:
        depth = len(address).bit_length() - 1
        bits = np.zeros((len(h), depth), np.int64)
        bits[address] = list(product((0, 1), repeat=depth))
        trees = list(_trees(bits, h, address, tuple(range(depth)), prior))
        if np.all(h[address] > 0.):
            assert len(trees) == (1, 2, 10)[depth]
        choices.append(trees)
    # Even a joint context map has only two children. Its descendants are
    # optional local trees, with no free branch-specific intercepts.
    root = (tuple(range(len(h))), 1, _contrast(cells, h))
    structures = [(1. - prior, ())]
    for (p, left), (q, right) in product(*choices):
        structures.append((prior * p * q, (root, *left, *right)))
    assert sum(p for p, _ in structures) == pytest.approx(1., abs=1.e-13, rel=0.)

    log_bayes, steps = [], []
    for _, tree in structures:
        design = np.column_stack([np.ones(len(h)), *(v for _, _, v in tree)])
        gram = design.T @ (h[:, None] * design)
        np.testing.assert_allclose(gram, np.diag(np.diag(gram)), atol=2.e-13, rtol=0.)
        precision = ridge * np.eye(design.shape[1]) + power * gram
        rhs = power * (design.T @ g)
        mean = np.linalg.solve(precision, rhs)
        sign, log_ratio = np.linalg.slogdet(precision / ridge)
        assert sign == 1
        log_bayes.append(.5 * (rhs @ mean - log_ratio))
        steps.append(design @ mean)

    # The intercept is shared by the root-stop model and every open model.
    logw = [log(p) + value - log_bayes[0]
            for (p, _), value in zip(structures, log_bayes, strict=True)]
    logz = np.logaddexp.reduce(logw)
    posterior = np.exp(np.asarray(logw) - logz)
    predicted = posterior @ steps
    opened = posterior[1:].sum()
    splits = pairs = continuation = 0.
    visits = defaultdict(float)
    for p, (_, tree) in zip(posterior, structures, strict=True):
        splits += p * len(tree)
        continuation += p * (len(tree) > 1)
        for address, order, _ in tree[1:]:
            pairs += p * (order == 2)
            visits[address] += p
    # Local state diagnostics are conditional on having reached the root split.
    below = int(opened < .5) + sum(v < .5 * opened for v in visits.values())
    stats = np.array([1 + len(visits), splits, below, logz, pairs, opened,
                      opened if pair else 0., continuation if pair else 0.])
    return predicted, stats


def _local(region, options):
    grad, mass = region
    depth = len(mass).bit_length() - 1
    values, stats = solve(grad, mass, depth, 2, **options)
    return grad.sum(), mass.sum(), values, stats


def _verify(regions, pair, options):
    expected, summary = _dense(regions, pair, **options)
    left, right = [_local(r, options) for r in regions]
    a, b, stats = combine(left, right, pair, **options)
    np.testing.assert_allclose(stats, summary, rtol=2.e-12, atol=2.e-12)
    np.testing.assert_allclose(np.r_[a, b], expected, rtol=2.e-12, atol=2.e-12)
    assert len(a) == len(left[2]) and len(b) == len(right[2])
    # Only the common intercept contributes to the Hessian-weighted mean.
    power, ridge = options["power"], options["ridge"]
    center = power * (left[0] + right[0]) / (ridge + power * (left[1] + right[1]))
    mass = np.r_[regions[0][1], regions[1][1]]
    np.testing.assert_allclose(mass @ (np.r_[a, b] - center), 0., rtol=0., atol=3.e-12)
    # All within-region contrasts must shrink by the same root probability.
    for result, (_, _, values, _), (_, h) in zip((a, b), (left, right), regions, strict=True):
        actual = result - np.average(result, weights=h)
        contrast = values - np.average(values, weights=h)
        np.testing.assert_allclose(actual, summary[5] * contrast, atol=2.e-12, rtol=2.e-12)
    return stats


@pytest.mark.parametrize("pair", [False, True])
@pytest.mark.parametrize("left,right,missing", [
    ((2, 3), (2, 3), ((), ())),             # Shared dictionary, independent structures.
    ((2, 3), (5, 4), ((), ())),             # Different physical fields.
    ((3, 2), (4,), ((1,), ())),             # Three occupied cells, no pair.
    ((2,), (2, 3), ((), (0, 2))),           # Constant second test on one side.
    ((2, 3), (2, 3), ((0, 3), (1, 2, 3))),  # Disconnected and singleton support.
    ((), (5, 4), ((), (3,))),
    ((), (), ((), ())),
])
def test_joint_enumeration_on_routed_histograms(pair, left, right, missing):
    rng = np.random.default_rng(237011)
    grid = np.array(list(product((0, 1), repeat=6)), np.uint8).T.copy()
    side = grid[0] ^ grid[1] if pair else grid[0]
    g = rng.normal(0., .45, grid.shape[1])
    h = rng.uniform(.03, .25, grid.shape[1])
    regions = []
    for branch, fields in enumerate((left, right)):
        d = len(fields)
        address = np.zeros(grid.shape[1], np.int64)
        for i, j in enumerate(fields):
            address += (1 << (d-1-i)) * grid[j]
        rows = rng.permutation(np.flatnonzero((side == branch) & ~np.isin(address, missing[branch])))
        ids, grad, mass = histogram(grid, np.asarray(fields, np.int64), np.zeros(d, np.int64),
                                    rows, g, h)
        np.testing.assert_array_equal(ids, address[rows])
        for sums, source in ((grad, g), (mass, h)):
            direct = [source[rows[address[rows] == i]].sum() for i in range(1 << d)]
            np.testing.assert_allclose(sums, direct, atol=1.e-14, rtol=0.)
        np.testing.assert_array_equal(np.flatnonzero(mass == 0.), missing[branch])
        regions.append((grad, mass))
    for options in (dict(ridge=3., power=.5, prior=.65), dict(ridge=.73, power=1., prior=.31)):
        stats = _verify(regions, pair, options)
        reverse = _verify(regions[::-1], pair, options)
        np.testing.assert_allclose(reverse, stats, rtol=2.e-12, atol=2.e-12)


def test_descendant_evidence_changes_q_with_identical_regional_totals():
    options = dict(ridge=3., power=.5, prior=.65)
    right = (np.zeros(1), np.array([4.]))
    h = np.array([1., 2., 4., 3.])
    flat = _verify([(np.zeros(4), h), right], True, options)
    contrast = (np.array([6., -6., -6., 6.]), h)
    signal = _verify([contrast, right], True, options)
    axis = _verify([contrast, right], False, options)
    assert signal[5] > flat[5] and 0. < signal[7] < signal[5]
    np.testing.assert_allclose(axis[:6], signal[:6], rtol=0., atol=1.e-13)
    assert axis[6] == axis[7] == 0.
