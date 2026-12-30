"""Audit integer threshold search without constructing or fitting a classifier."""
from itertools import combinations, product

import numpy as np
import pytest

from boostpaths.fork_table import coordinates
from boostpaths.route_alignment import align, refine, shortlist


def _profile(grid, cols, rows, g, h, cuts, ridge):
    """Reduction in penalized WLS from adding a parity to an unpenalized constant."""
    signs = np.where(grid[np.ix_(cols, rows)] >= cuts[:, None], 1., -1.).prod(axis=0)
    w = np.sqrt(h[rows])
    y = np.append(g[rows] / w, 0.)
    design = np.vstack((np.column_stack((w, w * signs)), [0., np.sqrt(ridge)]))

    def error(x):
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        residual = y - x @ beta
        return residual @ residual

    return error(design[:, :1]) - error(design)


def _dense_pass(grid, sizes, cols, rows, g, h, cuts, ridge):
    """Rebuild the two-column regression for every possible trial threshold."""
    cuts = cuts.copy()
    best = _profile(grid, cols, rows, g, h, cuts, ridge)
    for j, field in enumerate(cols):
        n = sizes[field]
        if n <= 2:
            continue
        margin = max(1, n // 8)
        trial = cuts.copy()
        for k in range(margin, n - margin + 1):
            trial[j] = k
            gain = _profile(grid, cols, rows, g, h, trial, ridge)
            if gain > best + 1e-10:
                best = gain
                cuts[j] = k
    return best, cuts


def _random(seed=198011):
    rng = np.random.default_rng(seed)
    sizes = np.array([4, 16, 7, 2, 31, 5, 96, 3])
    grid = np.stack([rng.integers(k, size=311, dtype=np.uint8) for k in sizes])
    rows = rng.permutation(grid.shape[1])[:209]
    return grid, sizes, rows, rng.normal(size=311), rng.uniform(.03, .25, 311)


@pytest.mark.parametrize("cols,start,ridge", [
    ([4, 1, 2], [3, 14, 4], .125),
    ([1, 5, 3, 6], [8, 3, 1, 68], 1.),
    ([7, 3, 2, 0], [1, 1, 6, 2], 12.),
    ([6, 4, 2], [48, 15, 2], 4.),
])
def test_refine_matches_dense_sweeps_and_is_monotone(cols, start, ridge):
    grid, sizes, rows, grad, hess = _random(198011 + cols[0])
    cols = np.asarray(cols)
    initial = np.asarray(start)
    expected = initial.copy()
    last = -np.inf
    for passes in range(6):
        if passes:
            best, expected = _dense_pass(grid, sizes, cols, rows, grad, hess, expected, ridge)
        else:
            best = _profile(grid, cols, rows, grad, hess, expected, ridge)
        actual, cuts = refine(grid, sizes, cols, rows, grad, hess, initial, ridge, passes)
        np.testing.assert_array_equal(initial, start)
        np.testing.assert_array_equal(cuts, expected)
        assert actual == pytest.approx(best, rel=2e-11, abs=2e-11)
        assert actual >= last
        last = actual


def test_profile_removes_intercept_and_ignores_outside_gradients():
    grid, sizes, rows, grad, hess = _random()
    cols, cuts = np.array([5, 2, 6, 4]), np.array([2, 4, 39, 18])
    expected, expected_cuts = refine(grid, sizes, cols, rows, grad, hess, cuts, 3., 3)
    bad = np.setdiff1d(np.arange(len(grad)), rows)
    grad[bad], hess[bad] = np.nan, np.nan
    for shift in (-4., 0., 5.):
        actual, moved = refine(grid, sizes, cols, rows, grad + shift*hess, hess, cuts, 3., 3)
        assert actual == pytest.approx(expected, abs=2e-11, rel=2e-11)
        np.testing.assert_array_equal(moved, expected_cuts)


@pytest.mark.parametrize("truth,answer", [(1, 2), (2, 2), (14, 14), (15, 14)])
def test_inclusive_margin_and_binary_columns(truth, answer):
    grid = np.array(list(product(range(16), range(2), range(2))), dtype=np.uint8).T.copy()
    sizes = np.array([16, 2, 2])
    cols = np.arange(3)
    rows = np.arange(grid.shape[1])
    target = np.array([truth, 1, 1])
    g = .5 * np.where(grid >= target[:, None], 1., -1.).prod(axis=0)
    h = np.full(len(rows), .25)
    gain, cuts = refine(grid, sizes, cols, rows, g, h, np.array([8, 1, 1]), 2., 2)
    np.testing.assert_array_equal(cuts, [answer, 1, 1])
    assert gain == pytest.approx(_profile(grid, cols, rows, g, h, cuts, 2.))


def test_shortlist_matches_quantized_dense_ranking_at_all_anchors():
    grid, sizes, rows, g, h = _random()
    coords = coordinates(sizes)
    cols = np.array([4, 2, 6, 0, 5, 1])
    residual = g[rows] - h[rows] * (g[rows].sum() / h[rows].sum())
    q = np.rint(7 * residual / np.max(np.abs(residual)))
    expected = []
    for anchor in (8, 5, 11):
        for degree in (3, 4):
            scores = {}
            for subset in combinations(cols, degree):
                signs = [np.where(coords[c, grid[c, rows]] < anchor, -1., 1.) for c in subset]
                z = np.prod(signs, axis=0)
                z -= z.mean()
                scores[subset] = (q @ z)**2 / (z @ z + 4.)
            expected.extend((s, anchor) for s in sorted(scores, key=scores.get, reverse=True)[:2])
    found = [(tuple(s), a) for s, a in shortlist(grid, coords, cols, rows, g, h, 4.)]
    assert found == expected


def _shifted(cuts, seed=198):
    rng = np.random.default_rng(seed)
    dims = len(cuts)
    sizes = np.full(dims + 2, 16)
    grid = rng.integers(16, size=(dims + 2, 3007), dtype=np.uint8)
    rows = rng.permutation(grid.shape[1])[:2500]
    cols = np.roll(np.arange(1, dims + 1), 1)
    g = .5 * np.where(grid[cols] < np.array(cuts)[:, None], -1., 1.).prod(axis=0)
    return grid, sizes, coordinates(sizes), cols, rows, g, np.full(len(g), .25)


@pytest.mark.parametrize("truth,mode", [
    ([5, 5, 5], "coarse"),
    ([11, 11, 11, 11], "coarse"),
    ([7, 11, 5], "refine"),
    ([6, 9, 10, 7], "refine"),
])
def test_alignment_recovers_shifted_parity_and_respects_pilot(truth, mode):
    grid, sizes, coords, cols, rows, grad, hess = _shifted(truth)
    old = coords.copy()
    result = align(grid, sizes, coords, cols, rows, grad, hess, 4., mode)
    np.testing.assert_array_equal(coords, old)
    assert not np.shares_memory(result, coords)
    np.testing.assert_array_equal(result[[0, -1]], coords[[0, -1]])
    assert np.all(np.diff(result, axis=1) >= 0)
    assert result.min() >= 0 and result.max() <= 15
    for c, cut in zip(cols, truth, strict=True):
        np.testing.assert_array_equal(result[c] >= 8, np.arange(16) >= cut)
    # Poison both the unused tail of discovery rows and every non-discovery row.
    forbidden = np.setdiff1d(np.arange(len(grad)), rows[:2048])
    grad[forbidden] = hess[forbidden] = np.nan
    again = align(grid, sizes, coords, cols, rows, grad, hess, 4., mode)
    np.testing.assert_array_equal(again, result)


def test_constant_fields_empty_bins_and_equal_scores():
    grid = np.zeros((4, 128), dtype=np.uint8)
    sizes, cols, rows = np.array([1, 2, 5, 16]), np.arange(4), np.arange(128)
    g, h = np.tile([-.5, .5], 64), np.full(128, .25)
    coords = coordinates(sizes)
    initial = np.array([0, 1, 3, 8])
    gain, cuts = refine(grid, sizes, cols, rows, g, h, initial, 3., 3)
    assert gain == 0.
    np.testing.assert_array_equal(cuts, initial)
    assert align(grid, sizes, coords, cols, rows, g, h, 3., "refine") is coords
    expected = [(s, a) for a in (8, 5, 11) for s in ((0, 1, 2), (0, 1, 3), (0, 1, 2, 3))]
    found = [(tuple(s), a) for s, a in shortlist(grid, coords, cols, rows, g, h, 3.)]
    assert found == expected


def test_alignment_switches_across_search_charge_on_sixty_four_rows():
    grid = np.array(list(product(range(16), range(2), range(2))), dtype=np.uint8).T.copy()
    sizes, cols, rows = np.array([16, 2, 2]), np.arange(3), np.arange(64)
    coords = coordinates(sizes)
    cuts = np.array([5, 1, 1])
    signs = np.where(grid >= cuts[:, None], 1., -1.).prod(axis=0)
    h, ridge = np.full(64, .25), 3.
    charge = 3. * np.log(4.)  # One triple, three anchors.
    scale = np.sqrt(charge / _profile(grid, cols, rows, signs, h, cuts, ridge))
    for mode in ("coarse", "refine"):
        below = align(grid, sizes, coords, cols, rows, .99*scale*signs, h, ridge, mode)
        above = align(grid, sizes, coords, cols, rows, 1.01*scale*signs, h, ridge, mode)
        assert below is coords
        assert above is not coords
        np.testing.assert_array_equal(above[0] >= 8, np.arange(16) >= 5)
        np.testing.assert_array_equal(above[1:], coords[1:])


def test_alignment_skips_ineligible_and_unshifted_signals():
    grid, sizes, coords, cols, rows, g, h = _shifted([8, 8, 8])
    for c, r, grad, mode in (
        (cols, rows, g, "off"),
        (cols[:2], rows, g, "refine"),
        (cols, rows[:63], g, "coarse"),
        (cols, rows, g, "refine"),
    ):
        assert align(grid, sizes, coords, c, r, grad, h, 4., mode) is coords
    with pytest.raises(ValueError, match="Invalid alignment mode"):
        align(grid, sizes, coords, cols, rows, g, h, 4., "bad")
