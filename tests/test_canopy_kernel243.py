"""Independent direct-row checks of canopy splits, corrections and predictions."""
from itertools import product

import numpy as np
import pytest
from scipy.special import expit

from boostpaths.canopy_paths import kernel


def _arrays(depth):
    return np.full((2**depth - 1, 5), -1, np.int32), np.zeros(2**(depth + 1) - 1)


def _reference(x, y, raw, depth, reg, minimum, rate, penalty):
    """Rebuild each child's row set and sum it separately. No histograms."""
    rules, values = _arrays(depth)
    stats = np.zeros(8)
    p = expit(raw)
    g, h = y - p, p * (1. - p)
    fitted = raw.copy()

    def score(rows):
        if len(rows) < minimum or h[rows].sum() <= 1.e-10:
            return -np.inf
        return g[rows].sum()**2 / (h[rows].sum() + reg)

    def walk(k, rows):
        values[k] = rate * np.clip(g[rows].sum() / (h[rows].sum() + reg), -5., 5.)
        if k >= len(rules) or len(rows) < 2 * minimum:
            fitted[rows] += values[k]
            return
        # A missing bin cannot introduce an earlier representative of a row split.
        cuts = [(j, int(t), x[rows, j] > t) for j in range(x.shape[1])
                for t in np.unique(x[rows, j])[:-1]]
        seed = -np.inf
        for j, t, mask in cuts:
            value = score(rows[mask]) + score(rows[~mask])
            if value > seed + 1.e-10:
                seed, a, u, axis = value, j, t, mask
        if not np.isfinite(seed):
            fitted[rows] += values[k]
            return
        stats[3] += len(rows)
        stats[4] += min(axis.sum(), (~axis).sum())
        best, rule, chosen = seed, (a, u, a, u, 12), axis
        if penalty >= 0.:
            for j, t, second in cuts:
                if j == a:
                    continue
                masks = (~axis & ~second, ~axis & second, axis & ~second,
                         axis & second, axis != second)
                for code, mask in zip((1, 2, 4, 8, 6), masks, strict=True):
                    value = score(rows[mask]) + score(rows[~mask]) - penalty
                    if value > best + 1.e-10:
                        best, rule, chosen = value, (a, u, j, t, code), mask
        if best <= score(rows) + 1.e-10:
            fitted[rows] += values[k]
            return
        rules[k] = rule
        code = rule[-1]
        stats[{12: 0, 6: 2}.get(code, 1)] += 1
        if code != 12:
            # Nearest union of the two cached axis regions by symmetric difference.
            candidates = (axis, ~axis, np.zeros_like(axis), np.ones_like(axis))
            stats[5] += min(np.sum(chosen != mask) for mask in candidates)
            stats[6] += min(chosen.sum(), (~chosen).sum())
            stats[7] += best - seed
        walk(2*k + 1, rows[~chosen])
        walk(2*k + 2, rows[chosen])

    walk(0, np.arange(len(y)))
    return rules, values, stats, fitted


def _compare(x, y, raw, depth=3, reg=1.5, minimum=4, rate=.12, penalty=.0):
    sizes = x.max(axis=0).astype(np.int64)
    stack = np.full((depth + 1, x.shape[1], int(sizes.max()) + 1, 3), np.nan)
    rules, values = _arrays(depth)
    actual = raw.copy()
    stats = kernel.grow(x, sizes, y, actual, rules, values, reg, minimum, rate, penalty, stack)
    r, v, s, fitted = _reference(x, y, raw, depth, reg, minimum, rate, penalty)
    np.testing.assert_array_equal(rules, r)
    np.testing.assert_allclose(values, v, atol=2.e-13, rtol=2.e-13)
    np.testing.assert_allclose(actual, fitted, atol=2.e-13, rtol=2.e-13)
    np.testing.assert_array_equal(stats[:7], s[:7])
    assert stats[7] == pytest.approx(s[7], abs=2.e-11, rel=1.e-12)
    prediction = kernel.predict(x, 0., rules[None], values[None])
    np.testing.assert_allclose(prediction, fitted - raw, atol=2.e-13, rtol=2.e-13)
    return rules, values, stats, fitted


@pytest.mark.parametrize("depth,penalty", [(0, 0.), (4, -1.), (3, .7), (5, 0.)])
def test_random_tree_matches_recursive_row_search(depth, penalty):
    rng = np.random.default_rng(243014)
    x = rng.integers(0, [7, 4, 1, 6, 3], (224, 5), dtype=np.uint8)
    x[:, 0] = np.array([0, 2, 10, 11, 64, 210, 255], np.uint8)[x[:, 0]]
    y = (rng.random(len(x)) < .24 + .5*((x[:, 3] > 3) != (x[:, 1] > 0))).astype(float)
    raw = rng.normal(0., .83, len(x))
    rules, values, counts, _ = _compare(x, y, raw, depth, penalty=penalty)
    if depth >= 3:
        assert counts[:3].sum() >= 3
        if penalty < 0:
            assert counts[1:3].sum() == 0
        else:
            assert counts[1:3].sum() > 0
    # Unseen bin combinations and a sum of two trees with different leaf values.
    z = rng.integers(0, [256, 4, 1, 6, 3], (45, 5)).astype(np.uint8)
    actual = kernel.predict(z, -.7, np.stack((rules, rules)), np.stack((values, 2*values)))
    expected = []
    for row in z:
        k = 0
        while k < len(rules) and rules[k, 0] >= 0:
            a, u, b, v, mask = rules[k]
            address = int(row[a] > u)*2 + int(row[b] > v)
            k = 2*k + (2 if mask & (1 << address) else 1)
        expected.append(-.7 + 3*values[k])
    np.testing.assert_allclose(actual, expected, atol=1.e-13)


def _hist(x, g, h, ids, bins):
    weights = (np.ones(len(x)), g, h)
    return np.array([[np.bincount(col[ids], weights=w[ids], minlength=bins)
                      for w in weights] for col in x.T]).transpose(0, 2, 1).copy()


@pytest.mark.parametrize("right", [True, False])
def test_histograms_rows_outside_slice_and_all_cached_unions(right):
    rng = np.random.default_rng(243015)
    x = rng.integers(0, [3, 5, 11, 2], (131, 4), dtype=np.uint8)
    g, h = rng.normal(size=len(x)), rng.uniform(.03, .25, len(x))
    order, lo, hi = rng.permutation(len(x)), 5, 117
    subset = order[lo:hi]
    parent = _hist(x, g, h, subset, 11)
    hist = np.zeros_like(parent)
    kernel._add(hist, x, g, h, order, lo, hi, 1)
    np.testing.assert_allclose(hist, parent, atol=1.e-13)
    np.testing.assert_allclose(kernel._totals(hist), [g[subset].sum(), h[subset].sum()])
    rows = order.copy()
    u, v, a, b = 0 if not right else 1, 6, 0, 2
    mid = kernel._partition(x, rows, lo, hi, a, u)
    assert (x[rows[lo:mid], a] <= u).all() and (x[rows[mid:hi], a] > u).all()
    own = rows[mid:hi] if right else rows[lo:mid]
    addr = 2*(x[:, a] > u).astype(int) + (x[:, b] > v)
    for cached, code in product((0, 3, 12, 15), (1, 2, 4, 8, 6)):
        temp = rows.copy()
        child = _hist(x, g, h, own, 11)
        cut, edits = kernel._repair(hist, child, right, cached, code, u, v, a, b,
                                    x, g, h, temp, lo, hi)
        actual = ((code >> addr[subset]) & 1).astype(bool)
        assert edits == np.count_nonzero(actual != ((cached >> addr[subset]) & 1))
        np.testing.assert_array_equal(np.sort(temp[lo:cut]), np.sort(subset[~actual]))
        np.testing.assert_array_equal(np.sort(temp[cut:hi]), np.sort(subset[actual]))
        np.testing.assert_array_equal(temp[:lo], order[:lo])
        np.testing.assert_array_equal(temp[hi:], order[hi:])
        np.testing.assert_allclose(child, _hist(x, g, h, subset[actual], 11), atol=1.e-13)
        complement = hist.copy()
        kernel._subtract(complement, child)
        np.testing.assert_allclose(complement, _hist(x, g, h, subset[~actual], 11), atol=1.e-13)
    kernel._add(hist, x, g, h, order, lo, hi, -1)
    np.testing.assert_allclose(hist, 0., atol=1.e-13)


def _cells(counts):
    return np.repeat(np.array(list(product((0, 1), repeat=2)), np.uint8), counts, axis=0)


def test_xor_at_a_zero_gain_axis_with_ties_and_a_penalty():
    x = _cells([8]*4)
    y = (x[:, 0] != x[:, 1]).astype(float)
    x = np.column_stack((x, x[:, 1]))
    f = np.zeros(len(x))
    kw = dict(depth=1, reg=4.)
    r, _, counts, fitted = _compare(x, y, f, **kw)
    np.testing.assert_array_equal(r[0], [0, 0, 1, 0, 6])
    np.testing.assert_allclose(counts, [0, 0, 1, 32, 16, 16, 16, 16])
    assert np.all((2*y-1)*fitted > 0.)
    for penalty in (-1., 16., 16.-.5e-10):
        r, _, _, fitted = _compare(x, y, f, penalty=penalty, **kw)
        assert (r == -1).all() and (fitted == 0.).all()


def test_joint_beats_axis_but_loses_to_unsplit_leaf():
    x = _cells([8]*4)
    y = np.ones(32)
    sizes = np.ones(2, np.int64)
    g, h = np.full(32, .5), np.full(32, .25)
    parent = _hist(x, g, h, np.arange(32), 2)
    left = _hist(x, g, h, np.arange(16), 2)
    axis = kernel._axis(parent, sizes, 32, 16., 8., 4., 4)
    assert axis == (0, 0, 16., 16, 8., 4.)
    b, v, code, cached, gain = kernel._joint(parent, left, sizes, axis, 32, 16., 8.,
                                             4., 4, 0., False)
    # All four corners tie. Both halves of the cached axis tie or prefer zero.
    assert (b, v, code, cached) == (1, 0, 1, 0)
    corner = 4**2/6 + 12**2/10
    assert 16. < corner < 16**2/12 and gain == pytest.approx(corner - 16.)
    rules, _, counts, _ = _compare(x, y, np.zeros(32), depth=1, reg=4.)
    assert (rules == -1).all()
    np.testing.assert_array_equal(counts, [0, 0, 0, 32, 16, 0, 0, 0])


def test_no_axis_with_negligible_curvature_in_one_child():
    x = _cells([9]*4)[:, :1].copy()
    y = x[:, 0].astype(float)
    raw = np.where(y == 1., 40., 0.)
    rules, _, counts, _ = _compare(x, y, raw)
    assert (rules == -1).all() and not counts.any()


@pytest.mark.parametrize("corner", range(4))
def test_repair_cost_beats_rescanning_the_winning_gate(corner):
    x = _cells([90, 5, 5, 90])
    # Relabel both axes to move the large positive corner to any address.
    y = (x.sum(axis=1) == 0).astype(float)
    x ^= np.array(divmod(corner, 2), np.uint8)
    raw = np.zeros(len(x))
    r, _, counts, joint = _compare(x, y, raw, depth=1)
    assert r[0, 4] == 1 << corner
    assert counts[5] == 5 and counts[6] == 90
    a, _, _, axis = _compare(x, y, raw, depth=1, penalty=-1.)
    assert a[0, 4] == 12
    assert np.logaddexp(0., (1.-2*y)*joint).mean() < np.logaddexp(0., (1.-2*y)*axis).mean()
    # If the improvement just pays for the penalty, keep the axis.
    tied, _, _, _ = _compare(x, y, raw, depth=1, penalty=counts[7])
    np.testing.assert_array_equal(tied, a)


def test_empty_cells_minimum_and_clipped_leaf():
    x = _cells([18, 0, 0, 17])
    y = x[:, 0].astype(float)
    r, _, _, _ = _compare(x, y, np.zeros(len(y)))
    np.testing.assert_array_equal(r[0], [0, 0, 0, 0, 12])
    r, _, _, _ = _compare(x, y, np.zeros(len(y)), minimum=18)
    assert (r == -1).all()
    for sign in (-1, 1):
        constant = np.zeros_like(x)
        y = np.full(len(x), float(sign > 0))
        r, v, counts, _ = _compare(constant, y, np.full(len(y), -30.*sign), reg=.4)
        assert (r == -1).all() and v[0] == pytest.approx(.6*sign) and not counts.any()


def test_advance_stable_log_loss_and_in_place_update():
    y = np.array([0., 0., 1., 1.]*2)
    raw = np.array([-1000., 1000., -1000., 1000., -.2, .8, -.3, 0.])
    step = np.linspace(-1., 1., len(y))
    z = raw + step
    loss = kernel.advance(raw, step, y)
    np.testing.assert_array_equal(z, raw)
    assert loss == pytest.approx(np.logaddexp(0., (1.-2*y)*z).mean())
