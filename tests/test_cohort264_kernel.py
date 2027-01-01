"""Independent row-wise checks for the unit-adjusted Newton sweep."""
import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import expit

from boostpaths.cohort_paths import kernel


def _scratch(n, units, bins):
    # Stale buffers must not leak a previous parent's observations into this one.
    return (np.full(bins, -9, np.int64), np.full(n, -9, np.int64),
            np.full(units, np.nan), np.full(units, np.nan))


def _direct(right, gradient, h, w, unit, factor):
    """Direct weighted projection, without histograms or a prefix recurrence."""
    q = np.average(right, weights=w*h)
    a = right - q
    v = (w*h) @ (a*a)
    load = w*np.sqrt(h)*a
    variance = sum(load[unit == u].sum()**2 for u in np.unique(unit))
    local = v / max(v, variance)
    alpha = local if factor < 0 else factor
    return q, v, alpha, alpha * (a @ (w*gradient))


def _profile(terms, energy, tau, kappa):
    """Profile by projecting the parent score vector orthogonally."""
    z, v, d = np.asarray(terms).T
    axis = np.sqrt(d / d.sum())
    score = z / np.sqrt(d)
    proj = np.eye(len(d)) - np.outer(axis, axis)
    noise = np.trace(proj @ np.diag(v/d) @ proj)
    contrast = max(0., np.linalg.norm(proj @ score) - kappa*np.sqrt(noise))
    gain = (axis @ score)**2 + contrast**2
    q = np.sqrt(gain)
    if not q:
        return 0., 0., 1.
    r = brentq(lambda t: t + tau*t/np.sqrt(energy + t*t) - q, 0., q, xtol=1.e-14)
    value = 2.*q*r - r*r - 2.*tau*(np.sqrt(energy + r*r) - np.sqrt(energy))
    return gain, value, r/q


def _sweep(x, sizes, parents, unit, weight, h, gradient, fields, mask, factor, reg=1.3, minimum=3):
    bins = int(sizes.max()) + 1
    scratch = _scratch(len(x), int(unit.max()) + 1, bins)
    rows = np.concatenate(parents)
    actual = np.zeros((len(sizes), bins, 5))
    lo = 0
    for sub in parents:
        hist = np.zeros((len(sizes), bins, 3))
        for i in sub:
            hist[np.arange(len(sizes)), x[i]] += (1., weight[i]*gradient[i], weight[i]*h[i])
        hi = lo + len(sub)
        kernel.accumulate(hist, sizes, x, rows, lo, hi, weight[sub] @ gradient[sub],
                          weight[sub] @ h[sub], reg, minimum, actual, unit, weight*np.sqrt(h),
                          scratch, factor, mask, fields)
        lo = hi
    return actual


@pytest.mark.parametrize("factor", [-1., 1., 1./5.])
def test_all_thresholds_against_direct_parent_scores(factor):
    rng = np.random.default_rng(26401)
    # A subject can straddle thresholds and contribute in several distinct parents.
    unit = np.repeat(np.arange(32), np.tile([2, 4, 6, 8], 8))
    n = len(unit)
    w = n/(32.*np.bincount(unit)[unit])
    sizes = np.array([6, 5, 0, 3, 5, 2], np.int32)
    fields = np.array([0, 0, 1, 2, 3, 4], np.int64)
    mask = np.array([True, True, False, True, True])
    x = rng.integers(sizes+1, size=(n, len(sizes))).astype(np.uint8)
    x[:, 0] = unit % 7
    x[x[:, 1] == 3, 1] = 2
    parents = np.split(rng.permutation(n), [2, 25, 82, 124])
    x[parents[2], 4] = 2
    x[parents[3], 0] = 0
    gradient = rng.normal(size=n)
    h = rng.uniform(.002, .26, n)
    hist = _sweep(x, sizes, parents, unit, w, h, gradient, fields, mask, factor)
    energy = np.linspace(.1, 3., 5)
    tau, kappa = .26, .45
    expected = np.zeros_like(hist)
    best = (-1, -1, 0., 0., 1.)
    for j in np.flatnonzero(mask[fields]):
        for t in range(sizes[j]):
            terms = []
            for sub in parents:
                right = x[sub, j] > t
                if min(right.sum(), (~right).sum()) < 3:
                    continue
                q, v, alpha, z = _direct(right, gradient[sub], h[sub], w[sub], unit[sub], factor)
                order = np.r_[sub[~right], sub[right]]
                ordered = np.r_[np.zeros(2, np.int64), order, 0]
                chosen = kernel.chosen(ordered, 2, 2+int((~right).sum()), 2+len(sub), q,
                                       unit, w*np.sqrt(h), np.full(32, np.nan), v, factor)
                assert chosen == pytest.approx(alpha, abs=1.e-12)
                d = 1.3 + alpha*v
                terms.append((z, alpha*v, d))
                expected[j, t] += [z*z/d, z, d, alpha*v, alpha*v/d]
            if terms:
                gain, value, scale = _profile(terms, energy[fields[j]], tau, kappa)
                if value > best[3]:
                    best = (j, t, gain, value, scale)
    np.testing.assert_allclose(hist, expected, rtol=2.e-12, atol=1.e-12)
    assert not hist[2:4].any() and hist[1, 2].any()
    np.testing.assert_array_equal(hist[1, 2], hist[1, 3])
    answer = kernel.select(hist, sizes, fields, energy, tau, mask, kappa)
    assert answer[:2] == best[:2]
    np.testing.assert_allclose(answer[2:], best[2:], rtol=1.e-11)
    # Rename subjects, then change both parent order and traversal order.
    again = _sweep(x, sizes, [rng.permutation(s) for s in reversed(parents)],
                   rng.permutation(32)[unit], w, h, gradient, fields, mask, factor)
    np.testing.assert_allclose(hist, again, rtol=2.e-12, atol=1.e-12)


def test_replication_at_fixed_threshold_and_sharp_information_bounds():
    n = 12
    gradient = np.linspace(-1., .6, n)
    h = np.linspace(.02, .25, n)
    right = (np.arange(n) % 3 == 0).astype(np.uint8)
    reference = None
    for repeat in (1, 2, 4, 10):
        u = np.repeat(np.arange(n), repeat)
        w = np.ones(len(u))
        x = right[u, None]
        args = (x, np.ones(1, np.int32), [np.arange(len(u))], u, w, h[u], gradient[u],
                np.array([0]), np.array([True]))
        local = _sweep(*args, -1.)[0, 0]
        if repeat == 1:
            reference = local
        # If every copy is identical the exact variance grows quadratically.
        np.testing.assert_allclose(local, reference, rtol=1.e-12)
        np.testing.assert_allclose(_sweep(*args, 1./repeat)[0, 0], local, rtol=1.e-12)
        plain = _sweep(*args, 1.)[0, 0]
        np.testing.assert_allclose(plain[[1, 3]], repeat*reference[[1, 3]], rtol=1.e-12)
        if repeat > 1:
            # With half of each subject on either side all centered loads cancel.
            x[:, 0] = np.arange(len(u)) % 2
            np.testing.assert_allclose(_sweep(*args, -1.), _sweep(*args, 1.), atol=1.e-12)
            rng = np.random.default_rng(repeat)
            for _ in range(10):
                x[:, 0] = rng.permutation(x[:, 0])
                alpha = _sweep(*args, -1.)[0, 0, 3]/_sweep(*args, 1.)[0, 0, 3]
                assert 1./repeat - 1.e-12 <= alpha <= 1.+1.e-12


def test_weighted_newton_step_and_stopping_loss():
    rng = np.random.default_rng(26402)
    unit = np.repeat(np.arange(10), np.arange(2, 12))
    n = len(unit)
    w = n/(10.*np.bincount(unit)[unit])
    y = (unit % 3 == 0).astype(float)
    x = (unit % 3 == 0).astype(np.uint8)[:, None]
    x[::9, 0] ^= 1
    raw = rng.normal(size=n)
    initial = raw.copy()
    rate, prior, ridge, stabilization = .13, -.81, 1.7, .04
    rules = np.full((1, 5), -1, np.int32)
    values = np.zeros(3)
    workspace = (np.empty((1, 2, 3)), np.empty((1, 2, 5)),
                 np.empty((2, 1, 4), np.int64), np.empty((1, 2)))
    trace = np.zeros((1, 19))
    kernel.grow(x, np.ones(1, np.int32), y, raw, rules, values, ridge, 3, rate, prior,
                stabilization, np.array([0]), np.zeros(1), 0., np.ones((1, 1), bool),
                workspace, trace, 0., False, unit, w, -1., _scratch(n, 10, 2))
    p = expit(initial)
    h = p*(1.-p) + stabilization
    gradient = y-p-stabilization*(initial-prior)
    q, v, alpha, z = _direct(x[:, 0], gradient, h, w, unit, -1.)
    assert 0. < alpha < 1.
    root = rate*(w @ gradient)/(w @ h + ridge)
    jump = rate*z/(ridge+alpha*v)
    np.testing.assert_allclose(values, [root, root-q*jump, root+(1.-q)*jump], atol=1.e-12)
    np.testing.assert_allclose(raw, initial + values[1+x[:, 0]], atol=1.e-12)
    np.testing.assert_allclose(trace[0, 14:], [alpha, alpha, 1., v, alpha*v], atol=1.e-12)
    update = np.linspace(-1000., 1000., n)
    expected = raw + update
    loss = kernel.advance(raw, update, y, w)
    np.testing.assert_array_equal(raw, expected)
    assert loss == pytest.approx(np.average(np.logaddexp(0., (1.-2.*y)*expected), weights=w))
