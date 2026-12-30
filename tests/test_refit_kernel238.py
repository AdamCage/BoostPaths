"""Independent Bernoulli losses, projected residuals and leafwise exact minima."""

from itertools import product
from math import fsum, log1p

import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scipy.special import expit

from boostpaths.refit_paths.kernel import refine


def _leaf(f, y, h, rate, iterations, adaptive, ridge):
    sign = 1. - 2. * y

    def loss(z):
        return fsum(np.logaddexp(0., sign * (f + z)))

    def objective(z):
        return loss(z) + .5 * ridge * (z-h)**2

    def derivatives(z):
        eta = f + z
        score = fsum(sign * expit(sign * eta)) + ridge * (z-h)
        info = fsum(expit(eta) * expit(-eta))
        return score, info

    z = h
    for _ in range(iterations):
        score, info = derivatives(z)
        trial = z - np.sign(score) * log1p(abs(score) / (ridge + info))
        trial = float(np.clip(trial, -4., 4.))
        assert objective(trial) <= objective(z) + 2.e-10
        z = trial
    score, info = derivatives(z)
    if z == -4.:
        score = min(0., score)
    if z == 4.:
        score = max(0., score)
    certificate = score**2 / (2. * ridge)
    drop = objective(h) - objective(z)
    mix = expit(drop - .5 * log1p(info / ridge)) if adaptive else 1.
    initial = rate * h
    proposed = rate * (h + mix * (z-h))
    accepted = loss(proposed) < loss(initial) - 1.e-12
    applied = proposed if accepted else initial
    stats = np.array([1., float(accepted), mix, drop, loss(initial)-loss(applied), certificate])
    return applied, stats, z, objective


def _verify(ids, f, y, raw, rate, iterations, adaptive, ridge=4.):
    inputs = (ids, f, y, raw)
    old = [v.copy() for v in inputs]
    actual, stats = refine(*inputs, rate, iterations, adaptive, ridge)
    for original, value in zip(old, inputs, strict=True):
        np.testing.assert_array_equal(original, value)
    expected, total = rate * raw, np.zeros(6)
    for j in np.unique(ids):
        region = ids == j
        expected[j], counters, _, _ = _leaf(f[region], y[region], raw[j], rate,
                                             iterations, adaptive, ridge)
        total += counters
        def loss(z):
            return fsum(np.logaddexp(0., (1.-2.*y[region]) * (f[region] + z)))

        assert loss(actual[j]) <= loss(rate * raw[j]) + 1.e-11
    assert np.isfinite(actual).all() and np.isfinite(stats).all()
    assert np.max(np.abs(actual)) <= 4. * rate + 1.e-14
    np.testing.assert_allclose(actual, expected, atol=2.e-12, rtol=2.e-12)
    np.testing.assert_allclose(stats, total, atol=2.e-10, rtol=2.e-11)
    assert 0. <= stats[1] <= stats[0] and 0. <= stats[2] <= stats[0]
    assert stats[3] >= -2.e-10 and stats[4] >= 0. and stats[5] >= 0.
    return actual, stats


@pytest.mark.parametrize("iterations,adaptive", product((1, 3), (False, True)))
@pytest.mark.parametrize("rate,ridge", [(.16, 4.), (1., .73), (.43, 13.)])
def test_nonuniform_histograms_skipped_leaves_and_sign_symmetry(iterations, adaptive, rate, ridge):
    rng = np.random.default_rng(238011)
    ids = rng.permutation(np.repeat(np.arange(9), [0, 1, 8, 24, 0, 41, 12, 73, 0]))
    f = rng.normal(0., 3., len(ids))
    y = rng.integers(2, size=len(ids)).astype(float)
    raw = np.array([3., 1.2, -3.4, .45, -1.5, 4., -4., .1, -3.75])
    args = rate, iterations, adaptive, ridge
    value, stats = _verify(ids, f, y, raw, *args)
    assert stats[0] == 6
    np.testing.assert_array_equal(value[[0, 4, 8]], rate * raw[[0, 4, 8]])
    flipped, stats2 = _verify(ids, -f, 1.-y, -raw, *args)
    np.testing.assert_allclose(flipped, -value, atol=2.e-12, rtol=0.)
    np.testing.assert_allclose(stats2, stats, atol=2.e-10, rtol=2.e-11)


@pytest.mark.parametrize("adaptive", [False, True])
def test_rate_reverses_improvement_and_rolls_back_only_one_leaf(adaptive):
    # Both leaves have unpenalized optimum log(3). At unit rate moving
    # down from 2 improves the loss. At rate .16 even the old .32 is too low.
    ids = np.repeat(np.arange(2), 32)
    f, y = np.zeros(64), np.tile([0., 1., 1., 1.], 16)
    raw = np.array([2., 0.])
    full, unscaled = _verify(ids, f, y, raw, 1., 3, adaptive)
    small, scaled = _verify(ids, f, y, raw, .16, 3, adaptive)
    assert unscaled[1] == 2 and scaled[1] == 1
    assert np.log(3.) < full[0] < raw[0] and small[0] == .16 * raw[0]
    assert small[1] == pytest.approx(.16 * full[1]) and small[1] > 0.
    np.testing.assert_array_equal(unscaled[[2, 3, 5]], scaled[[2, 3, 5]])
    # A rejected refinement still contributes to the pre-mixing diagnostics.
    _, single = _verify(ids[:32], f[:32], y[:32], raw[:1], .16, 3, adaptive)
    assert single[3] > 0. and single[4] == 0. and single[1] == 0.


@pytest.mark.parametrize("iterations,adaptive", product((1, 3), (False, True)))
def test_saturation_clipping_and_active_bound_certificate(iterations, adaptive):
    ids = np.repeat(np.arange(4), 256)
    f = np.repeat([-1000., 1000., -1000., 1000.], 256)
    y = np.repeat([1., 0., 0., 1.], 256)
    raw = np.array([.5, -.5, -2., 2.])
    values, stats = _verify(ids, f, y, raw, .16, iterations, adaptive)
    np.testing.assert_array_equal(values, .16 * np.array([4., -4., -2., 2.]))
    # At both active bounds the unconstrained derivative is large. Its
    # feasible descent component is zero, as on the two saturated correct leaves.
    assert stats[1] == 2 and stats[5] == 0.
    assert stats[2] == (3. if adaptive else 4.)


@pytest.mark.parametrize("adaptive", [False, True])
def test_stationary_and_subtolerance_updates(adaptive):
    # A symmetric leaf is exactly stationary. Its adaptive coefficient retains
    # the curvature penalty even though no change is accepted.
    ids = np.zeros(16, np.int64)
    y, raw = np.tile([1., 0.], 8), np.array([0.])
    value, stats = refine(ids, np.zeros(16), y, raw, .16, 3, adaptive)
    weight = 1. / (1. + np.sqrt(2.)) if adaptive else 1.
    np.testing.assert_allclose(stats, [1., 0., weight, 0., 0., 0.], atol=1.e-15)
    np.testing.assert_array_equal(value, raw)
    value, stats = _verify(ids, np.zeros(16), np.ones(16), raw, 1.e-15, 1, adaptive)
    assert value[0] == stats[1] == stats[4] == 0. and stats[3] > 0.


def test_empty_histogram():
    ids = np.empty(0, np.int64)
    values, stats = _verify(ids, np.empty(0), np.empty(0), np.array([1.5, -2.]), .25, 3, True)
    np.testing.assert_array_equal(values, [.375, -.5])
    np.testing.assert_array_equal(stats, np.zeros(6))


@pytest.mark.parametrize("ridge", [.25, 4., 20.])
def test_projected_certificate_bounds_scipy_optimum_before_mixing(ridge):
    rng = np.random.default_rng(238021)
    for i, h in enumerate((-4., -2.3, -.1, .2, 1.8, 4.)):
        f = rng.normal(0., 2.1, size=48)
        y = rng.integers(2, size=len(f)).astype(float)
        if i == 2:
            y[:] = 1.
        ids = np.zeros(len(f), np.int64)
        raw = np.array([h])
        before = None
        for iterations in (1, 3):
            _, stats = _verify(ids, f, y, raw, .16, iterations, True, ridge)
            _, _, z, objective = _leaf(f, y, h, .16, iterations, True, ridge)
            # At unit rate and without mixing, a nontrivial F decrease also
            # decreases L. Recover the actual pre-mix iterate from the kernel.
            unscaled, plain = refine(ids, f, y, raw, 1., iterations, False, ridge)
            assert unscaled[0] == pytest.approx(z, abs=1.e-12, rel=0.)
            np.testing.assert_array_equal(plain[[3, 5]], stats[[3, 5]])
            fit = minimize_scalar(objective, bounds=(-4., 4.), method="bounded",
                                  options={"xatol": 1.e-13})
            assert fit.success
            optimum = min(fit.fun, objective(-4.), objective(4.))
            gap = objective(unscaled[0]) - optimum
            assert -1.e-11 <= gap <= stats[5] + 1.e-11
            assert stats[3] + gap == pytest.approx(objective(h)-optimum, abs=1.e-11)
            if before is not None:
                assert stats[3] >= before - 1.e-11
            before = stats[3]
