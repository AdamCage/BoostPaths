"""Independent convex-program checks for penalized path logit mixtures."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from scipy.optimize import brentq, minimize
from scipy.special import expit, rel_entr

from boostpaths.scale_paths.weights import mix


def _base(prior):
    return .95 * prior / np.sum(prior) + .05 / len(prior)


def _loss(z, y, w):
    return np.logaddexp(0., (1. - 2.*y) * (z @ w)).sum()


@pytest.mark.parametrize("d,strength", [(2, .5), (3, 10.), (6, 4.), (9, 100.)])
def test_scipy_simplex_solution_and_kkt(d, strength):
    rng = np.random.default_rng(211 + d)
    z = rng.normal(0., .7, (175, d))
    y = (rng.random(len(z)) < expit(z.mean(axis=1))).astype(float)
    prior = rng.random(d)
    prior[0] = 0.
    base = _base(prior)

    def value(w):
        return _loss(z, y, w) + strength * rel_entr(w, base).sum()

    def grad(w):
        return z.T @ (expit(z @ w) - y) + strength * (1. + np.log(w / base))

    norm = 8 * len(y)
    expected = minimize(lambda v: value(v)/norm, base, jac=lambda v: grad(v)/norm, method="SLSQP",
                        bounds=[(1.e-14, 1.)] * d,
                        constraints={"type": "eq", "fun": lambda w: w.sum()-1.,
                                     "jac": lambda w: np.ones(d)},
                        options={"ftol": 1.e-14, "maxiter": 300})
    assert expected.success
    got = mix(z, y, prior, strength)
    assert got.shape == (d,) and got.dtype == np.float64 and np.min(got) > 0.
    assert got.sum() == pytest.approx(1., abs=5.e-16)
    assert np.ptp(grad(got)) < 1.e-7
    assert value(got) <= value(expected.x) + 1.e-11
    np.testing.assert_allclose(got, expected.x, atol=1.e-6, rtol=1.e-6)
    assert _loss(z, y, got) <= _loss(z, y, base) + 1.e-11
    assert _loss(z, y, got) <= _loss(z, y, prior / prior.sum()) + strength*np.log(1/.95) + 1.e-11


@pytest.mark.parametrize("size", [1., 25., 1000., 1.e5])
def test_saturated_logits_against_independent_scalar_root(size):
    z = np.tile([size, -size], (128, 1))
    y = np.ones(128)
    old = np.array([0., 1.])
    base = _base(old)

    def derivative(w):
        slope = -len(y)*2*size*expit((1.-2*w)*size)
        return slope + 4.*np.log(w*base[1] / ((1.-w)*base[0]))

    oracle = brentq(derivative, 1.e-14, 1.-1.e-14, xtol=1.e-14)
    got = mix(z, y, old)
    np.testing.assert_allclose(got, [oracle, 1.-oracle], atol=1.e-11, rtol=0.)


def test_underflow_and_dominated_arms():
    z = np.tile([-1000., 0., -2000.], (100, 1))
    w = mix(z, np.ones(100), [1., 0., 0.])
    assert np.isfinite(w).all() and np.min(w) >= 0.
    np.testing.assert_allclose(w, [0., 1., 0.], atol=1.e-14)


def test_identical_and_repeated_columns_take_prior_proportions():
    prior = np.array([.6, 0., .4, 0.])
    y = np.arange(301) % 2
    z = np.tile(np.linspace(-4., 4., len(y))[:, None], (1, 4))
    np.testing.assert_allclose(mix(z, y, prior), _base(prior), atol=1.e-15)
    z[:, 2:] *= -.1
    w = mix(z, y, prior)
    ratio = w / _base(prior)
    np.testing.assert_allclose(ratio[[0, 2]], ratio[[1, 3]], atol=1.e-13)
    np.testing.assert_array_equal(mix(z[:, :1], y, [7.]), [1.])


def test_complementary_paths_can_beat_all_individual_losses():
    # Opposite constant offsets cancel. Individual losses coincide.
    z = np.tile([3., -3.], (200, 1))
    y = np.arange(len(z)) % 2
    w = mix(z, y, [.99, .01])
    assert abs(w[0] - .5) < .02
    assert _loss(z, y, w) < min(_loss(z, y, e) for e in np.eye(2))


def test_permutation_label_reversal_scaling_and_no_input_mutation():
    rng = np.random.default_rng(211011)
    z = np.asfortranarray(rng.normal(size=(5000, 6)))
    y = rng.integers(2, size=len(z))
    p = np.array([.6, 0., .3, 0., 0., .1])
    for a in (z, y, p):
        a.setflags(write=False)
    idx = np.array([1, 5, 0, 4, 2, 3])
    w = mix(z, y, p)
    np.testing.assert_allclose(mix(z[:, idx], y, p[idx])[np.argsort(idx)], w, atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(mix(-z, 1-y, p), w, atol=1.e-13)
    twice = mix(np.vstack([z, z]), np.r_[y, y], p*1.e100, 8.)
    np.testing.assert_allclose(twice, w, atol=1.e-11, rtol=0.)
    # Concurrent callers use their own inputs, workspace and convergence state.
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda t: mix(z, y, p, t), (4., 40., 4., 40.)))
    np.testing.assert_array_equal(results[0], w)
    np.testing.assert_array_equal(results[2], w)
    np.testing.assert_array_equal(results[1], results[3])
    assert not np.array_equal(results[1], w)


def test_invalid_values_shapes_and_strength():
    args = [[[1., 0.], [2., .1]], [1, 0], [.2, .8], 4.]
    for col, values in enumerate(([[], [1., 2.], [[1.], [np.nan]], [[], []]],
                                  [[0], [1, 2], [1, np.inf], [[0], [1]]],
                                  [[1.], [1., -1.], [0., 0.], [.1, np.nan], [[1.], [1.]]],
                                  [0., -1., True, np.inf, np.nan, "4"])):
        for bad in values:
            attempt = args.copy()
            attempt[col] = bad
            with pytest.raises(ValueError):
                mix(*attempt)
