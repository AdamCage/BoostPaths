"""Numerical, analytic and independent KKT checks of the affine certificates."""
from decimal import Decimal, localcontext

import numpy as np
import pytest
from scipy.optimize import root
from scipy.special import expit

from boostpaths.capped_paths.certificate import boundary, first_boundary
from boostpaths.capped_paths.model import solve


def _data(k, seed=246):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(121, k))
    x[:, 0] = 1.
    raw = -.65 + x[:, 1]
    y = (rng.random(len(x)) < expit(raw + .2*x[:, -1])).astype(int)
    return raw, y, x


def _kkt(data, offset=None, normal=None):
    """Independent root finder for the unscaled primal-dual equations."""
    raw, y, x = data
    k = x.shape[1]
    precision = np.array([16., 16., 64., 64.])[:k]

    def residual(z):
        b = z[:k]
        grad = x.T @ (expit(raw + x @ b) - y) + precision*b
        if normal is None:
            return grad
        return np.r_[grad + z[-1]*normal, offset + normal @ b]

    sol = root(residual, np.zeros(k + int(normal is not None)), tol=1.e-11)
    assert np.linalg.norm(residual(sol.x)) <= 1.e-8
    if normal is not None:
        assert sol.x[-1] > 0.
    theta = sol.x[:k]
    logits = raw + x @ theta
    obj = np.sum(np.logaddexp(logits, 0.) - y*logits) + .5*precision @ theta**2
    return theta, obj


@pytest.mark.parametrize("factor", [1., 1.e-260, 1.e260])
def test_closed_form_ridge_and_rescaling(factor):
    args = np.arange(6.), np.arange(6) % 2, np.zeros((6, 4))
    normal = np.array([1., -2., 4., -8.])
    inv = normal / [16., 16., 64., 64.]
    exact = .5*1.25**2/(inv @ normal)
    result = boundary(*args, factor*1.25, factor*normal)
    assert result.lower <= exact <= result.upper
    assert result.upper-result.lower < 1.e-12
    assert result.solved == 1 and result.index == 0
    np.testing.assert_array_equal(result.optimum, 0.)
    np.testing.assert_allclose(result.witness, -1.25*inv/(inv @ normal), atol=1.e-14)
    assert factor*1.25+(factor*normal) @ result.witness <= 0.


@pytest.mark.parametrize("distance", [1.e-8, .02, 1.5, 80.])
def test_balanced_logistic_slice_including_tiny_cost(distance):
    # The free optimum is zero. At failure the intercept is -distance.
    n = 128
    x = np.column_stack((np.ones(n), np.zeros(n)))
    result = boundary(np.zeros(n), np.arange(n) % 2, x, distance, [1., 0.])
    with localcontext() as ctx:
        ctx.prec = 70
        t = Decimal.from_float(distance)
        exact = n*(((t/2).exp()+(-t/2).exp())/2).ln() + 8*t*t
        assert Decimal.from_float(result.lower) <= exact <= Decimal.from_float(result.upper)
    assert 0. < result.lower <= result.upper
    assert result.upper-result.lower < max(1.e-18, 1.e-10*result.upper)


@pytest.mark.parametrize("k", [2, 4])
@pytest.mark.parametrize("seed", [4, 17, 246])
def test_free_and_constrained_against_original_coordinates(k, seed):
    data = _data(k, seed)
    theta, base = _kkt(data)
    np.testing.assert_allclose(theta, solve(*data)[0], rtol=0., atol=3.e-8)
    normal = np.random.default_rng(seed).normal(size=k)
    for d in (.02, .7, 2.):
        offset = d-normal @ theta
        point, value = _kkt(data, offset, normal)
        out = boundary(*data, offset, normal)
        assert out.lower-1.e-11 <= value-base <= out.upper+1.e-11
        assert out.upper-out.lower < 1.e-9*(1.+value-base)
        np.testing.assert_allclose(out.witness, point, atol=1.e-10, rtol=0.)
        np.testing.assert_allclose(out.optimum, theta, atol=1.e-10, rtol=0.)
        assert -1.e-11 <= offset+normal @ out.witness <= 0.
        bad = boundary(*data, -offset, -normal)
        assert bad.lower == bad.upper == bad.solved == 0
        np.testing.assert_array_equal(bad.witness, bad.optimum)


def test_strict_tie_positive_constants_and_batch_index():
    x = np.zeros((12, 2))
    data = np.zeros(len(x)), np.arange(len(x)) % 2, x
    unreachable = first_boundary(*data, [.1, 2.], np.zeros((2, 2)))
    assert unreachable.lower == unreachable.upper == np.inf
    assert unreachable.witness is unreachable.index is None and unreachable.solved == 0
    tied = boundary(*data, 0., [0., -1.])
    assert tied.lower == tied.upper == tied.solved == 0
    for constant in [0., -1.]:
        failure = first_boundary(*data, [3., constant], [[1., 1.], [0., 0.]])
        assert failure.index == 1 and failure.lower == failure.upper == failure.solved == 0
    equal = first_boundary(*data, [1., 1., 1.], [[0., 0.], [1., 0.], [1., 0.]])
    assert equal.index == 1 and equal.lower <= 8. <= equal.upper


def test_local_screen_rejects_many_nearby_but_expensive_boundaries():
    # The cheapest change is in the second coordinate despite a larger margin.
    n = 4096
    x = np.column_stack((np.ones(n), np.zeros(n)))
    offset = np.r_[.01, np.linspace(.015, .07, 200), .022]
    normal = np.tile([1., 0.], (len(offset), 1))
    normal[-1] = [0., 1.]
    out = first_boundary(np.zeros(n), np.arange(n) % 2, x, offset, normal)
    assert out.index == len(offset)-1 and out.solved == 2
    assert out.lower <= 8.*.022**2 <= out.upper
    np.testing.assert_allclose(out.witness, [0., -.022], atol=1.e-13)


def test_margin_sensitivity_and_global_curvature_comparison():
    raw, y, x = data = _data(4, 111)
    theta, _ = _kkt(data)
    precision = np.array([16., 16., 64., 64.])
    normal = np.sqrt(precision) * np.array([.5, -.5, .5, .5])
    distance, step = 1.7, .001

    def excess(d):
        out = boundary(*data, d-normal @ theta, normal)
        return (out.lower + out.upper)/2.

    left, center, right = map(excess, (distance-step, distance, distance+step))
    point, _ = _kkt(data, distance-normal @ theta, normal)
    p = expit(raw + x @ point)
    gradient = x.T @ (p-y) + precision*point
    curvature = x.T @ ((p*(1.-p))[:, None]*x) + np.diag(precision)
    upper = np.diag(precision) + .25*x.T @ x
    multiplier = -(normal @ gradient)/(normal @ normal)
    second = 1./(normal @ np.linalg.solve(curvature, normal))
    assert (right-left)/(2.*step) == pytest.approx(multiplier, abs=1.e-7)
    assert (right+left-2.*center)/step**2 == pytest.approx(second, abs=1.e-6)
    assert distance**2/2 < center < distance**2/(2.*normal @ np.linalg.solve(upper, normal))


def test_signed_top_three_compared_with_every_halfspace():
    data = _data(4)
    theta, base = _kkt(data)
    parts = np.random.default_rng(82).normal(size=(11, 3))
    original = parts.sum(1)
    slopes = np.column_stack((np.zeros(len(parts)), original, parts[:, 1:]))
    phi = original + slopes @ theta
    order = np.argsort(-np.abs(phi))
    rows = [(np.sign(phi[i])*original[i] - sign*original[j],
             np.sign(phi[i])*slopes[i] - sign*slopes[j])
            for i in order[:3] for j in order[3:] for sign in (-1, 1)]
    offset = np.array([row[0] for row in rows])
    normal = np.stack([row[1] for row in rows])
    expected = [_kkt(data, a, b)[1]-base for a, b in rows]
    result = first_boundary(*data, offset, normal)
    assert result.index == int(np.argmin(expected))
    assert 1 <= result.solved < len(rows)
    assert result.lower-1.e-11 <= min(expected) <= result.upper+1.e-11
    i = result.index
    assert offset[i] + normal[i] @ result.witness <= 0.
    single = boundary(*data, *rows[i])
    np.testing.assert_allclose(single.witness, result.witness, atol=1.e-12)
    assert single.upper == pytest.approx(result.upper, abs=1.e-12)


def test_saturated_logits_and_collinearity():
    raw = np.tile([-1000., 1000.], 32)
    y = np.arange(len(raw)) % 2
    x = np.ones((len(raw), 4))
    result = boundary(raw, y, x, .5, [0., 0., 1., -1.])
    assert result.lower <= 4. <= result.upper
    np.testing.assert_allclose(result.witness, [0., 0., -.25, .25], atol=1.e-13)


@pytest.mark.parametrize("change", [
    {0: [np.nan]*121}, {1: np.full(121, .5)}, {1: np.zeros(120)},
    {2: np.zeros((121, 3))}, {2: np.full((121, 4), np.inf)},
    {3: []}, {3: [0., 1.]}, {3: 0.}, {3: [np.inf]}, {4: [1., 2., 3., 4.]},
    {4: [[0., 0., np.nan, 0.]]}, {4: [[1., 2.]]},
])
def test_invalid_problems(change):
    args = [*_data(4), [.4], [[1., 0., -.5, .2]]]
    for j, value in change.items():
        args[j] = value
    with pytest.raises(ValueError):
        first_boundary(*args)
