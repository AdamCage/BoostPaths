"""Numerical cross-checks independent of the production weighting code."""
from itertools import product

import numpy as np
import pytest
from scipy.special import expit, softmax

from research.paired242.asymptotic import design, finite, limits, verify


@pytest.mark.parametrize("p", [2, 3])
@pytest.mark.parametrize("k", [1, 2, 4, 5])
def test_ordered_strings_without_collapsing_multiplicities(p, k):
    case = design(p)
    sequences = np.array(list(product(range(p), repeat=k)))
    raw = case.logits[:, sequences].mean(axis=-1)
    loss = (np.logaddexp(0., raw)-case.labels[:, None]*raw).mean(axis=0)
    lo, hi = 0., np.log(p)/case.slack
    for _ in range(60):
        mid = (lo+hi)/2
        if softmax(-k*mid*loss) @ loss > case.ceiling:
            lo = mid
        else:
            hi = mid
    q = softmax(-k*hi*loss)
    marginal = np.bincount(sequences[:, 0], weights=q, minlength=p)
    fit = finite(case, k)
    np.testing.assert_allclose(fit.weights, marginal, rtol=0., atol=2e-13)
    assert fit.rate == pytest.approx(-q @ np.log(q)/k, abs=2e-13)
    assert fit.multiplier == pytest.approx(hi, abs=2e-12)
    assert fit.expected_loss == pytest.approx(case.ceiling, abs=2e-13)


@pytest.mark.parametrize("p", [2, 3])
def test_first_order_shift_by_differentiating_the_log_determinant(p):
    case = design(p)
    w, t, z = case.weights, case.multiplier, case.logits
    ref = limits(case)

    def hessian(x):
        prob = expit(z @ x)
        return z.T @ np.diag(prob*(1.-prob)) @ z/len(z)

    def free_energy(x, tilt):
        covariance = np.diag(x)-np.outer(x, x)
        return -.5*np.log(np.linalg.det(np.eye(p)+tilt*covariance @ hessian(x)))

    # Independent bordered KKT system with numerical derivatives in simplex directions.
    h = 1.e-5
    basis = np.eye(p)[:-1]-np.eye(p)[-1]
    correction = [(free_energy(w+h*d, t)-free_energy(w-h*d, t))/(2*h) for d in basis]
    correction.append((free_energy(w, t+h)-free_energy(w, t-h))/(2*h))
    gradient = z.T @ (expit(z @ w)-case.labels)/len(z)
    matrix = np.zeros((p, p))
    matrix[:-1, :-1] = basis @ (np.diag(1./w)+t*hessian(w)) @ basis.T
    matrix[:-1, -1] = matrix[-1, :-1] = basis @ gradient
    shift = np.linalg.solve(matrix, correction)
    np.testing.assert_allclose(ref.weight_shift, basis.T @ shift[:-1], atol=2e-9, rtol=0.)
    assert ref.multiplier_shift == pytest.approx(shift[-1], abs=2e-9)
    assert ref.gap == pytest.approx(-free_energy(w, t), abs=1e-14)
    assert abs(ref.weight_shift.sum()) < 1e-14
    assert case.slack > 0.
    assert case.loss(w) == pytest.approx(case.ceiling, abs=1e-14)
    np.testing.assert_allclose(w, softmax(-t*gradient), atol=1e-14, rtol=0.)


def test_scaled_endpoint_limits_and_jensen_envelope():
    rows = verify()
    for p in (2, 3):
        subset = {r["k"]: r for r in rows if r["p"] == p}
        assert set(subset) == {2**i for i in range(10)}
        case = design(p)
        bound = np.log(p)/case.slack * np.linalg.norm(case.logits, 2)**2/(8*len(case.labels))
        for r in subset.values():
            assert r["jensen_bound"] == pytest.approx(bound, abs=1e-13)
            assert 0. < r["scaled_gap"] < bound
        before, end = subset[256], subset[512]
        for key in ["gap", "lambda", *[f"w{i+1}" for i in range(p)]]:
            err = abs(end["scaled_"+key]-end[key+"_limit"])
            prior = abs(before["scaled_"+key]-before[key+"_limit"])
            assert err < .53*prior
            assert err < (.0011 if key == "lambda" else .00008)
        if p == 3:
            assert abs(end["tangent_limit"]) > .05
            assert abs(end["tangent_limit"]-end["tangent"]) < .00005
        else:
            assert end["tangent_limit"] == end["tangent"] == 0.


def test_invalid_enumeration():
    with pytest.raises(ValueError):
        design(4)
    with pytest.raises(ValueError):
        finite(design(2), 0)
