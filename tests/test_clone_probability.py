"""Analytic special cases and numerical checks away from the study grid."""

from math import acos, asin, inf, pi, sqrt

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from boostpaths.clone_probability import limits, probabilities


@pytest.mark.parametrize("t", [1 / 144, 0.037, 0.18, 0.41])
def test_two_members_against_closed_forms(t):
    shared, quadratic, err = probabilities(2, t, 0.0)
    # For kappa=0, max(|A1|,|A2|) = sqrt(1-t)|G| + sqrt(t)|H|
    # with independent standard normals G,H. The competitor's win is
    # eight times the trivariate Gaussian orthant probability for
    # G,H,V-sqrt(1-t)*G-sqrt(t)*H, giving the second arcsine expression.
    assert err < 1e-8
    assert abs(shared - (0.5 + acos(1.0 - t) / (2 * pi))) <= err
    exact = 2.0 / pi * (asin(sqrt((1.0 - t) / 2.0)) + asin(sqrt(t / 2.0)))
    assert abs(quadratic - exact) <= err


def test_nonzero_shift_against_separate_adaptive_integrals():
    m, t, k = 3, 0.19, 0.8
    shared, quadratic, err = probabilities(m, t, k)
    a, b = sqrt(1.0 - 2 * t), sqrt(2 * t)

    def density(x):
        return np.exp(-0.5 * x * x) / sqrt(2 * pi)

    def integrand(radius):
        def inner(u):
            low, high = (-k - radius - a * u) / b, (-k + radius - a * u) / b
            return density(u) * (ndtr(high) - ndtr(low)) ** m

        inside = quad(inner, -9.0, 9.0, epsabs=1e-12, epsrel=1e-12)[0]
        return inside * (density(radius - k) + density(radius + k))

    ref = 1.0 - quad(integrand, 0.0, 10.0, epsabs=1e-11, epsrel=1e-11)[0]
    assert abs(quadratic - ref) < 1e-10
    assert shared < quadratic < m / (m + 1) and err < 1e-8


@pytest.mark.parametrize("t", [1 / 151, 0.08, 0.39])
def test_strict_order_and_gaussian_shortcut(t):
    m = 17
    small = probabilities(m, t, 0.2)
    mid = probabilities(m, t, 1.2)
    big = probabilities(m, t, 7.0)
    assert small[0] == pytest.approx(mid[0], abs=1e-11)
    assert small[0] < mid[1] < small[1] < m / (m + 1)
    assert mid[1] - mid[0] <= m * ndtr(-sqrt(2) * 1.2) + mid[2]
    assert big[0] == big[1] and m * ndtr(-sqrt(2) * 7.0) <= big[2] < 1e-8


def test_boundary_cases_and_limits():
    assert probabilities(1, 0.17, 0.3) == (0.5, 0.5, 0.0)
    assert probabilities(33, 0.0, 1.0) == (0.5, 0.5, 0.0)
    assert probabilities(3, 0.5, 0.0) == (0.75, 0.75, 0.0)
    assert limits(0.0, 0.4) == (0.5, 0.5)
    assert limits(inf, inf) == (1.0, 1.0)
    value = ndtr(sqrt(2 * 0.31))
    np.testing.assert_allclose(limits(0.31, 0.0), [value, 1.0 - 2 * (1.0 - value) ** 2])
    np.testing.assert_allclose(limits(0.31, inf), [value, value])
    assert value < limits(0.31, 0.75)[1] < limits(0.31, 0.0)[1]


def test_invalid_parameters():
    for args in (
        (0, 0.1, 2.0),
        (True, 0.1, 3.0),
        (1.5, 0.0, 0.0),
        (2, -0.1, 0.2),
        (3, 0.6, 0.0),
        (1, 0.2, -1.0),
        (1, 0.1, np.nan),
    ):
        with pytest.raises(ValueError):
            probabilities(*args)
    with pytest.raises(ValueError):
        limits(-1.0, 0.0)
