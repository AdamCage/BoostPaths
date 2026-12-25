"""058. Gaussian family win probabilities at an exactly tied, balanced root.

The family scores have common correlation rho = 1 - 2*t. The competing
standard normal is independent of them. Linear scores use Z, quadratic
scores use |kappa + Z|. kappa=0 and infinity denote the corresponding
limits, not the implementation's tie rule at zero signal or zero noise.
"""

from functools import lru_cache
from math import isfinite, isinf, isnan, pi, sqrt
from numbers import Integral

import numpy as np
from scipy.special import ndtr, roots_legendre


_LIMIT = 10.0
_TAIL = float(ndtr(-_LIMIT))
_SQRT_TWO = sqrt(2.0)


@lru_cache(maxsize=8)
def _rule(order):
    return roots_legendre(order)


def _nodes(edges, order):
    """Gauss-Legendre nodes with normal-density weights on each subinterval."""
    roots, weights = _rule(order)
    mid = 0.5 * (edges[..., 1:] + edges[..., :-1])
    half = 0.5 * np.diff(edges, axis=-1)
    x = mid[..., None] + half[..., None] * roots
    w = half[..., None] * weights * np.exp(-0.5 * x * x) / sqrt(2.0 * pi)
    return x, w


def _linear(m, t, order):
    # M = max_j N_j has density m phi(z) Phi(z)^(m-1).
    z, w = _nodes(np.linspace(-_LIMIT, _LIMIT, 5), order)
    return float(np.sum(w * m * ndtr(z) ** (m - 1) * ndtr(sqrt(t / (1.0 - t)) * z)))


def _quadratic(m, t, kappa, order):
    # A_j = s U + sigma N_j; B = V. Given U,V the A_j are independent.
    # B wins iff every A_j lies in [-kappa-a, -kappa+a], a = |kappa+V|.
    s, sigma = sqrt(1.0 - 2.0 * t), sqrt(2.0 * t)
    # Split the V integral at the absolute-value kink and resolve its
    # neighbourhood even when sigma is much smaller than the integration range.
    v_edges = np.array([-_LIMIT, -kappa - 8 * sigma, -kappa, -kappa + 8 * sigma, _LIMIT])
    v, wv = _nodes(np.unique(np.clip(v_edges, -_LIMIT, _LIMIT)), order)
    a = np.abs(kappa + v.ravel())
    # Resolve both narrow conditional CDF transitions instead of applying
    # a huge tensor grid to the entire square at very small t.
    left, right = (-kappa - a) / s, (-kappa + a) / s
    width = 8 * sigma / s
    edges = np.column_stack(
        (
            np.full_like(a, -_LIMIT),
            left - width,
            left,
            left + width,
            right - width,
            right,
            right + width,
            np.full_like(a, _LIMIT),
        )
    )
    edges = np.sort(np.clip(edges, -_LIMIT, _LIMIT), axis=1)
    u, wu = _nodes(edges, order)
    # Reflect the conditional mean to avoid subtracting two CDFs near one.
    distance = np.abs(kappa + s * u)
    radius = a[:, None, None]
    q = ndtr((radius - distance) / sigma) - ndtr((-radius - distance) / sigma)
    b_wins = np.sum(wv.ravel() * np.sum(wu * q**m, axis=(1, 2)))
    return float(1.0 - b_wins)


def probabilities(m, t, kappa):
    """Return (linear, quadratic, estimated absolute error) for one root.

    The Gaussian tail truncation bound and the shortcut bound are analytic.
    The quadrature term is a convergence diagnostic from two successive
    order doublings, not a rigorous floating-point error certificate.

    A family-vs-B comparison reverses after squaring only if
    Z_j + Z_B < -2*kappa. Each sum has variance 2. Thus the probability
    that the family result changes is at most m Phi(-sqrt(2)*kappa).
    """
    if (
        not isinstance(m, Integral)
        or isinstance(m, bool)
        or m < 1
        or not isfinite(t)
        or not 0.0 <= t <= 0.5
        or isnan(kappa)
        or kappa < 0.0
    ):
        raise ValueError("Expected integer m>=1, 0<=t<=1/2 and kappa>=0")
    m, t, kappa = int(m), float(t), float(kappa)
    if m == 1 or t == 0.0:
        return 0.5, 0.5, 0.0
    if t == 0.5:
        return m / (m + 1), m / (m + 1), 0.0
    bound = m * float(ndtr(-_SQRT_TWO * kappa))
    shortcut = bound <= 1e-13
    # Omitted probability: max of m normals outside [-L,L] in the first
    # integral, or either of two independent normals outside in the second.
    tail = max(m + 1, 4) * _TAIL + (bound if shortcut else 0.0)
    prev, prev_change = None, float("inf")
    for order in (16, 32, 64, 128, 256):
        shared = _linear(m, t, order)
        quadratic = shared if shortcut else _quadratic(m, t, kappa, order)
        if prev is not None:
            change = max(abs(shared - prev[0]), abs(quadratic - prev[1]))
            error = tail + 1e-13 + 8.0 * max(change, prev_change)
            if error < 5e-10:
                return shared, quadratic, error
            prev_change = change
        prev = (shared, quadratic)
    raise ArithmeticError("Gaussian integral did not reach the required precision")


def limits(lam, kappa):
    """Limits for m -> infinity, t -> 0 and t*log(m) -> lam.

    Both signed maxima of the idiosyncratic terms converge in probability
    to 2*sqrt(lam). The limiting quadratic family maximum is therefore
    |kappa+U| + 2*sqrt(lam). Rotating V-U and V+U gives independent normals.
    """
    if isnan(lam) or lam < 0.0 or isnan(kappa) or kappa < 0.0:
        raise ValueError("Expected nonnegative lambda and kappa")
    if isinf(lam):
        return 1.0, 1.0
    threshold = _SQRT_TWO * sqrt(lam)
    shared = float(ndtr(threshold))
    if isinf(kappa):
        return shared, shared
    offset = _SQRT_TWO * kappa
    p_b = ndtr(-threshold) * (ndtr(offset - threshold) + ndtr(-offset - threshold))
    return shared, float(1.0 - p_b)
