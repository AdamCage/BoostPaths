"""When do opposite-class exchanges block every move from the first path?

For a fixed relabeling the radial derivative at zero is affine in z.
The upper envelope gives the attacker's best response. A lottery over
two feasible relabelings gives a lower bound valid on the entire edge.
All quantities are per validation row and condition on the stopped paths.
"""
from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.special import expit

from .pool import Adversary, _problem


@dataclass(frozen=True)
class Block:
    lower: float
    upper: float
    z: float
    left: float
    right: float
    rays: int


@dataclass(frozen=True)
class _Line:
    left: float
    right: float
    ids: np.ndarray

    @property
    def slope(self):
        return self.right - self.left


def _certify(logits, y, k):
    f, y = _problem(logits, y)
    attack = Adversary(y, k)
    p = expit(f[:, 0])
    a = f[:, 1] - f[:, 0]
    b = f[:, 2] - f[:, 0]
    residual = p - y
    n = len(y)

    def clean(d):
        if np.all(d == d[0]):
            # Intercept-only changes are invariant under label exchanges.
            mean_p = p[0] if np.all(p == p[0]) else p.mean()
            return float((mean_p - y.mean()) * d[0])
        return float(residual @ d) / n

    db, da = clean(b), clean(a)

    def line(z):
        ids = attack.witness(z * a + (1. - z) * b)
        i, j = np.split(ids, 2)
        left = db + float(np.sum(b[i] - b[j])) / n
        right = da + float(np.sum(a[i] - a[j])) / n
        if not (isfinite(left) and isfinite(right) and isfinite(right - left)):
            raise ArithmeticError("Ill-scaled logits")
        return _Line(left, right, ids)

    lo, hi = 0., 1.
    u, v = line(lo), line(hi)
    left, right = u.left, v.right
    best, point = min((left, lo), (right, hi))
    for rays in range(2, 65):
        # If both slopes straddle zero, cancel them in expectation.
        # The mixed line is flat and equals the envelope of these two
        # supports at their crossing. Endpoint optima need just one line.
        if u.slope >= 0.:
            prob = 1.
        elif v.slope <= 0.:
            prob = 0.
        else:
            prob = v.slope / (v.slope - u.slope)
        lower = min(prob * u.left + (1. - prob) * v.left,
                    prob * u.right + (1. - prob) * v.right)
        gap = best - lower
        if not isfinite(gap) or gap < -1.e-10:
            raise ArithmeticError("Inconsistent bounds on the directional derivative")
        mid = (lo + hi) / 2.
        if gap <= 1.e-12 or (gap <= 1.e-10 and (mid in (lo, hi) or rays == 64)):
            result = Block(min(lower, best), best, point, left, right, rays)
            return result, prob, u.ids, v.ids
        if mid in (lo, hi) or rays == 64:
            break
        active = line(mid)
        best, point = min((best, point), ((1. - mid) * active.left + mid * active.right, mid))
        if active.slope < 0.:
            lo, u = mid, active
        else:
            hi, v = mid, active
    raise ArithmeticError("Exchange threshold did not converge")


def block(logits, y, k) -> Block:
    """Bound min_z phi(z) for z times path 1 plus (1-z) times path 2.

    The value at z attains upper. The endpoint values are left and right.
    A nonnegative lower bound rules out strict improvement by any mixture
    by convexity along rays. Numerical bounds use floating-point arithmetic.
    """
    return _certify(logits, y, k)[0]


def witness(logits, y, k) -> tuple[float, np.ndarray, np.ndarray]:
    """Return probability of the first attack and both sets of flip indices."""
    return _certify(logits, y, k)[1:]


def threshold(logits, y) -> int | None:
    """First paired budget with lower >= -1e-10, or None if none suffices."""
    f, y = _problem(logits, y)
    positives = int(y.sum())
    lo, hi = 0, min(positives, len(y) - positives)
    if block(f, y, hi).lower < -1.e-10:
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if block(f, y, mid).lower >= -1.e-10:
            hi = mid
        else:
            lo = mid + 1
    return lo
