"""Log tails for the fixed-margin independence test and its search penalty."""
from functools import lru_cache
from math import comb, isfinite, log, log1p
from numbers import Integral, Real


def _integer(value):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError("Expected integer counts")
    return int(value)


@lru_cache(maxsize=16384)
def _denominator(n, r):
    return comb(n, r)


@lru_cache(maxsize=32768)
def _tail(n, k, r, x):
    # Reflect the positive margin to sum the decreasing lower tail.
    if n*x > r*k:
        x, k = r - x, n - k
    total = _denominator(n, r)
    mass = comb(k, x) * comb(n-k, r-x)
    tail = term = mass
    lo = max(0, r+k-n)
    while x > lo:
        term = term * (x * (n-k-r+x)) // ((k-x+1) * (r-x+1))
        x -= 1
        tail += term
        # The remaining terms are decreasing. Even their sum has less
        # than 2**-65 relative mass once this integer bound is reached.
        if ((term * (x-lo)) << 65) < tail:
            break
    twice = 2 * min(tail, total - tail + mass)
    if twice >= total:
        return 0.
    # Avoid cancellation near one and avoid rounding tiny ratios to zero.
    if 2*twice >= total:
        return log1p((twice - total) / total)
    if twice.bit_length() + 1000 < total.bit_length():
        return log(twice) - log(total)
    return log(twice / total)


def logp(n, positive, right, both):
    """Log of twice the smaller inclusive hypergeometric tail, capped at zero."""
    n, k, r, x = map(_integer, (n, positive, right, both))
    if not (0 <= k <= n and 0 <= r <= n and max(0, k+r-n) <= x <= min(k, r)):
        raise ValueError("Inconsistent two-by-two table")
    if k in (0, n) or r in (0, n):
        return 0.
    if 2*k > n:
        k, x = n-k, r-x
    if 2*r > n:
        r, x = n-r, k-x
    if r > k:
        r, k = k, r
    return _tail(n, k, r, x)


def weighted(log_p, p, k, bins=7):
    """Unclipped log score with four orders and all k-field cut combinations."""
    p, k, bins = map(_integer, (p, k, bins))
    if not 1 <= k <= p or bins < 1:
        raise ValueError("Expected positive bins and an order between one and p")
    if (isinstance(log_p, bool) or not isinstance(log_p, Real)
            or not isfinite(log_p) or log_p > 0):
        raise ValueError("Expected a finite nonpositive log probability")
    return float(log_p) + log(4 * comb(p, k) * bins**k)
