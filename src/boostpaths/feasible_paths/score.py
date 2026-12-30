"""Label-free feasibility and directional likelihood scores of a binary table."""

from math import log, log1p

import numpy as np

from ..direction_kernel import njit


@njit(cache=True)
def attainable(n):
    """Whether the best possible joint tail on the confirmation rows is <= 1/200."""
    if len(n) not in (4, 8, 16):
        raise ValueError("Expected 4, 8 or 16 cells")
    smallest, rows = 8192, 0
    for b in n:
        if b < 0 or b > 8192:
            raise ValueError("Invalid cell count")
        rows += b
        smallest = min(smallest, b)
    if rows > 8192:
        raise ValueError("Too many confirmation rows")

    total = 1
    for r in range(1, smallest + 1):
        term = 1
        for b in n:
            for i in range(1, r + 1):
                # This factor builds C(b-r+i, i) monotonically. Before each
                # multiplication term < 200 and b-r+i <= 8192.
                term = term * (b - r + i) // i
                if total + term >= 200:
                    return True
        total += term
    return False


@njit(cache=True)
def _odd(j):
    return ((j ^ (j >> 1) ^ (j >> 2) ^ (j >> 3)) & 1) == 1


@njit(cache=True)
def _group(n, z, total, successes, delta):
    # Sum observed * log(observed / expected) using exact integer residuals.
    value = 0.
    if z:
        value += z * log1p(delta / (n * successes))
    if n > z:
        value += (n - z) * log1p(-delta / (n * (total - successes)))
    return value


@njit(cache=True)
def _gain(n, a, shift):
    # Difference of negative entropies between (a,b) and (a-shift,b+shift).
    # Terms are on the scale of the shift, avoiding subtraction of large fits.
    gain = 0.
    for j in range(len(n)):
        b = n[j] - a[j]
        left = a[j] - shift
        gain += shift * log(a[j] / (b + shift))
        if left > 0.:
            gain += left * log1p(shift / left)
        if b:
            gain -= b * log1p(shift / b)
    return gain


@njit(cache=True)
def evidence(n, z):
    """Twice the marginal and directed highest-order log likelihood ratios.

    Direction +1 means excess successes on the odd side. Both scores use
    proposal labels and serve only to rank candidates before confirmation.
    """
    if len(n) not in (4, 8, 16) or len(n) != len(z):
        raise ValueError("Expected matching counts for 4, 8 or 16 cells")
    total = successes = odd = positive = 0
    for j in range(len(n)):
        if n[j] < 0 or n[j] > 16384 or z[j] < 0 or z[j] > n[j]:
            raise ValueError("Invalid proposal table")
        total += n[j]
        successes += z[j]
        if _odd(j):
            odd += n[j]
            positive += z[j]
    if total > 16384:
        raise ValueError("Too many proposal rows")
    delta = positive * total - successes * odd
    if delta == 0:
        return 0., 0., 0
    direction = 1 if delta > 0 else -1
    gain = _group(odd, positive, total, successes, delta)
    gain += _group(total - odd, successes - positive, total, successes, -delta)
    marginal = max(0., 2. * gain)

    a = np.empty(len(n), np.int64)
    smallest = 16384
    left = right = 1.
    for j in range(len(n)):
        a[j] = z[j] if _odd(j) == (direction == 1) else n[j] - z[j]
        smallest = min(smallest, a[j])
        left *= a[j]
        right *= n[j] - a[j]
    if smallest == 0 or left <= right:
        return marginal, 0., direction

    # The sign of the entropy derivative is the sign of the difference
    # of the two products. All factors are strictly positive in the interior.
    lo, hi = -float(smallest), 0.
    for _ in range(36):
        t = .5 * (lo + hi)
        left = right = 1.
        for j in range(len(n)):
            left *= a[j] + t
            right *= n[j] - a[j] - t
        if left > right:
            hi = t
        else:
            lo = t
    interaction = 2. * _gain(n, a, -.5 * (lo + hi))
    if lo == -smallest:
        # A minimizer can be closer to a saturated cell than one grid step.
        interaction = max(interaction, 2. * _gain(n, a, -lo))
    return marginal, interaction if interaction > 1.e-13 else 0., direction
