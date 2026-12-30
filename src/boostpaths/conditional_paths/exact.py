"""Exact conditional test of the highest order binary logit contrast."""

from math import comb, prod, ulp
from numbers import Real


def _integer(value):
    # Weighted bincount can return integral floats. Convert fixed-width
    # scalars to Python integers before computing the binomial products.
    if not isinstance(value, Real) or not -1 <= value <= 8192 or int(value) != value:
        raise ValueError("Expected bounded integer counts or orientation")
    return int(value)


def conditional_mass(counts, successes, direction) -> tuple[int, int, int]:
    """Return integers for tail mass, total mass and number of possible tables.

    Cells are indexed by binary addresses of two to four thresholds. Positive
    direction favors higher log odds in odd-parity cells. Fix the thresholds
    and orientation before seeing the confirmation labels.

    Given the design, assume independent Bernoulli responses with one logit
    per cell. Under zero highest-order contrast, conditioning on all lower
    order sufficient statistics leaves weights proportional to the product
    of binomial coefficients.
    """
    n = tuple(map(_integer, counts))
    z = tuple(map(_integer, successes))
    direction = _integer(direction)
    if direction not in (-1, 0, 1):
        raise ValueError("Expected direction -1, 0 or 1")
    if len(n) not in (4, 8, 16) or len(n) != len(z):
        raise ValueError("Expected matching counts for 4, 8 or 16 cells")
    if sum(n) > 8192 or any(not 0 <= a <= b for a, b in zip(z, n)):
        raise ValueError("Invalid counts or more than 8192 confirmation rows")

    # Replace successes by failures in even cells. A displacement t along
    # the contrast then adds t to every transformed count simultaneously.
    a = [v if j.bit_count() & 1 else n[j] - v for j, v in enumerate(z)]
    lower, upper = -min(a), min(b - v for b, v in zip(n, a))
    size = upper - lower + 1

    weight = prod(comb(b, v + lower) for b, v in zip(n, a))
    total = tail = 0
    for t in range(lower, upper + 1):
        total += weight
        if direction * t >= 0:
            tail += weight
        if t < upper:
            numerator = denominator = 1
            for b, v in zip(n, a):
                numerator *= b - v - t
                denominator *= v + t + 1
            # The next product of binomial coefficients is an integer.
            weight = weight * numerator // denominator
    return tail,total,size


def conditional(counts, successes, direction) -> tuple[float, int]:
    """Return rounded inclusive p-value and number of possible tables."""
    tail,total,size = conditional_mass(counts,successes,direction)
    # Every inclusive tail is positive, even below binary64 range.
    return max(ulp(0.), tail / total), size
