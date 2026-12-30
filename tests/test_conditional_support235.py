"""Attainability by exhaustive event counts, independently of the shift recursion."""

from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import comb, prod

import pytest

from research.conditional235.support import capacity, margins, min_rows


def _families(n):
    # Each edge sum marginalizes one bit. Equal lists of sums define the
    # conditional sample space without constructing a parity displacement.
    edges = [(j, j ^ bit) for j in range(len(n))
             for bit in (1, 2, 4, 8) if j & bit]
    grouped = defaultdict(list)
    for z in product(*(range(v + 1) for v in n)):
        key = tuple(z[i] + z[j] for i, j in edges)
        weight = prod(comb(v, w) for v, w in zip(n, z, strict=True))
        grouped[key].append((z, _odd(z), weight))
    return grouped.values()


def _odd(values):
    return sum(v for i, v in enumerate(values) if i.bit_count() & 1)


@lru_cache(maxsize=None)
def _fisher(n, b, m, z, direction):
    weights = {v: comb(b, v) * comb(n - b, m - v)
               for v in range(max(0, m - n + b), min(b, m) + 1)}
    return Fraction(sum(w for v, w in weights.items() if direction * (v - z) >= 0),
                    sum(weights.values()))


@pytest.mark.parametrize("n", [
    (0, 0, 0, 0), (3, 0, 2, 4), (1, 2, 1, 3), (3, 3, 3, 4), (4, 4, 4, 4),
    (1, 2, 2, 1, 3, 1, 1, 2), (2,) * 8, (1,) * 16,
])
def test_joint_minimum_and_fixed_margin_feasibility(n):
    lower = Fraction(1, capacity(n))
    families = _families(n)
    assert sum(map(len, families)) == prod(v + 1 for v in n)
    N, b = sum(n), _odd(n)
    for direction in (1, -1):
        perfect = tuple(v if bool(i.bit_count() & 1) == (direction > 0) else 0
                        for i, v in enumerate(n))
        attained = False
        smallest = Fraction(1)
        for family in families:
            total = sum(w for _, _, w in family)
            possible = False
            for z, odd, _ in family:
                # Sum the multiplicities of all labelings in the inclusive tail.
                conditional = Fraction(sum(w for _, v, w in family
                                           if direction * (v - odd) >= 0), total)
                fisher = _fisher(N, b, sum(z), odd, direction)
                joint = max(conditional, fisher)
                assert conditional >= lower
                smallest = min(smallest, joint)
                possible |= joint <= Fraction(1, 200)
                if z == perfect:
                    assert fisher <= conditional == lower
                    attained = True
                if min(n) == 0:
                    assert len(family) == 1 and conditional == 1
            # The attainable endpoint must be the same throughout a fiber.
            if len(n) < 16 or len(family) > 1:
                for z, _, _ in family:
                    assert margins(n, z, direction) == (len(family), possible)
        assert attained and smallest == lower


def test_fisher_can_exclude_even_the_best_conditional_endpoint():
    n = (20, 4, 20, 4)
    z = (5, 0, 1, 4)
    # With all lower margins fixed these five tables share one fiber.
    family = [(5 - t, t, 1 + t, 4 - t) for t in range(5)]
    weights = [prod(comb(b, a) for b, a in zip(n, table, strict=True))
               for table in family]
    assert Fraction(weights[0], sum(weights)) < Fraction(1, 200)
    assert _fisher(sum(n), _odd(n), sum(z), _odd(z), -1) > Fraction(1, 200)
    for table in family:
        assert margins(n, table, -1) == (5, False)
        complement = [b - a for b, a in zip(n, table, strict=True)]
        assert margins(n, complement, 1) == (5, False)


def _designs(total, cells, minimum=0):
    """All cell-count designs up to permutation, including empty cells."""
    if cells == 1:
        yield (total,)
        return
    for first in range(minimum, total // cells + 1):
        for rest in _designs(total - first, cells - 1, first):
            yield (first, *rest)


def _direct(n):
    return sum(prod(comb(v, r) for v in n) for r in range(min(n) + 1))


@pytest.mark.parametrize("k,minimum,before,at", [
    (2, 13, 164, 275), (3, 16, 129, 258), (4, 24, 129, 257),
])
def test_balancing_and_independent_minimum(k, minimum, before, at):
    cells = 1 << k
    maximum = []
    for total in range(minimum + 2):
        q, r = divmod(total, cells)
        balanced = (q,) * (cells - r) + (q + 1,) * r
        best = 0
        for n in _designs(total, cells):
            direct = _direct(n)
            assert capacity(n) == direct
            best = max(best, direct)
        assert best == _direct(balanced)
        maximum.append(best)
    assert maximum[minimum - 1:minimum + 1] == [before, at]
    assert next(i for i, value in enumerate(maximum) if value >= 200) == minimum
    assert min_rows(k) == minimum
    for cutoff in (1, 2, 3, before, before + 1, at, at + 1):
        assert min_rows(k, cutoff) == next(i for i, value in enumerate(maximum)
                                           if value >= cutoff)


@pytest.mark.parametrize("n", [
    (0, 1, 3, 2), (1, 1, 1, 1), (2, 3, 4, 5), (4,) * 4,
    (1, 2, 1, 2, 1, 2, 1, 2), (2,) * 8,
])
def test_refining_each_old_cell_by_one_more_bit(n):
    coarse = capacity(n)
    for left in product(*(range(v + 1) for v in n)):
        right = tuple(v - a for v, a in zip(n, left, strict=True))
        fine = capacity(left + right)
        assert fine <= coarse
        assert (fine < coarse) == (min(n) > 0)


def test_input_limits():
    assert capacity([8192, 0, 0, 0]) == 1
    for n in ([2] * 5, [1, 0, 0, -1], [1, 1, 1, 1.5], [1, False, 2, 3], [2049] * 4):
        with pytest.raises(ValueError):
            capacity(n)
    for k, denominator in ((1, 200), (5, 200), (2, 0), (2, 1.5), (2, 2**8193)):
        with pytest.raises(ValueError):
            min_rows(k, denominator)
