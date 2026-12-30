"""Check proposal opportunity independently by enumerating miniature lists."""
from fractions import Fraction
from itertools import combinations
from math import comb

import pytest

from research.geometry110 import coverage


def test_finite_draws():
    for n in range(10):
        for pairs in range(n//2+1):
            for m in range(n+1):
                selected = (set(draw) for draw in combinations(range(n), m))
                hit = sum(any(2*i in s and 2*i+1 in s for i in range(pairs))
                          for s in selected)
                assert coverage.hit_probability(n, pairs, m) == Fraction(hit, comb(n,m))


def test_real_support_mapping():
    active = list(combinations(range(6), 2))
    relevant = set(range(4))
    m = 4
    total = hit = 0
    for proposed in combinations(active, m):
        total += 1
        hit += any(set(a+b) == relevant for a,b in combinations(proposed, 2))
    q, chance, union = coverage.opportunity(6, 3, cap=m, order=2)
    assert q == Fraction(hit, total)
    assert chance == pytest.approx(1.-(1.-float(q))**3)
    assert chance <= union


def test_panel_and_wide_cases():
    assert coverage.opportunity(12, 16) == (1, 1., 1)
    assert coverage.opportunity(12, 0) == (1, 0., 0)
    assert coverage.opportunity(100, 768, cap=1) == (0, 0., 0)
    # Exact probability just below one may round up before log1p.
    q, chance, _ = coverage.opportunity(13, 1, cap=680)
    assert q < 1 and chance == 1.
    q, chance, upper = coverage.opportunity(100, 768)
    assert 0 < float(q) < chance < upper < .00046
    assert coverage.TABLE.read_bytes() == coverage.table()


def test_impossible_sizes():
    with pytest.raises(ValueError):
        coverage.hit_probability(5, 3, 5)
    with pytest.raises(ValueError):
        coverage.opportunity(7, 16)
