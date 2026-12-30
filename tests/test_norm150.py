"""Combinatorial and independent game-cube checks for the Shapley norm."""
from fractions import Fraction
from itertools import permutations, product
from math import factorial

import pytest

from research.norm150 import run as norm


def factorial_columns(d):
    """Direct predecessor sets from permutations, independent of both formulas."""
    matrix = [[0]*d for _ in range(1 << d)]
    for order in permutations(range(d)):
        before = 0
        for i in order:
            matrix[before][i] -= 1
            before += 1 << i
            matrix[before][i] += 1
    return list(map(tuple, matrix))


@pytest.mark.parametrize("d", range(1, 9))
def test_columns_and_edges(d):
    matrix = factorial_columns(d)
    assert norm.column_table(d) == matrix
    edges = norm.marginal_table(d)
    game = [0]*len(matrix)
    for a, col in enumerate(matrix):
        game[a] = 1
        assert norm.marginals(game, edges) == col
        game[a] = 0


@pytest.mark.parametrize("d", range(1, 6))
def test_entire_cube_or_all_complements(d):
    # Use no ordering, shift or partition constraints.
    matrix = factorial_columns(d)
    if d < 5:
        games = product((-1, 1), repeat=len(matrix))
    else:
        games = ((-1, *s, *(-v for v in reversed(s)), 1)
                 for s in product((-1, 1), repeat=len(matrix)//2-1))
    rows = list(zip(*matrix))
    best = max(sum(sum(a*x for a, x in zip(row, g, strict=True))**2 for row in rows)
               for g in games)
    answer = norm.checked(d, sorted(norm.by_closure(d)))
    assert Fraction(answer["squared"]) == Fraction(best, factorial(d)**2)


@pytest.mark.parametrize("d", range(2, 8))
def test_family_rules(d):
    families = sorted(norm.by_closure(d))
    assert families == sorted(norm.by_clauses(d))
    full = (1 << d) - 1
    for p in families:
        masks = set(norm.bits(p))
        assert len(masks) == (1 << (d-1)) - 1
        assert not {0, full}.intersection(masks)
        for a in masks:
            assert full ^ a not in masks
            for b in masks:
                if not a & b:
                    assert a | b in masks
                if a | b == full:
                    assert a & b in masks
            for i, j in permutations(range(d), 2):
                if i < j and a >> i & 1 and not a >> j & 1:
                    assert a - (1 << i) + (1 << j) in masks


def test_eight_player_witness():
    # Sign threshold on a primitive integer contrast, three -5 and five +3.
    d = 8
    game = [-1]
    for a in range(1, 255):
        contrast = 3*(a >> 3).bit_count() - 5*(a & 7).bit_count()
        assert contrast
        game.append(1 if contrast > 0 else -1)
    game.append(1)
    phi = [Fraction(sum(x*y for x, y in zip(game, row, strict=True)), factorial(d))
           for row in zip(*factorial_columns(d))]
    assert phi == [Fraction(-9, 14)]*3 + [Fraction(11, 14)]*5
    assert sum(x*x for x in phi) == Fraction(212, 49)
    pos = sum(1 << a for a in range(1, 255) if game[a] > 0)
    assert pos in set(norm.by_closure(d))


def test_reject_incomplete_or_repeated_family():
    games = sorted(norm.by_closure(5))
    for invalid in (games[1:], games + games[-1:], games[::-1]):
        with pytest.raises(ValueError, match="Incorrect"):
            norm.checked(5, invalid)


@pytest.mark.parametrize("bad", [0, -1, 9, True, 2.0])
def test_invalid_dimension(bad):
    with pytest.raises(ValueError, match="players"):
        list(norm.by_closure(bad))
    with pytest.raises(ValueError, match="players"):
        list(norm.by_clauses(bad))
