"""Independent exact tests by label enumeration and direct null probabilities."""

from itertools import combinations, permutations, product
from math import comb, prod, ulp

import pytest

from boostpaths.conditional_paths.exact import conditional


def _nuisance(z):
    # Sufficient statistics for all square-free monomials except the full one.
    return tuple(sum(v for j, v in enumerate(z) if j & mask == mask)
                 for mask in range(len(z) - 1))


def _odd(z):
    return sum(v for j, v in enumerate(z) if j.bit_count() % 2)


@pytest.mark.parametrize("counts,observed", [
    ((3, 4, 2, 3), (2, 1, 0, 3)),
    ((2, 3, 3, 3), (1, 2, 2, 2)),
    ((1, 2, 2, 1, 2, 1, 1, 2), (0, 2, 1, 0, 2, 0, 0, 1)),
    ((1,) * 16, tuple(j.bit_count() % 2 for j in range(16))),
])
def test_tails_by_individual_labels(counts, observed):
    cells = [j for j, n in enumerate(counts) for _ in range(n)]
    margins = _nuisance(observed)
    tables = set()
    scores = []
    for positives in combinations(range(len(cells)), sum(observed)):
        z = [0] * len(counts)
        for i in positives:
            z[cells[i]] += 1
        if _nuisance(z) == margins:
            tables.add(tuple(z))
            scores.append(_odd(z))
    assert len(tables) > 1
    for z in tables:
        for direction in (-1, 0, 1):
            expected = sum(direction * (v - _odd(z)) >= 0 for v in scores) / len(scores)
            p, size = conditional(counts, z, direction)
            assert isinstance(p, float) and isinstance(size, int)
            assert (p, size) == (expected, len(tables))


@pytest.mark.parametrize("k", [2, 3, 4])
def test_direct_combinations_relabeling_and_direction(k):
    d = 1 << k
    n = [23 + j % 4 for j in range(d)]
    z = [7 + (j * 3) % 8 for j in range(d)]
    sign = [1 if j.bit_count() % 2 else -1 for j in range(d)]
    weights = {}
    for t in range(-max(n), max(n) + 1):
        trial = [v + t * s for v, s in zip(z, sign)]
        if all(0 <= v <= b for v, b in zip(trial, n)):
            weights[t] = prod(comb(b, v) for b, v in zip(n, trial))
    for direction in (1, -1):
        tail = sum(v for t, v in weights.items() if direction * t >= 0)
        expected = tail / sum(weights.values()), len(weights)
        assert conditional(n, z, direction) == expected
        assert conditional(n, [b - v for b, v in zip(n, z)], -direction) == expected
        for perm in permutations(range(k)):
            indices = [sum(((j >> a) & 1) << p for p, a in enumerate(perm)) for j in range(d)]
            for flip in (0, 1, 3):
                mapped = [i ^ flip for i in indices]
                orientation = -direction if flip == 1 else direction
                assert conditional([n[i] for i in mapped], [z[i] for i in mapped],
                                   orientation) == expected


def test_strong_main_effect_can_induce_marginal_parity_signal():
    # The first bit controls response probability (.1 or .9). Unequal counts
    # make that bit highly associated with the proposed parity bit.
    n, z = (400, 40, 400, 40), (40, 4, 360, 36)
    marginal = sum(comb(440, u)**2 for u in range(364, 441)) / comb(880, 440)
    assert marginal < 1.e-80
    for direction in (-1, 1):
        p, size = conditional(n, z, direction)
        assert size == 41 and p > .4


def test_exact_size_with_two_nonzero_logit_main_effects():
    # Odds (1/5, 3/5, 1, 3) factor into a constant and two main effects.
    # Sum the unconditional rejection probabilities over all possible counts.
    n = (4, 4, 4, 4)
    odds = ((1, 5), (3, 5), (1, 1), (3, 1))
    denominator = prod((a + b)**4 for a, b in odds)
    total = 0
    rejected = {1: 0, -1: 0}
    for z in product(range(5), repeat=4):
        mass = prod(comb(4, v) * a**v * b**(4 - v) for (a, b), v in zip(odds, z))
        total += mass
        for direction in rejected:
            if conditional(n, z, direction)[0] <= .005:
                rejected[direction] += mass
    assert total == denominator
    for value in rejected.values():
        assert 0 < 200 * value <= denominator


@pytest.mark.parametrize("n,z", [
    ([0] * 4, [0] * 4),
    ([3, 0, 3, 3], [1, 0, 1, 2]),
    ([5] * 8, [0] * 8),
    ([5] * 16, [5] * 16),
    ([5] * 4, [5, 5, 1, 3]),
])
def test_degenerate(n, z):
    for direction in (-1, 0, 1):
        assert conditional(n, z, direction) == (1., 1)


def test_maximum_support_and_tiny_positive_probability():
    n = [2048] * 4
    center = [1024.] * 4
    p, size = conditional(n, center, 1)
    assert size == 2049 and .5 < p < .55
    assert conditional(n, center, -1) == (p, size)
    assert conditional(n, center, 0) == (1., size)
    z = [0, 2048, 2048, 0]
    assert conditional(n, z, 1) == (ulp(0.), size)
    assert conditional(n, z, -1) == (1., size)


@pytest.mark.parametrize("n,z,direction", [
    ([1] * 2, [1] * 2, 1),
    ([1] * 6, [1] * 6, 1),
    ([1] * 4, [1] * 3, 1),
    ([1] * 4, [1] * 4, 2),
    ([2] * 4, [0, 1, 0, 3], -1),
    ([2] * 4, [0, 1, 0, -1], 0),
    ([2] * 4, [0, 1, 0, 1.5], 1),
    ([2] * 4, [0, 1, 0, float("nan")], 1),
    ([2049] * 4, [1] * 4, 1),
])
def test_invalid_table(n, z, direction):
    with pytest.raises(ValueError):
        conditional(n, z, direction)
