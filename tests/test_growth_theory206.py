"""Exact population checks for growth from every maximizing median seed.

The full uniform eighth-grid has 8**5 equiprobable cells. Each bit marks
a negative sign on one cell, so XOR multiplies signs and popcount integrates
them without using the factorized score formulas under test.
"""
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations, permutations
from math import prod

import pytest


P = 5
N = 8**P
GRID = range(9)
COLS = (3, 1, 4, 0)
H, A, B = Q(1, 4), Q(1, 20), Q(-3, 10)
RIDGES = (Q(1, 1000), Q(1, 100), Q(25))
SUBSETS = [s for d in range(1, 5) for s in combinations(range(P), d)]


@lru_cache(maxsize=None)
def _negative(j, cut):
    stride = 8**j
    pattern = (1 << (stride*cut)) - 1
    repeated = pattern.to_bytes(stride, "little") * (N // (8*stride))
    return int.from_bytes(repeated, "little")


def _sign(cuts):
    negative = 0
    for j, cut in cuts.items():
        negative ^= _negative(j, cut)
    return negative


def _average(sign):
    return 1 - Q(2*sign.bit_count(), N)


def _problem(q, ridge):
    true = dict(zip(COLS, q))
    target = _sign(true)
    eg = A + B*_average(target)

    @lru_cache(maxsize=None)
    def score(sign):
        es = _average(sign)
        egs = A*es + B*_average(sign ^ target)
        return (egs - eg*es)**2 / (H*(1 - es**2) + ridge)

    return true, lambda cuts: score(_sign(cuts))


def _maxima(values):
    high = max(values.values())
    return {k for k, v in values.items() if v == high}


def _mu(cut):
    return 1 - Q(cut, 4)


def _screen(true, gain, ridge):
    scores = {}
    for subset in SUBSETS:
        value = gain(dict.fromkeys(subset, 4))
        if set(subset) <= true.keys():
            attenuation = prod(1 - abs(_mu(q)) if j in subset else abs(_mu(q))
                               for j, q in true.items())
            assert value == B**2 * attenuation**2 / (H + ridge)
        else:
            assert value == 0
        scores[subset] = value
    return scores


def _sweep(cuts, visit, true, gain):
    current = cuts.copy()
    for j in visit:
        values = {k: gain({**current, j: k}) for k in GRID}
        assert _maxima(values) == {true[j]}
        current[j] = max(values, key=values.get)
    return current


def _check_growth(true, gain, ridge, seed):
    @lru_cache(maxsize=None)
    def visit(active):
        cuts = {j: true[j] for j in active}
        old = gain(cuts)
        mean = prod(_mu(c) for c in cuts.values())
        variance = 1 - mean**2
        coefficient = B * prod(_mu(true[j]) for j in true.keys() - active)
        assert old == coefficient**2 * variance**2 / (H*variance + ridge) > 0
        assert _sweep(cuts, sorted(active), true, gain) == cuts
        trials = {}
        for j in set(range(P)) - active:
            values = {k: gain({**cuts, j: k}) for k in GRID}
            if j in true:
                assert _maxima(values) == {true[j]}
                assert values[true[j]] >= old / _mu(true[j])**2 > old
            else:
                assert _maxima(values) == {0, 8}
                assert values[0] == values[8] == old
                for k in range(1, 8):
                    assert values[k] <= _mu(k)**2 * old < old
            trials.update({(j, k): values[k] for k in range(1, 8)})
        if len(active) == len(true):
            assert cuts == true
            assert max(trials.values()) < old
            return
        missing = true.keys() - active
        nearest = min(abs(_mu(true[j])) for j in missing)
        assert _maxima(trials) == {(j, true[j]) for j in missing if abs(_mu(true[j])) == nearest}
        for j, cut in _maxima(trials):
            assert cut == true[j]
            visit(active | {j})

    visit(frozenset(seed))


@pytest.mark.parametrize("ridge", RIDGES)
@pytest.mark.parametrize("q", [
    (1,), (4,), (1, 7), (4, 1, 6), (4, 4, 4, 4), (2, 6, 2, 6),
    (1, 7, 1, 7), (4, 4, 1, 7), (1, 3, 5, 6), (3, 2, 4, 7),
])
def test_seed_sweep_growth_and_strict_stopping(q, ridge):
    true, gain = _problem(q, ridge)
    scores = _screen(true, gain, ridge)
    balanced = {j for j, k in true.items() if k == 4}
    single = {s: v for s, v in scores.items() if len(s) == 1}
    seeds = _maxima(scores)
    assert max(scores.values()) > 0
    if len(balanced) > 1:
        assert set(single.values()) == {0}
    else:
        assert max(single.values()) > 0
        seeds.update(_maxima(single))
    for seed in seeds:
        assert balanced <= set(seed) <= true.keys()
        for order in permutations(seed):
            recovered = _sweep(dict.fromkeys(seed, 4), order, true, gain)
            assert recovered == {j: true[j] for j in seed}
        _check_growth(true, gain, ridge, seed)


@pytest.mark.parametrize("ridge", RIDGES)
@pytest.mark.parametrize("q,orders,ratio,ties", [
    ((1, 7, 1, 7), {1}, 729, 4),
    ((4, 4, 1, 7), {2}, 81, 1),
    ((2, 6, 2, 6), {1, 2, 3, 4}, 1, 15),
    ((4, 4, 4, 4), {4}, 1, 1),
])
def test_screening_advantage_and_exact_ties(q, orders, ratio, ties, ridge):
    true, gain = _problem(q, ridge)
    scores = _screen(true, gain, ridge)
    seeds = _maxima(scores)
    assert {len(s) for s in seeds} == orders and len(seeds) == ties
    assert max(scores.values()) == ratio * scores[tuple(sorted(true))]
