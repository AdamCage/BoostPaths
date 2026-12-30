"""Compare Canopy's path decomposition with the game on all coalitions."""

from itertools import product
from math import factorial

import numpy as np
import pytest

from boostpaths.canopy_paths.explain import explain_bins


def _value(row, rules, values):
    total = 0.
    for tree, leaves in zip(rules, values, strict=True):
        i = 0
        while i < len(tree):
            j, a, l, b, mask = map(int, tree[i])
            if j < 0:
                break
            key = 2*int(row[j] > a) + int(row[l] > b)
            i = 2*i + 1 + int(bool(mask & (1 << key)))
        total += leaves[i]
    return total


def _brute(x, ref, groups, rules, values):
    """Direct Shapley definition, including groups unused by any tree."""
    m = int(groups.max()) + 1
    coalitions = np.array(list(product((False, True), repeat=m)))
    result = np.zeros((len(x), m))
    for i, row in enumerate(x):
        hybrids = np.where(coalitions[:, groups], row, ref)
        game = [_value(z, rules, values) for z in hybrids]
        for s, coalition in enumerate(coalitions[:-1]):
            k = int(coalition.sum())
            prob = factorial(k)*factorial(m-k-1) / factorial(m)
            for j in range(m):
                if not coalition[j]:
                    result[i, j] += prob*(game[s+(1 << (m-j-1))] - game[s])
    return _value(ref, rules, values), result


def _check(x, ref, groups, rules, values):
    expected, truth = _brute(x, ref, groups, rules, values)
    base, actual = explain_bins(x, ref, groups, rules, values)
    assert base == expected and np.isscalar(base)
    assert actual.shape == truth.shape and actual.dtype == np.float64
    np.testing.assert_allclose(actual, truth, atol=3e-13, rtol=3e-13)
    predicted = [_value(row, rules, values) for row in x]
    np.testing.assert_allclose(base + actual.sum(1), predicted, atol=4e-13, rtol=4e-13)
    return actual


@pytest.mark.parametrize("joint", (False, True))
def test_all_truth_tables_orientations_and_shared_players(joint):
    x = np.array(list(product((0, 255), repeat=2)), np.uint8)
    groups = np.array([0, 0 if joint else 1], np.int64)
    values = np.array([[np.nan, -2.25, 4.1]])
    for mask in range(16):
        rules = np.array([[[0, 0, 1, 254, mask]]], np.int32)
        for ref in x:
            _check(x, ref, groups, rules, values)


def test_equal_endpoint_predictions_need_not_give_zero_credits():
    # First AND NOT second, with both bits moving from 0 to 1.
    x = np.array([[1, 1]], np.uint8)
    ref = np.zeros(2, np.uint8)
    rules = np.array([[[0, 0, 1, 0, 4]]], np.int32)
    values = np.array([[19., 2., 8.]])
    np.testing.assert_array_equal(_check(x, ref, np.arange(2), rules, values), [[3., -3.]])
    np.testing.assert_array_equal(_check(x, ref, np.zeros(2, np.int64), rules, values), [[0.]])


@pytest.mark.parametrize("depth", range(1, 11))
def test_random_forests_against_all_group_coalitions(depth):
    rng = np.random.default_rng(243010 + depth)
    n = (1 << depth) - 1
    x = rng.integers(256, size=(9, 8), dtype=np.uint8)
    ref = x[2].copy()
    rules = np.empty((5, n, 5), np.int32)
    rules[:, :, (0, 2)] = rng.integers(7, size=(5, n, 2))
    rules[:, :, (1, 3)] = rng.integers(255, size=(5, n, 2))
    rules[:, :, 4] = rng.integers(16, size=(5, n))
    rules[0, :, 4] = 6  # full-depth XOR tree
    rules[1, :, 4] = 12
    rules[1, :, 2] = rules[1, :, 0]
    rules[2, rng.random(n) < .24, :] = -1
    rules[3, 0, :] = -1
    rules[4, :, 4] = rng.choice([8, 14, 9], size=n)
    values = rng.normal(size=(5, 2*n+1))
    for groups in (np.array([2, 0, 1, 2, 1, 3, 0, 4]), np.arange(8)):
        phi = _check(x, ref, groups, rules, values)
        np.testing.assert_array_equal(phi[:, -1], 0.)  # unused column
        np.testing.assert_array_equal(phi[2], 0.)


def test_repeated_cuts_across_nodes_and_groups_with_opposite_directions():
    rules = np.array([[
        [0, 12, 1, 47, 6], [2, 18, 3, 250, 1], [1, 64, 4, 112, 8],
        [0, 48, 0, 126, 6], [3, 32, 1, 36, 9], [4, 8, 0, 7, 11], [2, 0, 2, 0, 12],
    ]], np.int32)
    values = np.arange(15, dtype=float)[None, :]**2
    x = np.array(list(product((0, 48, 255), repeat=5)), np.uint8)
    ref = np.array([12, 130, 100, 54, 255], np.uint8)
    groups = np.array([1, 2, 1, 0, 2], np.int64)
    before = [arr.copy() for arr in (x, ref, groups, rules, values)]
    actual = _check(x, ref, groups, rules, values)
    np.testing.assert_array_equal(actual, explain_bins(x, ref, groups, rules, values)[1])
    for arr, old in zip((x, ref, groups, rules, values), before, strict=True):
        np.testing.assert_array_equal(arr, old)


def test_maximum_stack_20_active_groups_and_many_dummies():
    # Only the all-right chain survives. Each predicate requires two players
    # and every other leaf is constant. The whole game has 200 players.
    depth, p = 10, 200
    n = (1 << depth) - 1
    rules = np.full((1, n, 5), -1, np.int32)
    values = np.full((1, 2*n+1), 10.)
    for j in range(depth):
        rules[0, 2**(j+1)-2] = [2*j, 0, 2*j+1, 0, 8]
    values[0, -1] = 15.
    x = np.ones((2, p), np.uint8)
    x[1, 19] = 0
    base, phi = explain_bins(x, np.zeros(p, np.uint8), np.arange(p), rules, values)
    assert base == 10.
    np.testing.assert_allclose(phi[0, :20], .25)
    np.testing.assert_array_equal(phi[0, 20:], 0.)
    np.testing.assert_array_equal(phi[1], 0.)


def test_empty_batch_no_trees_and_root_leaf():
    rules = np.full((1, 7, 5), -1, np.int32)
    rules[0, 1:, :] = 9999  # no valid rules in unused heap storage
    values = np.full((1, 15), np.nan)
    values[0, 0] = 3.75
    x = np.zeros((4, 2), np.uint8)
    _check(x, x[0], np.arange(2), rules, values)
    _check(x[:0], x[0], np.arange(2), rules, values)
    _check(x, x[0], np.arange(2), rules[:0], values[:0])


def test_checks_before_indexing_the_heap():
    x = np.zeros((4, 2), np.uint8)
    args = [x, x[0], np.arange(2), np.zeros((1, 1, 5), np.int32), np.zeros((1, 3))]
    for j, bad in [
        (1, x[0, :1]), (2, np.array([0, 2])), (2, np.array([1., 0.])),
        (3, np.zeros((1, 2, 5), np.int32)), (3, np.zeros((1, 2047, 5), np.int32)),
        (3, np.array([[[0, 0, 1, 0, 16]]], np.int32)),
        (3, np.array([[[0, 0, 2, 7, 3]]], np.int32)), (4, np.ones((1, 2))),
    ]:
        with pytest.raises(ValueError):
            explain_bins(*args[:j], bad, *args[j+1:])
