"""Exhaustive original-field games for single- and two-field encoded splits."""

from itertools import product
from math import comb

import numpy as np
import pytest

from boostpaths.canopy_paths.explain import explain_bins as singleton
from boostpaths.loom_paths.explain import explain_bins


def _value(x, rules, values):
    out = np.zeros(len(x))
    for i, row in enumerate(x):
        for tree, leaves in zip(rules, values, strict=True):
            node = 0
            while node < len(tree) and tree[node, 0] != -1:
                col, cut = tree[node, :2]
                node = 2 * node + 1 + int(row[col] > cut)
            out[i] += leaves[node]
    return out


def _oracle(game, m):
    result = np.zeros((len(game[0]), m))
    for field in range(m):
        bit = 1 << field
        for mask in range(1 << m):
            if not mask & bit:
                weight = 1 / (m * comb(m-1, mask.bit_count()))
                result[:, field] += weight * (game[mask | bit] - game[mask])
    return result


def test_all_truth_tables_and_mixed_only_effect():
    rules = np.array([[[0, 0, 0, 0, 12]]], np.int32)
    values = np.array([[0., 2., 8.]])
    for r, m01, m10, x in product((0, 1), repeat=4):
        base, phi = explain_bins([[x]], [r], [[m01]], [[m10]], [[0, 1]], rules, values, 2)
        game = [np.array([2. + 6. * b]) for b in (r, m10, m01, x)]
        assert base == game[0][0]
        np.testing.assert_array_equal(phi, _oracle(game, 2))
        if (r, m01, m10, x) == (0, 0, 1, 0):
            np.testing.assert_array_equal(phi, [[3., -3.]])


def _forest(rng, depth, width):
    n = 2**depth - 1
    columns = rng.integers(width, size=(5, n), dtype=np.int32)
    cuts = rng.integers(7, size=(5, n), dtype=np.int32)
    rules = np.stack((columns, cuts, columns, cuts, np.full_like(columns, 12)), axis=-1)
    rules[1, rng.random(n) < 0.25] = -1
    rules[2, 0] = -1
    return rules, rng.normal(size=(5, 2*n + 1))


@pytest.mark.parametrize("depth", [2, 5, 10])
def test_raw_hybrids_repeated_dependencies_and_multiple_references(depth):
    rng = np.random.default_rng(257011 + depth)
    # Reversed keys, overlapping pairs, repeated keys and a dummy player.
    parents = np.array([[0, 1], [1, 0], [1, 2], [1, 1], [0, 1], [3, 0], [2, 2]])
    u, v = parents.T
    m = 5
    raw = rng.integers(8, size=(7, m))
    rules, values = _forest(rng, depth, len(parents))

    def encode(first, second):
        return ((first[..., u] * (1 + second[..., v]) + 3 * second[..., v]
                 + np.arange(len(parents))) % 8).astype(np.uint8)

    x = encode(raw, raw)
    credits, exact = [], []
    for ref in raw[:3]:
        r = encode(ref, ref)
        base, phi = explain_bins(x, r, encode(ref, raw), encode(raw, ref), parents, rules, values, m)
        game = []
        for mask in range(1 << m):
            hybrid = np.where(((mask >> np.arange(m)) & 1) == 1, raw, ref)
            game.append(_value(encode(hybrid, hybrid), rules, values))
        truth = _oracle(game, m)
        assert base == game[0][0]
        np.testing.assert_allclose(phi, truth, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(base + phi.sum(axis=1), game[-1], atol=1e-12)
        np.testing.assert_array_equal(phi[:, -1], 0.)
        credits.append(phi)
        exact.append(truth)
    np.testing.assert_allclose(np.mean(credits, axis=0), np.mean(exact, axis=0), atol=1e-12)


def test_singleton_equivalence_including_repeated_ids():
    rng = np.random.default_rng(257)
    groups = np.array([0, 1, 2, 1, 0, 3])
    parents = np.column_stack((groups, groups))
    rules, values = _forest(rng, 6, len(groups))
    x = rng.integers(8, size=(18, len(groups)), dtype=np.uint8)
    ignored = np.full(x.shape, -1)
    for ref in x[:3]:
        base, phi = explain_bins(x, ref, ignored, ignored, parents, rules, values, 4)
        expected, truth = singleton(x, ref, groups, rules, values)
        assert base == expected
        np.testing.assert_array_equal(phi, truth)


def test_depth_ten_can_bind_twenty_different_fields():
    # The all-present coalition alone gets one. A player's credit is 1/20.
    n = 2**10 - 1
    rules = np.full((1, n, 5), -1, dtype=np.int32)
    node = 0
    for col in range(10):
        rules[0, node] = (col, 0, col, 0, 12)
        node = 2 * node + 2
    values = np.zeros((1, 2*n + 1))
    values[0, node] = 1.
    x = np.ones((1, 10), dtype=np.uint8)
    other = np.zeros_like(x)
    base, phi = explain_bins(x, other[0], other, other, np.arange(20).reshape(-1, 2),
                             rules, values, 20)
    assert base == 0.
    np.testing.assert_allclose(phi, np.full((1, 20), 0.05), atol=1e-15)


@pytest.mark.parametrize("bad", [
    dict(n_fields=0), dict(n_fields=True), dict(parents=[[0, -1]]), dict(parents=[[0, 2]]),
    dict(parents=[[0., 1.]]), dict(parents=[0]), dict(ref=[0, 1]), dict(x=[[-1]]),
    dict(mixed01=[[256]]), dict(mixed10=[[]]), dict(values=[[1., 2.]]),
    dict(rules=[[[-2, 0, -2, 0, 12]]]), dict(rules=[[[1, 0, 1, 0, 12]]]),
    dict(rules=[[[0, -1, 0, -1, 12]]]), dict(rules=[[[0, 255, 0, 255, 12]]]),
    dict(rules=[[[0, 0, 0, 1, 12]]]), dict(rules=[[[0, 0, 0, 0, 6]]]),
])
def test_invalid_addresses_and_shapes(bad):
    args = dict(x=[[1]], ref=[0], mixed01=[[1]], mixed10=[[0]], parents=[[0, 1]],
                rules=[[[0, 0, 0, 0, 12]]], values=[[0., 1., 2.]], n_fields=2)
    with pytest.raises(ValueError):
        explain_bins(**{**args, **bad})
