"""Synthetic vector trees checked against all original-field coalitions."""

from math import comb

import numpy as np
import pytest

from boostpaths.crest_paths.credits import credits


def _predict(x, rules, values):
    out = np.zeros((len(x), values.shape[2]))
    for i, row in enumerate(x):
        for tree, leaves in zip(rules, values, strict=True):
            node = 0
            while node < len(tree) and tree[node, 0] >= 0:
                j, cut = tree[node, :2]
                node = 2*node + 1 + int(row[j] > cut)
            out[i] += leaves[node]
    return out


def _oracle(x, ref, fields, rules, values, m):
    game = []
    for mask in range(1 << m):
        hybrid = np.where((mask >> fields) & 1, x, ref)
        game.append(_predict(hybrid, rules, values))
    result = np.zeros((len(x), m, values.shape[-1]))
    for j in range(m):
        for mask in range(1 << m):
            if not (mask >> j) & 1:
                w = 1 / (m * comb(m-1, mask.bit_count()))
                result[:, j] += w*(game[mask | (1 << j)] - game[mask])
    return game[0][0], result, game[-1]


@pytest.mark.parametrize("depth,q", [(1, 1), (4, 3), (10, 25)])
def test_exhaustive_multiple_trees_repeated_fields_and_early_leaves(depth, q):
    rng = np.random.default_rng(260011+depth)
    m = 5
    fields = np.array([3, 0, 0, 1, 2, 1, 3], np.int64)
    x = rng.integers(8, size=(9, len(fields)), dtype=np.uint8)
    slots = (1 << depth)-1
    col = rng.integers(len(fields), size=(5, slots), dtype=np.int32)
    cut = rng.integers(7, size=(5, slots), dtype=np.int32)
    rules = np.stack([col, cut, col, cut, np.full_like(col, 12)], axis=-1)
    rules[1, rng.random(slots) < .25] = -1
    rules[2, 0] = -1
    values = rng.normal(size=(5, 2*slots+1, q))
    for ref in x[:3]:
        base, phi = credits(x, ref, fields, rules, values, m)
        origin, expected, actual = _oracle(x, ref, fields, rules, values, m)
        assert base.dtype == phi.dtype == np.float64
        np.testing.assert_array_equal(base, origin)
        np.testing.assert_allclose(phi, expected, atol=1.e-12, rtol=1.e-12)
        np.testing.assert_allclose(base + phi.sum(axis=1), actual, atol=1.e-12)
        np.testing.assert_array_equal(phi[:, -1], 0.)
        np.testing.assert_array_equal(phi[(x == ref).all(axis=1)], 0.)


def test_two_columns_of_one_field_cannot_choose_opposite_coalitions():
    # Column 1 moves in the opposite direction. Two of four leaves are
    # unreachable when both columns switch together.
    rules = np.array([[[0, 254, 0, 254, 12], [1, 0, 1, 0, 12], [1, 0, 1, 0, 12]]], np.int32)
    values = np.full((1, 7, 2), 1.e15)
    values[0, 4], values[0, 5] = [1., 5.], [3., 2.]
    base, phi = credits([[255, 0]], [254, 1], [1, 1], rules, values, 3)
    np.testing.assert_array_equal(base, [1., 5.])
    np.testing.assert_array_equal(phi, [[[0., 0.], [2., -3.], [0., 0.]]])


def test_depth_ten_unanimity_and_constant_shift():
    slots = (1 << 10)-1
    rules = np.full((1, slots, 5), -1, np.int32)
    node = 0
    for j in range(10):
        rules[0, node] = j, 0, j, 0, 12
        node = 2*node + 2
    values = np.full((1, 2*slots+1, 3), 2.**40)
    delta = np.array([10., 0., -5.])
    values[0, node] += delta
    x = np.ones((1, 10), np.uint8)
    base, phi = credits(x, np.zeros(10, np.uint8), np.arange(10), rules, values, 10)
    np.testing.assert_array_equal(base, 2.**40)
    np.testing.assert_allclose(phi, np.broadcast_to(delta/10, phi.shape), atol=1.e-14)


def test_empty_batch_and_empty_forest():
    rules = np.full((1, 1, 5), -1, np.int32)
    values = np.ones((1, 3, 2))
    base, phi = credits(np.empty((0, 1), np.uint8), [0], [1], rules, values, 2)
    np.testing.assert_array_equal(base, [1., 1.])
    assert phi.shape == (0, 2, 2)
    base, phi = credits([[1]], [0], [1], rules[:0], values[:0], 2)
    np.testing.assert_array_equal(base, 0.)
    np.testing.assert_array_equal(phi, 0.)


@pytest.mark.parametrize("bad", [
    dict(n_fields=0), dict(n_fields=True), dict(n_fields=1.5), dict(fields=[-1]),
    dict(fields=[2]), dict(fields=[[0]]), dict(fields=[.1]), dict(ref=[0, 1]),
    dict(x=[1]), dict(ref=[256]), dict(x=[[-1]]), dict(x=[[1.]]),
    dict(values=[[1., 2., 3.]]), dict(values=np.empty((1, 3, 0))),
    dict(values=[[[0.], [np.nan], [1.]]]), dict(rules=np.zeros((1, 2, 5), np.int32)),
    dict(rules=np.zeros((1, 1, 4), np.int32)), dict(rules=[[[-2, 0, -2, 0, 12]]]),
    dict(rules=[[[1, 0, 1, 0, 12]]]), dict(rules=[[[0, -1, 0, -1, 12]]]),
    dict(rules=[[[0, 255, 0, 255, 12]]]), dict(rules=[[[0, 0, 0, 1, 12]]]),
    dict(rules=[[[0, 0, 0, 0, 6]]]), dict(rules=[[[2**32, 0, 2**32, 0, 12]]]),
])
def test_invalid_inputs(bad):
    args = dict(x=[[1]], ref=[0], fields=[0], rules=[[[0, 0, 0, 0, 12]]],
                values=[[[0.], [1.], [2.]]], n_fields=2)
    with pytest.raises(ValueError):
        credits(**{**args, **bad})
