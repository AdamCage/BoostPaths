"""Independent partition, address and grouped-game checks for the parity branch."""

from itertools import product
from math import comb

import numpy as np
import pytest

from boostpaths.collision_paths.branch import collapse, expand, grow
from boostpaths.fast_routes import CompiledAligned
from boostpaths.fork_table import ForkTableBoost, coordinates
from boostpaths.lattice_paths import search
from boostpaths.lattice_paths.table import pack


def _cube(p):
    return np.array(list(product((0, 1), repeat=p)), np.uint8)


def _split(parents, bit, g, h, ridge):
    # Each parent is a list of positions in the subsample, with no address codes.
    result = []
    split = False
    score = 0.
    for parent in parents:
        left, right = parent[~bit[parent]], parent[bit[parent]]
        if min(h[left].sum(), h[right].sum()) > 1.e-10:
            split = True
        for child in (left, right):
            if len(child):
                result.append(child)
                score += g[child].sum() ** 2 / (ridge + h[child].sum())
    return (score if split else -1.), result


def _oracle(x, sizes, cols, rows, g, h, ridge, fields, cuts, fold):
    sample = x[:, rows].T
    mask = sample[:, fields] > cuts
    parity = mask.sum(axis=1) % 2 == 1
    parents = [np.arange(len(rows))]
    selected, depth = [], -1
    while len(selected) < 6:
        best, axis = -1., None
        for j in cols:
            for a in range(sizes[j] - 1):
                score, children = _split(parents, sample[:, j] > a, g, h, ridge)
                if score > best + 1.e-12:
                    best, axis, after = score, (j, a), children
        if depth == -1 and len(fields) and len(selected) + len(fields) <= 6:
            score, children = _split(parents, parity, g, h, ridge)
            if score > best + 1.e-10:
                depth = len(selected)
                selected.extend(zip(fields, cuts, strict=True))
                if fold:
                    parents = children
                else:
                    for bit in mask.T:
                        _, parents = _split(parents, bit, g, h, ridge)
                continue
        if axis is None:
            break
        selected.append(axis)
        parents = after
    return selected, depth


@pytest.mark.parametrize("fold", [False, True])
@pytest.mark.parametrize("k", [2, 3, 4])
def test_direct_subsample_search(k, fold):
    rng = np.random.default_rng(234011 + k)
    sizes = np.array([4, 256, 8, 3, 5, 1, 2, 7])
    fields, cuts = np.array([1, 3, 2, 7])[:k], np.array([129, 1, 3, 1])[:k]
    cols = np.array([4, 0, 5, 6, 3])
    for strength in (0., .3, 1.):
        x = rng.integers(0, sizes, size=(294, len(sizes))).astype(np.uint8).T.copy()
        rows = rng.permutation(x.shape[1])[:201]
        parity = np.prod(1. - 2. * (x[fields][:, rows] > cuts[:, None]), axis=0)
        g = strength * parity + .3 * x[0, rows] - .5 + rng.normal(0., .4, len(rows))
        h = rng.uniform(.03, .25, len(rows))
        args = x, sizes, cols, rows, g, h, 2.7, fields, cuts, fold
        expected, pos = _oracle(*args)
        raw, thresholds, depth = grow(*args)
        assert raw.dtype == thresholds.dtype == np.int64
        assert list(zip(raw, thresholds, strict=True)) == expected
        assert depth == pos


def _binary(k, cols, g, fold):
    x = _cube(len(g).bit_length() - 1).T.copy()
    return grow(x, np.full(len(x), 2), np.array(cols, np.int64), np.arange(len(g)),
                g, np.full(len(g), .25), 3., np.arange(k), np.zeros(k, np.int64), fold)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_continuation_sees_raw_bit_only_when_unfolded(k):
    s = 2. * _cube(k + 2) - 1.
    g = .50 * np.prod(s[:, :k], axis=1) + .20 * s[:, 0] * s[:, k] + .10 * s[:, k + 1]
    for fold in (False, True):
        raw, cuts, depth = _binary(k, [k, k + 1], g, fold)
        assert depth == 0
        np.testing.assert_array_equal(raw, [*range(k), k + int(fold), k + 1 - int(fold)])
        np.testing.assert_array_equal(cuts, np.zeros(k + 2))
        # A feasible global parity also competes when there is no axis candidate.
        raw, _, depth = _binary(k, [], g, fold)
        assert depth == 0 and list(raw) == list(range(k))


@pytest.mark.parametrize("fold", [False, True])
def test_late_winner_capacity_and_ties(fold):
    s = 2. * _cube(7) - 1.
    p = s[:, :4].prod(axis=1)
    for advantage, pos in ((0., 1), (1.e-13, 1), (1.e-8, 0)):
        g = (.25 + advantage) * p + .25 * s[:, 4] + .1 * s[:, 5]
        raw, _, depth = _binary(4, [4, 5], g, fold)
        assert depth == pos
        assert list(raw) == ([4, 0, 1, 2, 3, 5] if pos else [0, 1, 2, 3, 4, 5])
    g = s[:, 4:].sum(axis=1) + .1 * p
    raw, _, depth = _binary(4, [4, 5, 6], g, fold)
    assert depth == -1 and list(raw) == [4, 5, 6]
    # Only half the parents can split, and the block exactly fills the six bits.
    x = _cube(6).T.copy()
    x[0, x[4] == 1] = x[1:4, x[4] == 1].sum(axis=0) % 2
    g = 2. * (2. * x[4] - 1.) + (2. * x[5] - 1.) + .1 * np.prod(2. * x[:4] - 1., axis=0)
    raw, _, depth = grow(x, np.full(6, 2), np.array([4, 5]), np.arange(64), g,
                         np.full(64, .25), 3., np.arange(4), np.zeros(4, np.int64), fold)
    assert depth == 2 and list(raw) == [4, 5, 0, 1, 2, 3]


@pytest.mark.parametrize("fold", [False, True])
def test_full_grid_signal_does_not_count_as_parity_evidence(fold):
    s = 2. * _cube(6) - 1.
    # Raw cells expose the large first main effect. Parity alone cannot.
    # After the first axis the same comparison is repeated, then no room remains.
    g = 2. * s[:, 0] + .4 * s[:, 3] + .3 * s[:, 4] + .2 * s[:, 5]
    raw, _, pos = _binary(4, [3, 4, 5], g, fold)
    assert pos == -1 and list(raw) == [3, 4, 5]


@pytest.mark.parametrize("fold", [False, True])
def test_exact_greedy_control(fold):
    rng = np.random.default_rng(234021)
    sizes = np.array([6, 1, 9, 15, 2, 4])
    x = rng.integers(0, sizes, size=(120, len(sizes))).astype(np.uint8).T.copy()
    rows = rng.permutation(120)[:93]
    for cols in (np.array([1]), np.array([4, 5]), rng.permutation(len(sizes))):
        args = x, sizes, cols, rows, rng.normal(size=93), rng.uniform(.01, .25, 93), 1.5
        expected = search.grow(*args, np.zeros((3, 8)), False)
        for fields in ([], [0, 0], [1, 1]):
            raw, cuts, depth = grow(*args, np.array(fields, np.int64),
                                    np.zeros(len(fields), np.int64), fold)
            assert depth == -1
            np.testing.assert_array_equal(raw, expected[0])
            np.testing.assert_array_equal(cuts, expected[1])


def _index(bits, depth, k):
    digits = [*bits[:depth], sum(bits[depth:depth+k]) % 2, *bits[depth+k:]]
    return int("".join(str(int(v)) for v in digits), 2)


@pytest.mark.parametrize("k", [2, 3, 4])
def test_all_msb_addresses_and_adjoint(k):
    rng = np.random.default_rng(234031)
    for d in range(k, 7):
        for depth in range(d - k + 1):
            addr = [_index(row, depth, k) for row in _cube(d)]
            values = rng.normal(size=1 << (d - k + 1))
            y = expand(values, d, depth, k)
            np.testing.assert_array_equal(y, values[addr])
            g, h = rng.normal(size=1 << d), rng.random(1 << d)
            gc, hc = collapse(g, h, d, depth, k)
            for raw, folded in ((g, gc), (h, hc)):
                np.testing.assert_array_equal(folded, np.bincount(addr, weights=raw))
                np.testing.assert_allclose(raw @ y, folded @ values, atol=1.e-13)


def test_expanded_snapshot_exact_grouped_game():
    bits = _cube(6)
    sizes = np.full(6, 2)
    values = np.arange(16.) ** 2 / 128.
    tree = pack(np.arange(6), np.zeros(6, np.int64), expand(values, 6, 1, 3),
                sizes, coordinates(sizes))
    model = ForkTableBoost()
    model.n_features_in_, model.classes_ = 6, np.arange(2)
    model.weights_, model.center_ = np.array([.5, .25, .125, .0625, .03125, .03125]), np.zeros(6)
    model.estimators_ = [(0., [np.array([.5]) for _ in sizes], sizes, [tree])] * 6
    groups, ref = np.array([0, 1, 1, 2, 0, 3]), bits[45]
    game = np.array([[values[_index(row, 1, 3)] for row in np.where(m & (1 << groups), bits, ref)]
                     for m in range(16)])
    exact = np.zeros((len(bits), 4))
    for j in range(4):
        for m in range(16):
            if not m & (1 << j):
                exact[:, j] += (game[m | (1 << j)] - game[m]) / (4 * comb(3, m.bit_count()))
    for estimator in (model, CompiledAligned().capture(model)):
        np.testing.assert_array_equal(estimator.decision_function(bits), game[-1])
        base, phi = estimator.explain(bits, reference=ref, groups=groups)
        np.testing.assert_allclose(base, game[0], atol=1.e-13, rtol=0.)
        np.testing.assert_allclose(phi, exact, atol=1.e-13, rtol=0.)


def test_reject_invalid_addresses():
    for d, pos, k in ((7, 0, 3), (3, 2, 2), (3, -1, 2), (3, 0, 1)):
        with pytest.raises(ValueError):
            expand(np.zeros(1 << (d-k+1)), d, pos, k)
        with pytest.raises(ValueError):
            collapse(np.zeros(1 << d), np.zeros(1 << d), d, pos, k)
    with pytest.raises(ValueError):
        expand(np.zeros(4), 4, 0, 2)
    with pytest.raises(ValueError):
        collapse(np.zeros(16), np.zeros(8), 4, 0, 2)
