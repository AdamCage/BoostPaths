"""Synthetic direct stopping, compilation and the single-edge credit formula."""
from copy import copy
from math import comb
from types import SimpleNamespace

import numpy as np
import pytest

from boostpaths.canopy_paths.explain import explain_bins
from boostpaths.crest_paths import basis
from boostpaths.crest_paths.credits import credits


def _forest():
    fields = np.array([2, 2, 0, 1, 3, 4], np.int64)
    rules = np.full((3, 31, 5), -1, np.int32)
    # Two distinct codes of field 2 occur both consecutively and at a distance.
    for t, cols in enumerate(((0, 1, 2, 3, 4), (5, 0, 3, 1, 4))):
        for depth, j in enumerate(cols):
            rules[t, 2**depth-1:2**(depth+1)-1] = (j, 0, j, 0, 12)
    rules[2, 0] = (2, 0, 2, 0, 12)
    rules[2, 1] = (3, 0, 3, 0, 12)  # Its right sibling terminates early.
    return SimpleNamespace(
        rules_=rules, values_=np.random.default_rng(260).normal(size=(3, 63)), intercept_=.73,
        n_estimators_=3, parents_=np.column_stack((fields, fields)), groups_=np.arange(5),
        classes_=np.array([0, 1]), thresholds_=tuple(np.array([.5]) for _ in fields))


def _direct(model, x, rank, limits):
    """Split only while the next predicate is affordable, without expanding leaves."""
    out = np.full((len(x), len(limits)), model.intercept_)
    for i, row in enumerate(x):
        for j, (r, h) in enumerate(limits):
            for tree, values in zip(model.rules_, model.values_, strict=True):
                node, seen = 0, set()
                while node < len(tree) and tree[node, 0] >= 0:
                    col, cut = tree[node, :2]
                    field = model.parents_[col, 0]
                    seen.add(field)
                    if rank[field] > r or len(seen) > h:
                        break
                    node = 2*node+1+int(row[col] > cut)
                out[i, j] += values[node]
    return out


def test_rectangles_and_priority_by_retained_jump_energy():
    np.testing.assert_array_equal(basis.budgets(1, 8), [[1, 1]])
    np.testing.assert_array_equal(basis.budgets(5, 4), [
        [1, 1], [2, 1], [2, 2], [4, 1], [4, 2], [4, 3], [4, 4],
        [5, 1], [5, 2], [5, 3], [5, 4]])
    np.testing.assert_array_equal(basis.budgets(4, 1), [[1, 1], [2, 1], [4, 1]])
    a, b = _forest(), _forest()
    a.learning_rate, b.learning_rate = .5, .25
    for model, cols, added in [(a, [0, 1, 2, 3, 4], [4, 2, 2, 2, 3]), (b, [2, 3, 5], [16, 4, 1])]:
        model.levels_ = np.zeros((3, 5, 9))
        used = model.levels_[0, :len(cols)]
        used[:, 0], used[:, 1], used[:, 7] = 1, cols, added
        model.levels_[1, 0, 7] = 1000.  # No split here.
        model.levels_[:, :, 6] = 1.e6  # Prior history.
    rank, mass = basis.priority([a, b])
    np.testing.assert_array_equal(mass, [1.5, .75, 1.5, .75, .0625])
    np.testing.assert_array_equal(rank, [1, 3, 2, 4, 5])
    b.parents_[0, 0] = 1
    with pytest.raises(ValueError, match="one-field"):
        basis.priority([a, b])


def test_direct_stopping_on_all_binary_inputs_and_weighted_field_games():
    model = _forest()
    fields = model.parents_[:, 0].copy()
    rank = np.array([2, 3, 1, 5, 4])
    limits = basis.budgets(5, 5)
    bits = 1 << np.arange(len(fields))
    x = ((np.arange(2**len(fields))[:, None] & bits) > 0).astype(np.uint8)
    direct = _direct(model, x, rank, limits)
    paths = basis.expansion(model.rules_, model.values_, fields, rank, limits)
    raw = basis.vector_predict(x, model.intercept_, model.rules_, paths)
    np.testing.assert_array_equal(raw, direct)
    # A rank-one budget permits both leading tests of field 2 on tree zero.
    np.testing.assert_array_equal(paths[0, 3:7, 0], model.values_[0, 3:7])
    np.testing.assert_array_equal(paths[0, 7:15, 0], np.repeat(model.values_[0, 3:7], 2))
    ref = x[13]
    base, phi = credits(x, ref, fields, model.rules_, paths, len(rank))
    np.testing.assert_allclose(base+model.intercept_, direct[13], atol=1.e-13)
    # The binary input table contains every hybrid, including repeated columns.
    games = [direct[np.where((s >> fields) & 1, x, ref) @ bits] for s in range(32)]
    expected = np.zeros_like(phi)
    for j in range(5):
        for s in range(32):
            if not (s >> j) & 1:
                expected[:, j] += (games[s | (1 << j)]-games[s])/(5*comb(4, s.bit_count()))
    np.testing.assert_allclose(phi, expected, atol=1.e-13)
    for j, (r, _) in enumerate(limits):
        np.testing.assert_array_equal(phi[:, rank > r, j], 0.)

    center = direct[:21].mean(axis=0)
    q = len(limits)
    for w in (np.zeros(q), np.eye(q)[-1], np.linspace(.05, .25, q)):
        shift = center[-1]-.31-center @ w
        compiled = basis.compile_path(model, paths, w, shift)
        fitted = _direct(compiled, x, rank, limits[-1:])[:, 0]
        np.testing.assert_allclose(fitted, center[-1]-.31+(direct-center) @ w, atol=1.e-13)
        origin, effects = explain_bins(x, ref, fields, compiled.rules_, compiled.values_)
        np.testing.assert_allclose(origin+compiled.intercept_, fitted[13], atol=1.e-13)
        np.testing.assert_allclose(effects, expected @ w, atol=1.e-13)


def test_merge_unequal_prefixes_and_reject_mismatch():
    long = _forest()
    short = copy(long)
    short.n_estimators_, short.rules_, short.intercept_ = 1, long.rules_[:1].copy(), -.2
    short.values_ = 1.-2*long.values_[:1]
    saved = long.values_.copy()
    for a, b in ((short, long), (long, short)):
        result = basis.merge(a, b)
        assert result.n_estimators_ == 3 and result.intercept_ == (long.intercept_+short.intercept_)/2
        np.testing.assert_array_equal(result.values_[:1], (saved[:1]+short.values_)/2)
        np.testing.assert_array_equal(result.values_[1:], saved[1:]/2)
        np.testing.assert_array_equal(long.values_, saved)
    short.rules_[0, 0, 0] += 1
    with pytest.raises(ValueError, match="Incompatible"):
        basis.merge(short, long)
    for weights, shift in (([-.1], 0.), ([np.inf], 0.), ([.5], np.nan)):
        with pytest.raises(ValueError, match="finite"):
            basis.compile_path(long, saved[..., None], np.array(weights), shift)


def test_sharp_absolute_credit_of_a_single_edge():
    # A unit edge indicator. u fields must take the query and v the reference.
    m = 7
    x, ref = np.ones((1, m), np.uint8), np.zeros(m, np.uint8)
    masks = np.arange(2**m)
    membership = ((masks[:, None] >> np.arange(m)) & 1).astype(bool)
    weights = np.array([1/(m*comb(m-1, s.bit_count())) if s+1 < 2**m else 0. for s in range(2**m)])
    for u in range(m+1):
        for v in range(m+1-u):
            rules = np.full((1, 2**m-1, 5), -1, np.int32)
            node = 0
            for j in range(u+v):
                rules[0, node] = (j, 0, j, 0, 12)
                node = 2*node+1+int(j < u)
            values = np.zeros((1, 2**(m+1)-1, 1))
            values[0, node, 0] = 1.
            _, phi = credits(x, ref, np.arange(m), rules, values, m)
            c = comb(u+v, u)
            expected = np.zeros(m)
            if u:
                expected[:u] = 1/(u*c)
            if v:
                expected[u:u+v] = -1/(v*c)
            game = (membership[:, :u].all(1) & ~membership[:, u:u+v].any(1)).astype(float)
            oracle = [weights @ (game[masks | (1 << j)]-game) for j in range(m)]
            np.testing.assert_allclose(oracle, expected, atol=1.e-14)
            np.testing.assert_allclose(phi[0, :, 0], expected, atol=1.e-14)
            assert np.abs(phi).sum() == pytest.approx((int(u > 0)+int(v > 0))/c)
            assert np.abs(phi).sum() <= 1.+1.e-14

    # An impossible edge requires the same field first present, then absent.
    rules = np.array([[[0, 0, 0, 0, 12], [-1]*5, [1, 0, 1, 0, 12]]], np.int32)
    values = np.zeros((1, 7, 1))
    values[0, 5, 0] = 1.
    base, phi = credits(x, ref, np.zeros(m, np.int64), rules, values, 1)
    np.testing.assert_array_equal(base, 0.)
    np.testing.assert_array_equal(phi, 0.)
