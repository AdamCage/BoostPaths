"""Verify LoomBoost's training exclusions and deployment features by direct row filters."""
from itertools import product
from math import log, log1p

import numpy as np
import pytest

from boostpaths.loom_paths.encoding import SupportEncoder


def _sample():
    # Twelve large keys, three small ones. Eight combinations out of every
    # twelve are observed. Each observed key pair has two distinct profiles.
    x = np.array([(a, b, z) for a, b, z in product(range(12), range(3), range(2))
                  if b != (a+2) % 3])
    y = ((3*x[:, 0]+x[:, 1]+x[:, 2]) % 5 < 2).astype(int)
    return np.vstack((x, x[:5], x[:2])), np.r_[y, 1-y[:5], y[:2]]


def _odds(y, keep, match):
    p = (int(y[keep].sum())+.5)/(int(keep.sum())+1)
    values = y[keep & match]
    if not len(values):
        return 0.
    q = (int(values.sum())+10*p)/(len(values)+10)
    return log(q/(1-q))-log(p/(1-p))


def _oracle(row, x, y, keep_counts, keep_labels, targets):
    a = x[:, 0] == row[0]
    b = x[:, 1] == row[1]
    left = int((a & keep_counts).sum())
    right = int((b & keep_counts).sum())
    pair = int((a & b & keep_counts).sum())
    expected = left*right/max(1, int(keep_counts.sum()))
    values = [*row, _odds(y, keep_labels, a), log1p(left),
              *(np.arange(3) == row[1]), log1p(pair), log1p(pair)-log1p(expected)]
    if targets:
        values.append(_odds(y, keep_labels, a & b))
    return values


@pytest.mark.parametrize("targets", [False, True])
def test_training_counts_exclude_profile_and_targets_exclude_fold(targets):
    x, y = _sample()
    encoder = SupportEncoder(pair_targets=targets)
    train = encoder.fit_transform(x, y, [0, 1, 2], [1, 0])
    assert encoder.offset_ == 8 and list(encoder.pairs_) == [(0, 1)]
    assert encoder.pairs_[0, 1][-1] == 24
    np.testing.assert_array_equal(encoder.parents_[8:], [[0, 1]]*(2+int(targets)))
    for i, row in enumerate(x):
        outside = (x != row).any(axis=1)
        other_folds = encoder.fold_ids_ != encoder.fold_ids_[i]
        assert not other_folds[~outside].any()
        expected = _oracle(row, x, y, outside, other_folds, targets)
        np.testing.assert_allclose(train[i], expected, atol=1e-14)
    np.testing.assert_array_equal(train[:5], train[-7:-2])
    np.testing.assert_array_equal(train[:2], train[-2:])
    # Two unseen constituents, then an unseen pair with two known constituents.
    query = np.vstack(([-1, 1, 0], [1, 5, 0], [0, 2, 0], [100, 10, 0], x))
    full = encoder.transform(query)
    keep = np.ones(len(x), bool)
    for i, row in enumerate(query):
        np.testing.assert_allclose(full[i], _oracle(row, x, y, keep, keep, targets), atol=1e-14)
    np.testing.assert_array_equal(full[[0, 1, 3], 8:], 0.)
    assert full[2, 8] == 0. and full[2, 9] < 0.
    assert train[0, 8] < full[4, 8]
    np.testing.assert_array_equal(encoder.transform(query[:2]), full[:2])


def test_label_flip_and_row_permutation_invariance():
    x, y = _sample()
    encoder = SupportEncoder(pair_targets=True)
    train = encoder.fit_transform(x, y, [0, 1, 2], [0, 1])
    folds = encoder.fold_ids_
    np.testing.assert_array_equal(np.sort(np.bincount(folds[:48])), [9, 9, 10, 10, 10])
    for i in range(5):
        held = folds == i
        changed = np.where(held, 1-y, y)
        other = SupportEncoder(pair_targets=True)
        z = other.fit_transform(x, changed, [0, 1, 2], [1, 0])
        np.testing.assert_array_equal(other.fold_ids_, folds)
        np.testing.assert_array_equal(z[held], train[held])
        np.testing.assert_array_equal(z[:, [4, 8, 9]], train[:, [4, 8, 9]])
        assert np.any(z[~held, 3] != train[~held, 3])
    perm = np.random.default_rng(42).permutation(len(y))
    other = SupportEncoder(pair_targets=True)
    z = other.fit_transform(x[perm], y[perm], [0, 1, 2], [1, 0])
    np.testing.assert_array_equal(other.fold_ids_, folds[perm])
    np.testing.assert_array_equal(z, train[perm])
    np.testing.assert_array_equal(other.transform(x), encoder.transform(x))


@pytest.mark.parametrize("n, limit", [(63, 7), (64, 8), (4225, 64)])
def test_indicator_threshold_and_cap(n, limit):
    i = np.arange(n)
    x = np.column_stack((i % limit, i % (limit+1), i))
    enc = SupportEncoder(max_pairs=0)
    z = enc.fit_transform(x, i % 2, [0, 1, 2], [0, 1])
    assert enc.singles_[0] is None and enc.singles_[1] is not None
    assert z.shape == (n, 3+limit+2)
    np.testing.assert_array_equal(z[:, 3:3+limit], np.eye(limit)[x[:, 0]])
    np.testing.assert_array_equal(enc.transform([[-1, -1, 0]])[:, 3:], 0.)


def _screen(x, cats, limit=18, groups=None):
    enc = SupportEncoder(max_pairs=limit)
    if groups is None:
        groups = np.arange(x.shape[1])
    enc.fit_transform(x, np.arange(len(x)) % 2, groups, cats)
    return [(pair, data[-1]) for pair, data in enc.pairs_.items()]


def test_rank_by_repeated_cells_then_field_id_and_cap():
    x = np.array(list(product(range(3), range(3), range(4))))
    expected = [((0, 2), 12), ((1, 2), 12), ((0, 1), 9)]
    for limit in (0, 1, 2, 3, 18):
        assert _screen(x, [2, 1, 0], limit) == expected[:limit]
    # Cardinality 6 equals floor(sqrt(48)) and fails the strict test.
    x = np.array(list(product(range(3), range(4), range(2), range(2))))
    assert _screen(x, [0, 1, 2]) == [((0, 1), 12), ((1, 2), 8)]
    # Multiple columns representing one field are ineligible for pair search.
    assert _screen(x, [0, 1, 2], groups=[0, 1, 2, 1]) == []


def test_duplicate_rows_do_not_make_a_cell_repeated():
    x = np.array(list(product(range(4), range(4), [0])))
    repeated = np.repeat(x, 2, axis=0)
    assert _screen(repeated, [0, 1]) == []
    repeated[-1, 2] = 1
    assert _screen(repeated, [0, 1]) == [((0, 1), 1)]
    # Joint cardinality must exceed *each* constituent's cardinality.
    dependent = np.array([[i, i % 3, z] for i, z in product(range(8), range(2))])
    assert _screen(dependent, [0, 1]) == []
    binary = np.array(list(product(range(2), repeat=3)))
    assert _screen(binary, [0, 1]) == []


def test_mixed_pair_blocks_match_raw_recomputation_for_each_pair():
    x = np.array(list(product(range(3), range(3), range(4))))
    enc = SupportEncoder(pair_targets=True)
    enc.fit_transform(x, np.arange(len(x)) % 3 == 0, [0, 1, 2], [0, 1, 2])
    ref = x[5]
    query = np.vstack((x, [99, 2, -1]))
    left, right = enc.mixed(query, ref)
    assert left.shape == right.shape == (len(query), 9)
    for j, (a, b) in enumerate(enc.pairs_):
        ix = slice(3*j, 3*j+3)
        for field, block in ((a, left), (b, right)):
            raw = query.copy()
            raw[:, field] = ref[field]
            expected = enc.transform(raw)[:, enc.offset_:]
            np.testing.assert_array_equal(block[:, ix], expected[:, ix])
