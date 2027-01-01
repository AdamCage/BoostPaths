"""Direct count oracles and leakage checks for the study 256 encoder."""

import math

import numpy as np
import pytest

from boostpaths.offset_paths.encoding import FieldEncoder


def _data():
    # Field 1 uses two indicators, field 3 is binary, field 2 is numeric.
    i = np.arange(37)
    x = np.column_stack((i % 5, i % 2, i, 1 - i % 2, i % 2, 2 * (i % 7)))
    y = (i % 3 == 0).astype(int)
    return x, y, [0, 1, 2, 1, 3, 4], [4, 3, 1, 0]


def _oracle(value, column, y):
    seen = column == value
    n = int(seen.sum())
    if not n:
        return [0.0, 0.0]
    s = y[seen].sum()
    p = (y.sum() + 0.5) / (len(y) + 1)
    q = (s + 10 * p) / (n + 10)
    return [math.log(q / (1 - q)) - math.log(p / (1 - p)), math.log1p(n)]


def test_training_and_inference_match_independent_counts():
    x, y, groups, cats = _data()
    enc = FieldEncoder()
    z = enc.fit_transform(x, y, groups, cats)
    assert enc.fields_ == [0, 4]
    np.testing.assert_array_equal(enc.groups_, groups + [0, 0, 4, 4])
    np.testing.assert_array_equal(z[:, :x.shape[1]], x)
    assert z.shape == (len(x), x.shape[1] + 4)
    assert np.isfinite(z).all()
    full = enc.transform(x)
    np.testing.assert_array_equal(full[:, :x.shape[1]], x)
    for i, row in enumerate(x):
        fit = enc.fold_ids_ != enc.fold_ids_[i]
        for col, pos in ((0, 6), (5, 8)):
            expected = _oracle(row[col], x[fit, col], y[fit])
            np.testing.assert_allclose(z[i, pos:pos + 2], expected, atol=1e-14)
            expected = _oracle(row[col], x[:, col], y)
            np.testing.assert_allclose(full[i, pos:pos + 2], expected, atol=1e-14)


def test_duplicate_profiles_and_labels_of_held_fold():
    x, y, groups, cats = _data()
    x = np.vstack((x, x[:8], x[:3]))
    y = np.concatenate((y, 1 - y[:8], y[:3]))
    enc = FieldEncoder()
    z = enc.fit_transform(x, y, groups, cats)
    ids = enc.fold_ids_
    np.testing.assert_array_equal(ids[37:45], ids[:8])
    np.testing.assert_array_equal(ids[45:], ids[:3])
    np.testing.assert_array_equal(z[37:45], z[:8])
    np.testing.assert_array_equal(np.sort(np.bincount(ids[:37])), [7, 7, 7, 8, 8])
    for fold in range(5):
        held = ids == fold
        changed = y.copy()
        changed[held] = 1 - changed[held]
        other = FieldEncoder()
        z2 = other.fit_transform(x, changed, groups, cats)
        np.testing.assert_array_equal(other.fold_ids_, ids)
        np.testing.assert_array_equal(z2[held], z[held])
    order = np.random.default_rng(42).permutation(len(y))
    shuffled = FieldEncoder()
    z3 = shuffled.fit_transform(x[order], y[order], groups, cats)
    np.testing.assert_array_equal(shuffled.fold_ids_, ids[order])
    np.testing.assert_array_equal(z3, z[order])


def test_unseen_values_and_one_class_complements():
    # Each category is confined to a single profile. In particular, duplicates
    # cannot reveal their category's prevalence to one another during training.
    x = np.array([[-3], [-3], [0], [4], [4]])
    y = np.array([0, 0, 0, 1, 1])
    enc = FieldEncoder()
    z = enc.fit_transform(x, y, [0], [0])
    assert len(np.unique(enc.fold_ids_)) == 3
    np.testing.assert_array_equal(z[:, 1:], np.zeros((len(z), 2)))
    test = np.array([[-4], [-3], [1], [4], [99]])
    result = enc.transform(test)
    np.testing.assert_array_equal(result[:, 0], test[:, 0])
    np.testing.assert_array_equal(result[[0, 2, 4], 1:], np.zeros((3, 2)))
    np.testing.assert_allclose(result[1, 1:], _oracle(-3, x[:, 0], y))
    np.testing.assert_allclose(result[3, 1:], _oracle(4, x[:, 0], y))
    np.testing.assert_array_equal(enc.transform(test[:2]), result[:2])


@pytest.mark.parametrize("label", [0, 1])
def test_constant_labels_and_no_eligible_fields(label):
    x, y, groups, cats = _data()
    enc = FieldEncoder(n_folds=3)
    y.fill(label)
    z = enc.fit_transform(x, y, groups, cats)
    assert np.isfinite(z).all() and np.isfinite(enc.transform(x)).all()
    for excluded in ([], [1, 3]):
        np.testing.assert_array_equal(enc.fit_transform(x, y, groups, excluded), x)
        np.testing.assert_array_equal(enc.transform(x), x)
        assert enc.fields_ == []
        np.testing.assert_array_equal(enc.groups_, groups)


def test_reject_invalid_data_and_settings():
    x, y, groups, cats = _data()
    enc = FieldEncoder()
    with pytest.raises(ValueError):
        enc.transform(x)
    for kw in (dict(n_folds=1), dict(n_folds=2.5), dict(random_state=-1), dict(random_state=True)):
        with pytest.raises(ValueError):
            FieldEncoder(**kw).fit_transform(x, y, groups, cats)
    for bad_y in (y[:-1], y + 1, y[:, None], np.full(len(y), np.nan)):
        with pytest.raises(ValueError):
            enc.fit_transform(x, bad_y, groups, cats)
    for bad_groups in (groups[:-1], [0, 1, 2, 1, 3, 5], [-1, 0, 1, 2, 3, 4]):
        with pytest.raises(ValueError):
            enc.fit_transform(x, y, bad_groups, cats)
    for bad_cats in ([5], [0, 0], [-1], [1.5], [[1]]):
        with pytest.raises(ValueError):
            enc.fit_transform(x, y, groups, bad_cats)
    enc.fit_transform(x, y, groups, cats)
    for bad_x in (x[:, 0], x[:, :-1], np.full(x.shape, np.inf), np.full(x.shape, np.nan)):
        with pytest.raises(ValueError):
            enc.transform(bad_x)
