"""Leave-group-out isolation and direct dictionary checks for ProfileBoost."""
import json

import numpy as np
import pytest

from boostpaths.profile_paths.offset import crossfit
from boostpaths.strand_paths import atlas


def _data():
    rng = np.random.default_rng(26501)
    ids = np.arange(83)
    group = rng.permutation(np.repeat(ids, 1 + ids % 4))
    a = rng.integers(0, 3, len(ids))[group]
    b = rng.integers(0, 3, len(ids))[group]
    # More than twelve distinct partitions exercises the supervised field screen.
    x = np.column_stack((a, b, rng.integers(0, 4, (len(group), 11)),
                         rng.normal(size=len(group))))
    y = (a == b).astype(np.float64)
    return x, y, list(range(13)), group


def test_grouped_complements_match_fresh_strand_fits():
    x, y, cats, group = _data()
    before = x.copy(), y.copy(), group.copy()
    seed = 193
    signal, fold, records = crossfit(x, y, cats, group, seed)
    assert signal.shape == fold.shape == y.shape and signal.dtype == np.float64
    assert fold.dtype == np.int64 and len(records) == 5
    assert json.loads(json.dumps(records, allow_nan=False)) == records
    labels = np.random.default_rng([seed, 265]).permutation(len(set(group))) % 5
    np.testing.assert_array_equal(fold, labels[group])
    for k in range(5):
        test = np.flatnonzero(labels[group] == k)
        fit = np.flatnonzero(labels[group] != k)
        kept = np.flatnonzero(labels != k)
        index = {v: j for j, v in enumerate(kept)}
        ids = np.array([index[v] for v in group[fit]], dtype=np.int64)
        model = atlas.train(x[fit], y[fit], cats, ids, ("strand",))[0]["strand"]
        center = float(model.predict(x[fit]).sum(axis=1).mean())
        expected = model.predict(x[test]).sum(axis=1) - center
        assert model.terms and np.ptp(expected) > .1
        assert records[k] == dict(fold=k, train=len(fit), groups=len(kept), held=len(test),
                                  terms=len(model.terms), center=center, fallback=False)
        np.testing.assert_allclose(signal[test], expected, atol=1.e-12, rtol=0.)
    for original, after in zip(before, (x, y, group), strict=True):
        np.testing.assert_array_equal(original, after)


def test_held_labels_and_other_held_rows_cannot_influence_offset():
    x, y, cats, group = _data()
    signal, fold, records = crossfit(x, y, cats, group, 0)
    held = fold == 2
    changed = np.where(held, 1. - y, y)
    new, assignment, rerun = crossfit(x, changed, cats, group, 0)
    np.testing.assert_array_equal(assignment, fold)
    np.testing.assert_array_equal(signal[held], new[held])
    assert records[2] == rerun[2] and not np.allclose(signal[~held], new[~held])
    # Change every other held row, including its feature support and quantiles.
    anchor, *others = np.flatnonzero(held)
    x[others] = 1000.
    new, _, rerun = crossfit(x, changed, cats, group, 0)
    assert rerun[2] == records[2] and new[anchor] == signal[anchor]


@pytest.mark.parametrize("count", (1, 2, 3, 4, 5, 6))
def test_small_groups_and_single_class_complements(count):
    group = np.repeat(np.arange(count), 2)
    y = (group == 0).astype(float)
    x = np.ones((len(y), 2))
    signal, fold, records = crossfit(x, y, (), group, 5)
    assert len(records) == min(5, count)
    assert set(fold) == set(range(len(records)))
    np.testing.assert_array_equal(signal, np.zeros_like(y))
    for k, row in enumerate(records):
        train = fold != k
        assert not set(group[train]) & set(group[~train])
        n = len(set(group[train]))
        fallback = n < 3 or len(set(y[train])) < 2
        assert row == dict(fold=k, train=int(train.sum()), groups=n, held=int((~train).sum()),
                           terms=0, center=0., fallback=fallback)


def test_input_validation():
    x, y, cats, group = _data()
    for args in ((x, y, cats, group + 1, 2), (x, y, cats, group.astype(float), 2),
                 (x, y, [0, 0], group, 0), (x, y, [x.shape[1]], group, 0),
                 (x, y, cats, group, -1), (x, y, cats, group, True),
                 (x, y+1, cats, group, 0), (x, y[:-1], cats, group, 0),
                 (x*np.nan, y, cats, group, 0)):
        with pytest.raises(ValueError):
            crossfit(*args)
