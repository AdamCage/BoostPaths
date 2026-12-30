import hashlib
import os

import numpy as np
import pandas as pd
import pytest

from research.external161 import first as source


AUDIT = pytest.mark.skipif(os.getenv("BOOSTPATHS_161_AUDIT") != "1",
                           reason="Set BOOSTPATHS_161_AUDIT=1 for the external source audit")
EXPECTED = {
    "cfs2017": ((192525, 48297, 58966), (16913, 4214, 4727), 6, 32,
                "29b8dd02ee915a807d5cbbcb75feb21fd0160f5b21966e74044c361089d49081"),
    "chifood": ((55805, 13983, 17436), (13005, 3280, 4077), 9, 31,
                "89eb691bb73124ad20004126697ee01bb7015ad65a777c3c93f8bd1415f363e9"),
    "beijing": ((192484, 43764, 60830), (8506, 2093, 1852), 15, 30,
                "5c31ee53d84ac3afa0a4e3b3497fcd3f783679c02d87c9bb1abc18676c4feba2"),
    "fpafod": ((166032, 41410, 51822), (20363, 4407, 4556), 4, 4,
               "bec1f7a22eba98a8a3dceb6aad1e1673b57b112f1d000c98e478449d323a2af4"),
}


def test_registry_and_invalid_task():
    assert tuple(EXPECTED) == source.TASKS
    with pytest.raises(KeyError):
        source.load("unregistered")


def test_training_only_medians_and_tie_breaks():
    frame = pd.DataFrame(dict(num=[1, 3, np.nan, 40, 100, np.nan, 800],
                              tag=["T", " b ", pd.NA, "x", "x", "x", "b"]))
    part = np.array([0, 0, 0, 1, 1, 2, 2])
    x, groups = source._encode(frame, part, {"tag": 1})
    np.testing.assert_array_equal(x[:, 0], [1, 3, 2, 40, 100, 2, 800])
    np.testing.assert_array_equal(x[:, 1], [0, 1, 0, 0, 0, 0, 1])
    np.testing.assert_array_equal(groups, [0, 1])
    assert x.dtype == np.float64 and groups.dtype == np.int64


def test_links_are_transitive_and_ignore_absent_keys():
    groups = source._components(pd.Series([7, 7, 8, 9, 10]),
                                pd.Series([None, "site", "site", None, None]))
    assert groups[0] == groups[1] == groups[2]
    assert len(set(groups)) == 3
    key = np.repeat(np.arange(100), 5)
    split = source._partitions(key)
    np.testing.assert_array_equal(np.bincount(split), [320, 80, 100])
    np.testing.assert_array_equal(split, source._partitions(key))
    assert all(len(np.unique(split[key == j])) == 1 for j in np.unique(key))


def test_profile_removal_preserves_earliest_multiplicity():
    frame = np.array([[0., 1], [-0., 1], [0., 1], [3, 4], [3, 4], [3, 4], [9, 8]])
    part = np.array([2, 0, 0, 1, 2, 1, 2])
    np.testing.assert_array_equal(source._keep(frame, part), [0, 1, 1, 1, 0, 1, 1])


def test_refuse_changed_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(source, "P", tmp_path)
    (tmp_path/"chicago.csv").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA256"):
        source._cached("chicago.csv")


@AUDIT
@pytest.mark.parametrize("task", source.TASKS)
def test_full_numeric_design(task):
    arrays = source.load(task)
    x, y, test, yt, tr, val, groups = arrays
    sizes, counts, fields, width, expected = EXPECTED[task]
    assert len(y) == len(x) and len(yt) == len(test)
    assert len(y)+len(yt) <= 300000
    assert x.shape[1] == test.shape[1] == len(groups) == width <= 32
    assert all(a.dtype == np.float64 and a.ndim == 2 and np.isfinite(a).all() for a in (x, test))
    assert all(a.dtype == np.int64 and a.ndim == 1 for a in (y, yt, tr, val, groups))
    np.testing.assert_array_equal(np.unique(groups), np.arange(fields))
    np.testing.assert_array_equal(np.sort(np.r_[tr, val]), np.arange(len(y)))
    assert np.all(np.diff(tr) > 0) and np.all(np.diff(val) > 0)
    labels = y[tr], y[val], yt
    assert tuple(map(len, labels)) == sizes
    assert tuple(q.sum() for q in labels) == counts
    assert all(np.array_equal(np.unique(q), [0, 1]) for q in labels)
    keys = [pd.util.hash_pandas_object(pd.DataFrame(m), index=False).to_numpy()
            for m in (x[tr], x[val], test)]
    for i, key in enumerate(keys):
        for other in keys[:i]:
            assert not np.intersect1d(key, other).size
    if task == "beijing":
        dates = [pd.to_datetime(pd.DataFrame(m[:, :4], columns=["year", "month", "day", "hour"]))
                 for m in (x[tr], x[val], test)]
        for a, b in zip(dates, dates[1:]):
            assert b.min()-a.max() >= pd.Timedelta(hours=26)
    if task == "fpafod":
        cells = [set(map(tuple, np.unique(np.floor(m[:, 2:]), axis=0)))
                 for m in (x[tr], x[val], test)]
        assert all(not a.intersection(b) for i, a in enumerate(cells) for b in cells[:i])
    digest = hashlib.sha256()
    for arr in arrays:
        digest.update(arr.tobytes())
    assert digest.hexdigest() == expected


@AUDIT
def test_cfs_selection_reproduces_cache():
    raw = source._cached("cfs.zip", source.CFS)
    sample = source.cfs_sample(raw)
    assert hashlib.sha256(sample).hexdigest() == source.SHA["cfs300.csv"]
