"""Panel 143A checks. Set BOOSTPATHS_143_AUDIT=1 for all public inputs."""
import os

import numpy as np
import pandas as pd
import pytest

from research.confirm143 import part_a as panel


COUNTS = {
    "panes": (1897, 1274),
    "sebudget": (2120, 878),
    "patentnext": (5274, 3468),
    "grinnell": (911, 823),
    "swing2013": (3402, 1667),
    "ibkrain": (4757, 3540),
    "hurdat24": (7028, 1371),
    "denguegeo": (1986, 824),
    "webworm": (1300, 589),
    "pepperfield": (791, 113),
    "firstfocus": (795, 188),
    "fallgpa": (4137, 592),
    "return24": (1445, 338),
    "wilms730": (3648, 499),
    "fiincome": (1910, 252),
    "acswork": (1220, 784),
    "roaddecline": (714, 461),
}


def test_registry():
    assert panel.tasks() == list(COUNTS)
    assert panel.SEEDS == (143011, 143012, 143013)
    assert len({v.sha256 for v in panel._SOURCES.values()}) == len(COUNTS)
    for task, source in panel._SOURCES.items():
        assert source.rows == COUNTS[task][0] and 650 <= source.rows <= 10_000
        assert len(set(source.features)) == len(source.features) >= 4
        assert set(source.categorical).issubset(source.features)
        assert not {source.label, "rownames"}.intersection(source.features)
        assert source.url.startswith(panel._RD+"/") and len(bytes.fromhex(source.sha256)) == 32
        assert bool(source.categorical) == (task in panel.categorical_tasks())
    assert not set(panel._SOURCES["swing2013"].features).intersection(
        {"ABEvent", "Result", "Outcome", "Class", "Batter", "EndSpeed", "Zone"})
    assert not set(panel._SOURCES["wilms730"].features).intersection(
        {"rel", "edrel", "seqno", "in.subcohort"})
    assert not set(panel._SOURCES["return24"].features).intersection(
        {"follow", "durat", "cens", "ldurat"})


def test_wrong_digest(monkeypatch, tmp_path):
    monkeypatch.setattr(panel, "_CACHE", tmp_path)
    source = panel._SOURCES["sebudget"]
    (tmp_path / source.file).write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="SHA256"):
        panel._read(source)


def test_next_year_only():
    df = pd.DataFrame(dict(company=["b", "a", "a", "b", "a"],
                           year=[2002, 2003, 2000, 2001, 2001], patents=[1, 1, 3, 0, 0]))
    result = panel._filter("patentnext", df)
    assert result.index.tolist() == [2, 3]
    assert result.patents.tolist() == [3, 0]
    assert result.patented.tolist() == [False, True]
    with pytest.raises(ValueError, match="Duplicated"):
        panel._filter("patentnext", pd.concat([df, df.iloc[:1]]))


def test_storm_window_is_right_closed_and_name_specific():
    df = pd.DataFrame(dict(year=[2001]*7, month=[3]*7, day=[1, 1, 2, 2, 2, 3, 3],
                           hour=[0, 4, 1, 4, 5, 6, 6], name=list("ababccc"),
                           status=["tropical storm"]*2+["hurricane"]*2+["tropical storm"]*3))
    result = panel._storms(df)
    assert result.index.tolist() == [0, 1, 4]
    assert result.escalates.tolist() == [False, True, False]


def test_censoring_and_endpoint():
    df = pd.DataFrame(dict(edrel=[729, 730, 729, 730, 731], rel=[0, 0, 1, 1, 1]))
    a = panel._filter("wilms730", df)
    assert a.index.tolist() == [1, 2, 3, 4]
    assert a.relapsed.tolist() == [False, True, True, False]
    b = panel._filter("return24", pd.DataFrame(
        dict(follow=[12, 72, 72, 72], durat=[12, 24, 25, 72], cens=[1, 0, 0, 1])))
    assert b.within.tolist() == [True, False, False]


@pytest.mark.skipif(os.environ.get("BOOSTPATHS_143_AUDIT") != "1", reason="Public archive audit")
@pytest.mark.parametrize("task", COUNTS)
def test_all_designs_and_inner_splits(task, monkeypatch):
    from research import holdout131
    from research.holdout131 import bench
    monkeypatch.setattr(holdout131, "panel", panel, raising=False)
    categorical = task in panel.categorical_tasks()
    frame, y, objects = panel._prepare(task)
    assert (len(frame), y.sum()) == COUNTS[task]
    assert frame.index.is_unique and not frame.isna().any().any()
    for seed in panel.SEEDS:
        design = panel.load_design(task, seed)
        metadata, numeric, native = bench.prepare(task, seed, categorical)
        bench.validate_design(metadata, task, seed, categorical, len(frame))
        assert (native is not None) == categorical
        x, y_train, test, y_test = numeric[:4]
        assert len(y_test) >= 32 and 4 <= x.shape[1] == test.shape[1] < 100
        assert np.isfinite(x).all() and np.isfinite(test).all()
        assert set(design.groups) == set(range(frame.shape[1]))
        left, right = frame.index.get_indexer(design.tr_rows), frame.index.get_indexer(design.test_rows)
        np.testing.assert_array_equal(np.sort(np.r_[left, right]), np.arange(len(frame)))
        np.testing.assert_array_equal(y[left], y_train)
        np.testing.assert_array_equal(y[right], y_test)
        np.testing.assert_array_equal(design.x, x)
        np.testing.assert_array_equal(design.test, test)
        if objects is not None:
            assert not set(objects[left]).intersection(objects[right])
        for j in design.cat_features:
            seen = set(design.native_train.iloc[:, j])
            mask = design.native_test.iloc[:, j].isin(seen)
            np.testing.assert_array_equal(test[:, design.groups == j].sum(axis=1), mask.to_numpy())
        keys = bench.run.data._profile_keys(x)
        for base in (seed, seed+3):
            for extra in (0, 1000, 2000):
                tr, val = bench.previous.split(x, y_train, base+extra)
                assert not np.intersect1d(keys[tr], keys[val]).size
                assert set(y_train[tr]) == set(y_train[val]) == {0, 1}
