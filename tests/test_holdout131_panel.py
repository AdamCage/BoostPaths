"""Audit 131 data and representations without fitting any predictive estimator."""

from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.holdout131 import panel as p


# One digest per task across all three seeds, including both feature representations.
_FROZEN = {
    "crancheck": "abf66e873c4770680747919390355f0c0595b14e29d57527204f944a84fbfb1d",
    "ricecover": "af0693fccff4a99a6a892cc443614175304c7cecc4b6e30b4debb8fa9de65864",
    "househeat": "239b62544a95a4082f737cd366cf391303fef170c858b2a3cf954a83b4158f4d",
    "azcare": "5bf3918c2c7c3e60514ddd3ce174a53e4ca0935ebb3c1bbfb7c840e6af7808c5",
    "londontest": "9b8ebf560a26960733587829eae4475c99cd02eace054bd6b34a88e150d55be7",
    "serialcomma": "74dae56cbeca09c9b46f9008f6038600db91fed1fe60736b7521eccb0ec5fe89",
    "forbesloss": "e52c4150c0fdc0a9fcf0101b5da7b099640b26da16c876f73a1fc63a5f32fcc8",
    "beangrade": "de447f1337b2a1c354c1e66fd97c63eb342aa78b512a1b6f7112149bcfd7f790",
    "chicagostay": "4cebe74f0de89b8a127ba27b2e9afe4417ca8750c1d2b3b7eff915573ccea456",
    "perthrain": "5c2e1714fd3ce4951bf0155999b8c1e4a0740f4e6295f0d9fd925376874755d3",
    "dutchgrade": "3bb8a94d0d8b601275eec8a1c0320dde7e0fb0e44bbdb55784b47c5633565706",
    "rosascorn": "e58a594e1807e0fff8ecee416341d562c6e4587532339b23826e68e4053894c7",
    "ncaa": "0041c9d5fe4b56453aa66e4e2add7ac6f78383a1bbdbc13f63810eb17d29330d",
    "tortoise": "45a3e199cc8f23b78952b01d1976a97c85bd8239fa6da5413b3be059af98129a",
    "shiprain": "378229fb22d3020175630f1e6e8f3fa232944cb6d0bab6521174eeede0aba5f4",
    "townlevel": "712a4a2d81cf1de120774b181a26a69bdfe038a878b0d5248a98e827c5f74219",
    "latefiling": "4bdc5f62dac873f73fc17d483aaa5ab17342f8278ef86c9345acf74dbd0d0c6b",
    "withdrawn": "49a495a5d705da0db260a3bde370826572ccd9024142db1fa3085234fde30580",
    "sfi": "c5645fa8ea5daf55a64c08eedf38d96b5d606d1119af42c4777372d7b114678c",
    "stitching": "e931252f1923bd80f7342664125cc56b21ee6890fdc55cf89f7f3814152304c6",
}


def _fingerprint(all_splits):
    checksum = sha256()
    for d in all_splits:
        for array in (d.x, d.y, d.test, d.yt, d.groups, d.tr_rows, d.test_rows):
            checksum.update(str((array.dtype.str, array.shape)).encode())
            checksum.update(np.ascontiguousarray(array).view("u1"))
        checksum.update(json.dumps(d.cat_features).encode())
        for table in (d.native_train, d.native_test):
            checksum.update(table.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode())
    return checksum.hexdigest()


def test_registry_and_prior_sources():
    research = Path(__file__).resolve().parents[1] / "research"
    assert p.tasks() == list(_FROZEN)
    assert p.SEEDS == (131011, 131012, 131013)
    assert len(p.tasks()) == 20 and len(p.categorical_tasks()) == 19
    assert sum(p.metadata(t)["rows"] for t in p.tasks()) == 58512
    sources = list(p._SOURCES.values())
    assert len({s.file for s in sources}) == len({s.url for s in sources}) == 20
    hashes = {s.sha256 for s in sources}
    assert len(hashes) == 20 and all(len(bytes.fromhex(h)) == 32 for h in hashes)
    rnames = {s.url.split("/csv/")[-1][:-4] for s in sources if "Rdatasets" in s.url}
    ids = {int(s.url.split("/")[-2]) for s in sources if "uci.edu" in s.url}
    assert len(rnames) == 13 and ids == {597}
    assert sum("tidytuesday" in s.url for s in sources) == 6
    for s in sources:
        assert 900 <= s.rows <= min(8000, s.raw_rows)
        assert len(set(s.features)) == len(s.features) >= 4
        assert set(s.categorical).issubset(s.features)
        assert {s.label, "rownames", "check_time", "profits", "category_two_defects",
                "tourney_w", "tourney_finish", "full_w", "normexam", "repeatgr", "yield",
                "level_3_at_age_18", "current_total_commitment", "actual_productivity",
                "precipitation", "risk_mm", "employer_id", "los"}.isdisjoint(s.features)
        assert s.label not in s.key
    historical = [research/"development-registry.csv", research/"auto064/public_sources.py"]
    historical.extend(f for f in research.glob("*/*sources*.csv")
                      if f.parent.name in {"auto064", "decision065", "signal066", "confirm068", "renew070"})
    historical.extend(research/f for f in (
        "hybrid071/data.py", "external074/panel.py", "validation078/panel.py",
        "holdout088/panel.py", "holdout100/panel.py", "large102/panel.py", "holdout118/panel.py",
    ))
    archive = "\n".join(f.read_text(encoding="utf-8-sig") for f in historical)
    assert not any(h in archive for h in hashes)
    assert not any(name in archive for name in rnames)
    assert all(s.file.split("_", 1)[-1] not in archive for s in sources if "tidytuesday" in s.url)
    prior = pd.read_csv(research/"renew070/units_sources.csv")
    assert set(p.tasks()).isdisjoint(prior.task)
    assert set(f"uci-{v}" for v in ids).isdisjoint(prior.source)


@pytest.mark.parametrize("task", ["2022-06-28_paygap", "modeldata_check_times", "uci597"])
def test_verify_hash_before_csv_parsing(monkeypatch, tmp_path, task):
    monkeypatch.setattr(p, "_CACHE", tmp_path)
    (tmp_path/f"{task}.csv").write_bytes(b"edited")
    source = next(s for s in p._SOURCES.values() if s.file == f"{task}.csv")
    with pytest.raises(ValueError, match="SHA256"):
        p._read(source)


def test_connected_components_with_conflicting_labels():
    # Equal inputs and equal object IDs alternate along a chain.
    frame = pd.DataFrame({"x": [1., 1., 2., 2., 3., 4., 5.]})
    key = pd.Index(["a", "b", "b", "c", "c", "d", "e"])
    groups = p._components(frame, key)
    assert np.unique(groups[:5]).size == 1
    assert np.unique(groups).size == 3
    with pytest.raises(ValueError, match="length"):
        p._components(frame, key[:-1])


def test_test_only_levels_group_order_and_label_permutation():
    fields = pd.DataFrame(dict(one=[str(i) for i in range(64)], two=np.arange(64),
                               three=["north", "south"]*32), index=np.arange(100, 164))
    fields = pd.concat([fields, fields.iloc[[0]].set_axis([164])])
    y = (np.arange(65) % 2).astype(np.int8)
    y[-1] = 1-y[0]
    d = p._design(fields, y, [0, 2], p.SEEDS[0])
    flipped = p._design(fields, 1-y, [0, 2], p.SEEDS[0])
    assert {100, 164} <= set(d.tr_rows) or {100, 164} <= set(d.test_rows)
    assert d.groups[0] == 1
    assert np.all(d.test[:, d.groups == 0] == 0)
    assert np.all(d.x[:, d.groups == 0].sum(axis=1) == 1)
    for name in ("x", "test", "groups", "tr_rows", "test_rows"):
        np.testing.assert_array_equal(getattr(d, name), getattr(flipped, name))
    np.testing.assert_array_equal(d.yt, 1-flipped.yt)
    wide = pd.DataFrame({"first": [str(i) for i in range(200)]})
    with pytest.raises(ValueError, match="feature matrix"):
        p._design(wide, np.arange(200) % 2, [0], p.SEEDS[0])


def test_earlier_return_is_the_only_feature_source():
    data = pd.DataFrame({
        "due_date": ["2018-04-05", "2018-04-05", "2019-04-05", "2022-04-05", "2022-04-05"],
        "date_submitted": ["2018-03-01", "2021-10-10", "2019-11-20", "2022-04-07", "2022-03-01"],
        "employer_id": [21, 22, 21, 21, 22],
        "submitted_after_the_deadline": [False, True, True, True, False],
        "post_code": ["Ab 12", "other", "x", "y", "z"],
        "employer_size": [200, 300, 400, 500, 600],
    })
    used = p._late_filing(data)
    assert used.index.tolist() == [0] and used.iloc[0].postal == "ab12"
    assert used.iloc[0].late and not used.iloc[0].submitted_after_the_deadline
    assert used.iloc[0].employer_size == 200
    data.loc[3, "date_submitted"] = "2018-03-02"
    with pytest.raises(ValueError, match="overlap"):
        p._late_filing(data)


def test_one_record_per_animal_without_label_filter():
    raw = pd.DataFrame({"year": [2011, 2009, 2009, 2010], "individual": [1, 1, 1, 2],
                        "sex": ["f", "m", "f", "m"]})
    assert p._filter("tortoise", raw).index.tolist() == [1, 3]


def test_wrappers(monkeypatch):
    s = p._SOURCES["househeat"]
    ids = np.arange(s.rows)
    x = pd.DataFrame({name: ids if name not in s.categorical else ["a", "b"]*(s.rows//2)
                      for name in s.features})
    y = (ids % 2).astype(np.int8)
    monkeypatch.setattr(p, "_prepare", lambda _: (x, y, None))
    params = "househeat", p.SEEDS[0]
    d = p.load_design(*params)
    for found, expected in zip(p.load_split(*params), (d.x, d.y, d.test, d.yt), strict=True):
        np.testing.assert_array_equal(found, expected)
    np.testing.assert_array_equal(p.load_groups(*params), d.groups)
    native, labels, nt, lt, cats = p.load_native(*params)
    assert cats == [3]
    pd.testing.assert_frame_equal(native, d.native_train)
    pd.testing.assert_frame_equal(nt, d.native_test)
    np.testing.assert_array_equal(labels, d.y)
    np.testing.assert_array_equal(lt, d.yt)


@pytest.mark.skipif(os.environ.get("BOOSTPATHS_131_AUDIT") != "1", reason="requires public CSVs")
@pytest.mark.parametrize("task", _FROZEN)
def test_all_representations_and_hashes(task):
    s = p._SOURCES[task]
    frame, y, keys = p._prepare(task)
    designs = [p.load_design(task, seed) for seed in p.SEEDS]
    assert _fingerprint(designs) == _FROZEN[task]
    assert len(frame) == s.rows and frame.index.is_unique and not frame.isna().any().any()
    from research.validation078.bench import split

    for d, seed in zip([*designs, designs[0]], [*p.SEEDS, 131014], strict=True):
        train, valid = split(d.x, d.y, seed)
        assert len(d.y) >= 8 and len(d.yt) >= 32
        assert set(d.y[train]) == set(d.y[valid]) == {0, 1}
        assert not np.isin(p._profile_keys(d.x[train]), p._profile_keys(d.x[valid])).any()
    for d in designs:
        assert d.x.dtype == d.test.dtype == np.float64 and d.y.dtype == d.yt.dtype == np.int8
        assert np.isfinite(d.x).all() and np.isfinite(d.test).all()
        assert d.x.shape[1] == d.test.shape[1] == len(d.groups) < 100
        np.testing.assert_array_equal(np.unique(d.groups), np.arange(len(s.features)))
        assert d.cat_features == [s.features.index(k) for k in s.categorical]
        assert bool(d.cat_features) == (task in p.categorical_tasks())
        assert not np.isin(p._profile_keys(d.x), p._profile_keys(d.test)).any()
        assert set(d.y) == set(d.yt) == {0, 1}
        assert len(d.y) + len(d.yt) == len(frame)
        assert set(d.tr_rows).isdisjoint(d.test_rows)
        assert set(d.tr_rows) | set(d.test_rows) == set(frame.index)
        if keys is not None:
            tr, te = frame.index.get_indexer(d.tr_rows), frame.index.get_indexer(d.test_rows)
            assert not keys[tr].isin(keys[te]).any()
        for data, labels, native, index in ((d.x, d.y, d.native_train, d.tr_rows),
                                            (d.test, d.yt, d.native_test, d.test_rows)):
            pd.testing.assert_frame_equal(native, frame.loc[index].reset_index(drop=True))
            np.testing.assert_array_equal(labels, y[frame.index.get_indexer(index)])
            for j in range(len(s.features)):
                column = native.iloc[:, j].to_numpy()[:, None]
                if j in d.cat_features:
                    levels = np.unique(d.native_train.iloc[:, j])
                    assert all(isinstance(v, str) for v in levels)
                    column = column == levels
                np.testing.assert_array_equal(data[:, d.groups == j], column)
        values, labels = np.vstack([d.x, d.test]), np.r_[d.y, d.yt]
        for c in (0, 1):
            assert not (values[labels == c].min(0) > values[labels != c].max(0)).any()
