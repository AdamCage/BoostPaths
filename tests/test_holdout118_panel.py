"""Audit 118 data and representations without fitting any predictive estimator."""

from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.holdout118 import panel as p


# One digest per task across all three seeds, including both feature representations.
_FROZEN = {
    "taxitip": "6e1d920c2103cc154bdb6514598acbc2d27737557b03e18bb21677a0ccf2b707",
    "hpc": "c48f35c42319b862cbafad71901f58dae624d8358eef4dfa6c80c63f9a2205ef",
    "delivery": "9d2107cee94eff8fcc834fc0b35be1e702f5ac1f8e98f5f2cb3b02acbbca6568",
    "scotcvd": "703f2398c50971f4e65940f4aa070c2d499a1b19d2f22a72f43b8225e1c4e71f",
    "bachelor": "60917c629f2799f5ffd37b505bbc1f3cf2e063899b13a0713fb7610961ce5246",
    "vietfarm": "9adf24e3b6e0aeb6ab76df84bf18d28cd461fb4ac4811a6e163478daf2042e64",
    "bd1988": "e85a1e6d0c25aecb90c819e5dd64c975cc9de2bd492bf9b716c4ae890dc276cf",
    "guprenat": "a48cb21e5232a327f194dbefabb81385fbec3a856bd769e548310773bffa8eab",
    "solder": "ad1c51ed3fd462ad9e0779d878da1dec9a19d4916a42661565e44e27ede85893",
    "quakeprep": "0f9ab3ea6770d1b8d0e9b4b5af3338c9e140c72f44bac0cff984ebeeed56f88c",
    "agency": "07922649853558020f7fc8f557813190287ef60cf3fecf6790af9078f4ccbd0d",
    "treatment": "90a738a5e03a7cea8664b1c34da3e38c93c173aa76f4ed28f4cfa8b73928acb7",
    "coopgame": "5d2d5134f560296fb501d96dec6347b6e4dc90d613be5924dcdda1952c09e156",
    "coffeebean": "64444d6636a451f42bc1105a871a7e42805007bc9a17d77dcfd80844b1f8063e",
    "uspay": "02b5ab23e925115af01128c8e3fd87890823070b19bc50f400b6ee5c8dd1a2c4",
    "landmark": "ae6e8e65485551c64fcb75c4ad0f3e2f4d3309ea5f9093d6be6a38ebd0c9e019",
    "recipecook": "01eb0a7eb101a67087723f2437cc46011c57b44af94f1327a6cc6aecd8f15e80",
    "meteorite": "d4107a5f6305188c4656c012a5a126f0476ae5d770535e3358e2b73a0d055982",
    "volcano": "bfa097491988f3a3e32f80691b34df691dff9098a9f31665426f261761d6cf3e",
    "cheese": "b007dd20f0ad80ab01da4722e627ac840d8ae618ba4b39a60d753d0a84f95698",
    "ipflift": "83e079bf1a5708a1430100b42d15d79ded93d88c0d4cd53c0b2329424283937f",
    "firearea": "a8538aefc35b48a63e5287032d69f361f0c0060357ebcb343ad0c9a41c037f58",
    "assam": "6693f855647242db3a0113fd7a0adf51a7c59ff2edd93c2d3c53c6c759e500a0",
    "repurchase": "09e662d2238ac1e40e126edcd1df77eeb53414ef3b4cd5607e6b91e10720fe93",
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
    assert p.SEEDS == (118011, 118012, 118013)
    assert len(p.tasks()) == 24 and len(p.categorical_tasks()) == 19
    assert sum(p.metadata(t)["rows"] for t in p.tasks()) == 115214
    sources = list(p._SOURCES.values())
    assert len({s.file for s in sources}) == len({s.url for s in sources}) == 24
    hashes = {s.sha256 for s in sources}
    assert len(hashes) == 24 and all(len(bytes.fromhex(h)) == 32 for h in hashes)
    rnames = {s.url.split("/csv/")[-1][:-4] for s in sources if "Rdatasets" in s.url}
    ids = {int(s.url.split("/")[-2]) for s in sources if "uci.edu" in s.url}
    assert len(rnames) == 10 and ids == {162, 352, 582}
    assert sum("tidytuesday" in s.url for s in sources) == 11
    for s in sources:
        assert 300 <= s.rows <= min(8000, s.raw_rows)
        assert len(set(s.features)) == len(s.features) >= 3
        assert set(s.categorical).issubset(s.features)
        assert {s.label, "rownames", "CustomerID", "seqno", "name", "ori", "id", "woman",
                "mom", "area", "nibrs_start_date", "boardgamemechanic", "total_time",
                "trips", "best3deadlift_kg", "qid", "place"}.isdisjoint(s.features)
        assert s.label not in s.key
    historical = [research/"development-registry.csv", research/"auto064/public_sources.py"]
    historical.extend(f for f in research.glob("*/*sources*.csv")
                      if f.parent.name in {"auto064", "decision065", "signal066", "confirm068", "renew070"})
    historical.extend(research/f for f in (
        "hybrid071/data.py", "external074/panel.py", "validation078/panel.py",
        "holdout088/panel.py", "holdout100/panel.py", "large102/panel.py",
    ))
    archive = "\n".join(f.read_text(encoding="utf-8-sig") for f in historical)
    assert not any(h in archive for h in hashes)
    assert not any(name in archive for name in rnames)
    prior = pd.read_csv(research/"renew070/units_sources.csv")
    assert set(p.tasks()).isdisjoint(prior.task)
    assert set(f"uci-{v}" for v in ids).isdisjoint(prior.source)


@pytest.mark.parametrize("task", ["agencies", "modeldata_taxi", "uci352"])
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


def test_repurchase_uses_only_history_and_excludes_nonorders():
    data = pd.DataFrame(dict(CustomerID=[1, 2, 1, 2, 3, 2, 2, 2],
                             InvoiceNo=["1", "2", "3", "C4", "5", "6", "7", "8"],
                             InvoiceDate=["6/30/2011 23:59"]*2+["7/1/2011 0:00"]*6,
                             StockCode=["12345"]*5+["POST", "12345", "12345"],
                             Quantity=[1, 1, 1, 1, 1, 1, 0, 1], UnitPrice=[2.]*7 + [0.],
                             Country="United Kingdom"))
    full, history = p._customer(data), p._customer(data.iloc[:2])
    pd.testing.assert_frame_equal(full.drop(columns="future"), history.drop(columns="future"))
    assert not history.future.any()
    assert full.future.tolist() == [True, False]
    assert full.recency.tolist() == [1, 1]
    assert full.spend.tolist() == [2., 2.]


def test_representative_choice_and_fixed_category_dictionary():
    examples = pd.DataFrame(dict(
        name=[" Test #1", "test", "ALICE", " alice "], event="SBD", age=19,
        bodyweight_kg=72.4, date="2016-09-10", place=["DQ", "2", "DQ", "1"]))
    rows = p._filter("ipflift", examples)
    assert len(rows) == 2 and rows.athlete.is_unique
    assert rows.index.equals(p._filter("ipflift", examples.assign(place="DQ")).index)
    incomes = pd.DataFrame(dict(industry=["Sales", "Computing or Tech", "unlisted"],
                                 currency="USD", country="US", annual_salary=90000))
    assert p._filter("uspay", incomes).sector.tolist() == ["sales", "technology", "other"]


def test_api_numeric_native_and_groups(monkeypatch):
    s = p._SOURCES["taxitip"]
    ids = np.arange(s.rows)
    x = pd.DataFrame({name: ids if name not in s.categorical else ["a", "b"]*(s.rows//2)
                      for name in s.features})
    y = (ids % 2).astype(np.int8)
    monkeypatch.setattr(p, "_prepare", lambda _: (x, y, None))
    params = "taxitip", p.SEEDS[0]
    d = p.load_design(*params)
    for found, expected in zip(p.load_split(*params), (d.x, d.y, d.test, d.yt), strict=True):
        np.testing.assert_array_equal(found, expected)
    np.testing.assert_array_equal(p.load_groups(*params), d.groups)
    native, labels, nt, lt, cats = p.load_native(*params)
    assert cats == [1, 2, 3, 4]
    pd.testing.assert_frame_equal(native, d.native_train)
    pd.testing.assert_frame_equal(nt, d.native_test)
    np.testing.assert_array_equal(labels, d.y)
    np.testing.assert_array_equal(lt, d.yt)


@pytest.mark.skipif(os.environ.get("BOOSTPATHS_118_AUDIT") != "1", reason="requires public CSVs")
@pytest.mark.parametrize("task", _FROZEN)
def test_all_representations_and_hashes(task):
    s = p._SOURCES[task]
    frame, y, keys = p._prepare(task)
    designs = [p.load_design(task, seed) for seed in p.SEEDS]
    assert _fingerprint(designs) == _FROZEN[task]
    assert len(frame) == s.rows and frame.index.is_unique and not frame.isna().any().any()
    for d in designs:
        assert d.x.dtype == d.test.dtype == np.float64 and d.y.dtype == d.yt.dtype == np.int8
        assert np.isfinite(d.x).all() and np.isfinite(d.test).all()
        assert d.x.shape[1] == d.test.shape[1] == len(d.groups) <= 80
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
