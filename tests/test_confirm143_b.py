"""Data-only checks of 143B. Opt into the full public-data audit with BOOSTPATHS_143_AUDIT=1."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pytest

from research.confirm143 import part_b as b
from research.holdout131 import panel as previous_panel


# Includes all three representations (row IDs, encoded and native features),
# labels, grouping, and the 18 internal index pairs for each source.
_FINGERPRINT = {
    "pressure": "3a9b5ef44d825ba2f113d54d440f928936d2f48acc03d3cecd5e7f548ae8fe0b",
    "rarevote": "834344f7b7a12e01879ef7705ad1c680618325a7376b32090308d32f996e9f6a",
    "cetastatus": "d188f66f035f208452f7fc4b1be8fc3619ba8c9d63a963839725cbb25a6098e9",
    "parkminor": "31a957b7f8a78a6890738c4402a22e1f71c43e9a49dc10d17dbef5908d424304",
    "schoolmmr": "c1ac90bff0dff92c07e9ff5ea5d0ae26eb5b939f9158ff42bb0b586870d797ec",
    "tourfrance": "08dc78c25c44bd24a7d14703537e0e78e9de50e91bdd2bea96920582099440f2",
    "tatebuy": "18a6242740daa55f8a2e0048bfe0794099d33b2316d488739c9900e7313fa685",
    "lakecatch": "a84e89a7775069edf079b4ba9cd64ecf0f396125c30fb0ca7d7b3ebadea1c77c",
    "weighin": "0cfe1fb60502a85f1ae14d84901828e5799be3246861d83311f540b150dc9a3e",
    "trail100": "a4b516e0f1433497c8615edb11cfae607d98be327c38d8046268df2cecfba4a8",
    "cocoascore": "42746c606f36c4bfc93ea29e959d29def32bee0d8e4816ab434725b9ec84da4d",
    "aircredit": "12230f505bc8ee4f846cb712d568223ae74eac3a3980f739fab356eacd051060",
    "yarnwash": "65fa4094d8abba25e8f8966ad78ac223e816f84464b3de57faf0884498e12282",
    "cuphome": "d7edb35bac8ea709cd4ca1d5c5bb84033c0d65938467f54129a203bf4ae3f0f1",
    "plbooks": "11ff250acb8ef7afaa9fbadebd238861981e00920eb90f14e9aaef91b8a1b81d",
    "fedawards": "a35b260c7f022a4adcffa17726324a1e911ea618388591955a87ca123dbbaf31",
    "swimtest": "d3722490fbe8cf6b818b3b822beb91e75491418d880d0d01ceedf73086277871"
}


def test_registry_and_prior_archives():
    root = Path(__file__).resolve().parents[1]/"research"
    assert b.tasks() == list(_FINGERPRINT)
    assert b.SEEDS == (143011, 143012, 143013)
    assert len(b.tasks()) == 17 and len(b.categorical_tasks()) == 14
    assert sum(b.metadata(t)["rows"] for t in b.tasks()) == 83554
    sources = list(b._SOURCES.values())
    assert len({s.sha256 for s in sources}) == len({s.url for s in sources}) == 17
    files = [root/"development-registry.csv", root/"auto064/public_sources.py"]
    files += [p for p in root.glob("*/*sources*.csv")
              if p.parent.name in ("auto064", "decision065", "signal066", "confirm068", "renew070")]
    files += [root/name for name in (
        "hybrid071/data.py", "external074/panel.py", "validation078/panel.py", "holdout088/panel.py",
        "holdout100/panel.py", "large102/panel.py", "holdout118/panel.py", "holdout131/panel.py",
        "confirm143/part_a.py")]
    prior = "\n".join(p.read_text(encoding="utf-8-sig") for p in files)
    assert set(b.tasks()).isdisjoint(previous_panel.tasks())
    for s in sources:
        assert len(bytes.fromhex(s.sha256)) == 32 and s.sha256 not in prior
        # US grants.csv and Irish sfi_grants.csv are unrelated.
        assert not re.search(r"(?<![\w-])"+re.escape(s.url.rsplit("/", 1)[-1]), prior)
        assert 650 <= s.rows <= min(10000, s.raw_rows)
        assert len(s.features) >= 4 and len(set(s.features)) == len(s.features)
        assert set(s.categorical).issubset(s.features)
        assert set(s.features).isdisjoint({
            s.label, "weight", "RespId", "acc_id", "age_youngest", "gender_injured", "mmr",
            "overall", "xmed", "xper", "Winner", "creditLine", "acquisitionYear", "values",
            "grand_total", "pct_chart", "weight_lbs", "est_weight", "place", "distance",
            "rating", "most_memorable_characteristics", "number_of_aerial_victory_credits",
            "aerial_victory_credits", "winning_team", "home_score", "away_score",
            "book_count", "isbndb", "language_rank", "expected_number_of_awards",
            "enterococci_cfu_100ml", "id", "transfer", "currently", "statusDate"})


def test_integrity_rejects_modified_file(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "_CACHE", tmp_path)
    for task in ("rarevote", "cetastatus", "swimtest"):
        (tmp_path/b._SOURCES[task].file).write_bytes(b"edited")
        with pytest.raises(ValueError, match="SHA256"):
            b._read(task)


def test_representative_and_assignment_ignore_binary_values():
    raw = pd.DataFrame(dict(one=np.arange(128)//2, two=np.arange(128)//4, answer=np.arange(128)%2))
    first = b._one(raw, "one")
    second = b._one(raw.assign(answer=1-raw.answer), "one")
    assert len(first) == 64 and first.index.equals(second.index)
    frame = raw[["one", "two"]].copy()
    frame["one"] = frame.one.astype(str).astype(object)
    key = pd.MultiIndex.from_frame(frame[["two"]])
    y = raw.answer.to_numpy(np.int8)
    d, flip = [b._design(frame, a, [0], b.SEEDS[0], key) for a in (y, 1-y)]
    assert set(d.native_train.two).isdisjoint(d.native_test.two)
    assert np.all(d.test[:, d.groups == 0] == 0.)
    for attr in ("tr_rows", "test_rows", "x", "test", "groups"):
        np.testing.assert_array_equal(getattr(d, attr), getattr(flip, attr))
    np.testing.assert_array_equal(d.yt, 1-flip.yt)


def test_criteria_boundaries_and_post_event_columns():
    frame = pd.DataFrame(dict(name=["a","b","c"], age_youngest=[17,18,16], num_injured=[1,1,2],
                              acc_date=["8/13/2019"]*3, acc_city=["A"]*3, gender=["F"]*3))
    assert b._filter("parkminor", frame).minor.to_list() == [True, False]
    frame = pd.DataFrame(dict(distance=[160.93,160.9344], elevation_gain=[10,20],
                              elevation_loss=[-8,-10], date=["2021-01-01"]*2, event=["A","B"],
                              race_year_id=[1,2]))
    assert b._filter("trail100", frame).sort_index().hundred.to_list() == [False, True]
    frame = pd.DataFrame(dict(weight_lbs=["1,001","1,000","999"], est_weight=["1,000"]*3,
                              id=["2019-P"]*3, ott=[300]*3, pollinator_father=["Self"]*3,
                              country=["Canada"]*3, grower_name=["a","b","c"]))
    assert b._filter("weighin", frame).sort_index().heavier.to_list() == [True, False, False]


@pytest.mark.skipif(os.environ.get("BOOSTPATHS_143_AUDIT") != "1", reason="requires public CSVs")
@pytest.mark.parametrize("task", _FINGERPRINT)
def test_all_designs_and_repetitions(task, monkeypatch):
    from research import holdout131
    from research.holdout131 import bench as origin

    monkeypatch.setattr(holdout131, "panel", b)
    frame, y, keys = b._prepare(task)
    s = b._SOURCES[task]
    assert len(frame) == s.rows and frame.index.is_unique and not frame.isna().any().any()
    assert tuple(frame) == s.features
    if task in ("cetastatus", "parkminor", "weighin", "cocoascore", "yarnwash"):
        assert not frame.duplicated().any()
    checksum = sha256()
    for seed in b.SEEDS:
        d = b.load_design(task, seed)
        assert len(d.yt) >= 32 and d.x.shape[1] == d.test.shape[1] == len(d.groups) < 100
        assert set(d.tr_rows).isdisjoint(d.test_rows)
        assert set(d.tr_rows).union(d.test_rows) == set(frame.index)
        i, j = (frame.index.get_indexer(a) for a in (d.tr_rows, d.test_rows))
        if keys is not None:
            assert set(keys[i]).isdisjoint(keys[j])
        for rows, labels, native in ((i, d.y, d.native_train), (j, d.yt, d.native_test)):
            np.testing.assert_array_equal(labels, y[rows])
            pd.testing.assert_frame_equal(native, frame.iloc[rows].reset_index(drop=True))
        cats = task in b.categorical_tasks()
        meta, data, native = origin.prepare(task, seed, cats)
        origin.validate_design(meta, task, seed, cats, s.rows)
        assert (native is not None) == cats
        np.testing.assert_array_equal(d.x, data[0])
        checksum.update(json.dumps(meta, sort_keys=True).encode())
        profiles = origin.run.data._profile_keys(d.x)
        for k in (0, 3, 1000, 1003, 2000, 2003):
            tr, val = origin.previous.split(d.x, d.y, seed+k)
            assert not np.intersect1d(profiles[tr], profiles[val]).size
            assert set(d.y[tr]) == set(d.y[val]) == {0, 1}
            np.testing.assert_array_equal(tr, np.setdiff1d(np.arange(len(d.y)), val))
            checksum.update(origin.digest(tr, val).encode())
    assert checksum.hexdigest() == _FINGERPRINT[task]

