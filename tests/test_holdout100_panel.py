"""Public panel 100. No model fits or access to results."""

import csv
from hashlib import sha256
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import OneHotEncoder

from research.external074 import panel as p74
from research.holdout088 import panel as p88
from research.holdout100 import panel
from research.hybrid071 import data as p71
from research.validation078 import panel as p78


def test_source_boundaries():
    research = Path(__file__).resolve().parents[1] / "research"
    sources = list(panel._SOURCES.values())
    tasks = set(panel.tasks())
    raw_hashes = {s.sha256 for s in sources}
    files = {s.file for s in sources}
    urls = {s.url for s in sources}
    assert len(tasks) == len(files) == len(urls) == len(raw_hashes) == 26
    assert len(panel.categorical_tasks()) == 23
    assert sum(panel.metadata(task)["rows"] for task in tasks) == 151341
    assert all(200 <= s.rows <= 20_000 for s in sources)
    assert all(len(s.features) == len(set(s.features)) >= 4 for s in sources)
    assert all(set(s.categorical).issubset(s.features) for s in sources)
    for s in sources:
        assert len(bytes.fromhex(s.sha256)) == 32
        assert {s.label, "rownames", "name", "Student ID", "Question ID", "animal_id",
                "repair_id", "DV_DEVICE_NUMBER", "latitude_id", "peak_id", "game_id",
                "white_id", "black_id", "SubjectID", "aveOralF", "hosp",
                "studyid", "decile_score", "choiceyrs", "outcome_type"}.isdisjoint(s.features)
    # HELPrct was used in 064, Long Beach in 078 under another distribution.
    assert files.isdisjoint({"longbeach.csv", "mosaicData_HELPrct.csv"})
    for previous in (p74, p78, p88):
        assert tasks.isdisjoint(previous.tasks())
        assert raw_hashes.isdisjoint(s.sha256 for s in previous._SOURCES.values())
        if previous is not p74:  # 074 stores package/item paths, checked separately below.
            assert urls.isdisjoint(s.url for s in previous._SOURCES.values())
    ids = {int(u.split("/")[-2]) for u in urls if "uci.edu" in u}
    assert ids == {925, 936, 1031} and ids.isdisjoint(i for i, _ in p71._UCI.values())
    assert tasks.isdisjoint(p71.tasks())
    paths = {u.split("/csv/")[-1][:-4] for u in urls if "Rdatasets" in u}
    assert len(paths) == 9 and sum("tidytuesday" in u for u in urls) == 14
    assert paths.isdisjoint(s.path for s in p74._SOURCES.values())
    early = (research / "auto064/public_sources.py").read_text(encoding="utf-8")
    assert not any(name in early for name in paths)
    paths.update(f"uci-{i}" for i in ids)
    for filename in ("development-registry.csv", "renew070/units_sources.csv"):
        with (research / filename).open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                assert row["task"] not in tasks and row.get("source_id") not in paths
                assert paths.isdisjoint(row.get("source", "").split(" | "))
                assert not any(h in row["raw_sha256"] for h in raw_hashes)


def test_tampering_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(panel, "_CACHE", tmp_path)
    for task in ("mathe", "orbital", "monica"):
        (tmp_path / panel._SOURCES[task].file).write_bytes(b"edited")
        with pytest.raises(ValueError, match="SHA256"):
            panel.load_design(task, 100011)


def test_unseen_categories_and_source_order():
    # A category in one raw training profile can be encoded. Test-only levels cannot.
    f = pd.DataFrame({"first": ["level-" + str(i) for i in range(32)], "x": np.arange(32),
                      "second": ["a", "b"] * 16}, index=np.arange(100, 132))
    f = pd.concat([f, f.iloc[[0]].set_axis([132])])
    y = np.arange(33) % 2
    y[-1] = 1 - y[0]
    d = panel._design(f, y, [0, 2], 100011)
    assert ({100, 132} <= set(d.tr_rows)) != ({100, 132} <= set(d.test_rows))
    assert d.groups[0] == 1
    assert (d.groups == 0).sum() == d.native_train["first"].nunique()
    assert np.all(d.test[:, d.groups == 0] == 0)
    assert np.all(d.x[:, d.groups == 0].sum(axis=1) == 1)
    np.testing.assert_array_equal(d.y, y[d.tr_rows - 100])
    np.testing.assert_array_equal(d.yt, y[d.test_rows - 100])
    pd.testing.assert_frame_equal(d.native_test, f.loc[d.test_rows].reset_index(drop=True))
    other = panel._design(f, 1-y, [0, 2], 100011)
    for field in ("x", "test", "groups", "tr_rows", "test_rows"):
        np.testing.assert_array_equal(getattr(d, field), getattr(other, field))


def test_player_disjointness_and_random_selection_ignore_labels():
    games = pd.DataFrame({"game_id": ["g", "g", "h", "i", "j", "k"],
                          "white_id": ["Alice", "Alice", "A", "BOB", "a", "Q"],
                          "black_id": ["Bob", "Bob", " alice ", "c", "a", "P"],
                          "winner": ["white", "white", "black", "white", "black", "black"]})
    selected = panel._games(games)
    labels = selected.white_id.tolist() + selected.black_id.tolist()
    assert len(set(v.casefold().strip() for v in labels)) == len(labels)
    assert "k" in set(selected.game_id) and "j" not in set(selected.game_id)
    games["winner"] = "draw"
    assert panel._games(games).index.equals(selected.index)


def test_api_shapes(monkeypatch):
    s = panel._SOURCES["orbital"]
    ids = np.arange(s.rows)
    fake = pd.DataFrame({"launch_year": ids, "month": ids % 12 + 1,
                         "agency_type": np.where(ids % 2, "p", "s"), "state_code": "a"})
    monkeypatch.setattr(panel, "_prepare", lambda _: (fake, (ids % 2).astype("i1")))
    args = ("orbital", 100011)
    d = panel.load_design(*args)
    for found, expected in zip(panel.load_split(*args), (d.x, d.y, d.test, d.yt), strict=True):
        np.testing.assert_array_equal(found, expected)
    np.testing.assert_array_equal(panel.load_groups(*args), d.groups)
    x, y, test, yt, cats = panel.load_native(*args)
    pd.testing.assert_frame_equal(x, d.native_train)
    pd.testing.assert_frame_equal(test, d.native_test)
    assert cats == [2, 3]
    np.testing.assert_array_equal(y, d.y)
    np.testing.assert_array_equal(yt, d.yt)


@pytest.mark.skipif(os.environ.get("BOOSTPATHS_100_AUDIT") != "1", reason="requires public data")
def test_all_78_splits(monkeypatch):
    digest = sha256()
    large = profiles = capped = 0
    for task in panel.tasks():
        frame, labels = panel._prepare(task)
        assert frame.index.is_unique and not frame.isna().any().any()
        assert len(frame) == panel.metadata(task)["rows"]
        capped += int(len(frame) == 20_000)
        n_train = []
        with monkeypatch.context() as patch:
            patch.setattr(panel, "_prepare", lambda _: (frame, labels))
            for seed in (100011, 100012, 100013):
                d = panel.load_design(task, seed)
                n_train.append(len(d.y))
                assert set(d.y) == set(d.yt) == {0, 1}
                assert d.x.shape[1] == d.test.shape[1] == len(d.groups) <= 150
                assert np.isfinite(d.x).all() and np.isfinite(d.test).all()
                assert np.array_equal(np.unique(d.groups), np.arange(frame.shape[1]))
                assert not np.isin(panel._profile_keys(d.test), panel._profile_keys(d.x)).any()
                assert not np.isin(d.tr_rows, d.test_rows).any()
                cats = d.cat_features
                assert bool(cats) == (task in panel.categorical_tasks())
                assert cats == sorted(cats)
                if cats:
                    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                    encoder.fit(d.native_train.iloc[:, cats])
                for matrix, y, src, index in ((d.x, d.y, d.native_train, d.tr_rows),
                                              (d.test, d.yt, d.native_test, d.test_rows)):
                    pd.testing.assert_frame_equal(src, frame.loc[index].reset_index(drop=True))
                    np.testing.assert_array_equal(y, labels[frame.index.get_indexer(index)])
                    for j in set(range(frame.shape[1])) - set(cats):
                        np.testing.assert_array_equal(matrix[:, d.groups == j], src.iloc[:, [j]])
                    if cats:
                        np.testing.assert_array_equal(matrix[:, np.isin(d.groups, cats)],
                                                      encoder.transform(src.iloc[:, cats]))
                if seed == 100011:
                    features = np.vstack((d.x, d.test))
                    profiles += len(np.unique(panel._profile_keys(features)))
                    y = np.r_[d.y, d.yt]
                    for v in (0, 1):
                        assert not (features[y == v].min(0) > features[y != v].max(0)).any()
                for b in (d.x, d.y, d.test, d.yt, d.groups, d.tr_rows, d.test_rows):
                    digest.update(str((b.shape, b.dtype.str)).encode())
                    digest.update(np.ascontiguousarray(b).view("u1"))
        large += min(n_train) > 2000
    assert (large, profiles, capped) == (15, 109293, 3)
    assert digest.hexdigest() == "dfba1d1fdf02740e57a3afa6c61acf5e62468793149161c4fb111a8ad3ba6793"
