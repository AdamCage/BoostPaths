"""Source and design checks for the international part of study 182."""
from hashlib import sha256
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from research.field182 import world


EXPECTED = {
    "hdbfree": "28c04ac381903c1d7b9e76c2d60ead616ac79f6f7c3c74a83649295b874eb8d3",
    "vandusk": "f8de565cdc538e992b600e8000c98b04cca5584c88c59733dff3111b1484390f",
    "gdpdown": "668edea80301e630828922fbdb1927b2c112d74d6c247418cf4116c41472847a",
    "racepoints": "e8d9d48ec54bc581ef83c456603869a6e6184b77aa022fb3d8d5e9a980e51c01",
    "festmusic": "f66a4cf4e5781b642672deb2c4283046b667541e0f44673800104e07c095466c",
    "parisvote": "7854ffd20c149cd2b05b8010bed03defe9a2651ee3ae893ba3cbda753dd9cbdd",
    "parisfilm": "cc2523ae0838223c1345d989fc465702780205413c6d7d735ff84824527a7bd5",
    "mtluse": "a70b2bd02aa3f0f22aa201ea4c3ba70e47712bc99a8c632d6cee881228b4a8b6",
}


def test_coverage_and_changed_archive(tmp_path, monkeypatch):
    assert world.SEED == 182011 and tuple(EXPECTED) == world.TASKS
    with pytest.raises(ValueError, match="Unknown task"):
        world.load("missing")
    monkeypatch.setattr(world, "CACHE", tmp_path)
    (tmp_path / "sghdb").write_bytes(b"version 2")
    with pytest.raises(ValueError, match="SHA-256"):
        world.load("hdbfree")


def test_transitive_closure_and_independence():
    a, b = np.arange(2000), np.arange(2000)
    x = np.arange(8000, dtype=float).reshape(-1, 4)
    a[1] = a[0]
    b[2] = b[1]
    x[3] = x[2]
    args = list(x.T), a % 2, (a, b)
    folds = world._prepare(*args)[2]
    assert np.unique(folds[:4]).size == 1
    assert np.array_equal(folds, world._prepare(list(x.T), 1 - a % 2, (a, b))[2])
    assert np.bincount(world._partition(np.repeat(np.arange(100), 20))).tolist() == [1280, 320, 400]
    with pytest.raises(ValueError, match="One-class"):
        world._prepare(list(x.T), np.zeros(len(x)), (a, b))
    with pytest.raises(ValueError, match="Invalid group"):
        world._partition(np.zeros(50))


@pytest.fixture(scope="module")
def panel():
    if not all((world.CACHE / key).exists() for key in world.SOURCES):
        pytest.skip("Prepare the 182 international snapshots first")
    return {name: world.load(name) for name in world.TASKS}


@pytest.mark.parametrize("name", EXPECTED)
def test_complete_frozen_arrays_and_groups(name, panel):
    data = panel[name]
    x, y, test, yt, tr, val, groups = data
    assert sha256(b"".join(a.tobytes() for a in data)).hexdigest() == EXPECTED[name]
    assert x.dtype == test.dtype == np.float64 and all(
        a.dtype == np.int64 for a in (y, yt, tr, val, groups))
    assert 1500 <= len(y) + len(yt) <= 35000 and x.shape[1] == test.shape[1] == len(groups) <= 80
    assert 4 <= groups.max() + 1 <= 32
    assert np.array_equal(np.unique(groups), np.arange(groups.max() + 1))
    assert abs(len(test)/(len(test) + len(x)) - .2) < .02
    assert abs(len(val)/len(x) - .2) < .02
    assert np.array_equal(np.sort(np.r_[tr, val]), np.arange(len(y)))
    seen = set()
    for a, b in ((x[tr], y[tr]), (x[val], y[val]), (test, yt)):
        assert set(b) == {0, 1} and np.isfinite(a).all()
        current = set(map(tuple, a))
        assert not current.intersection(seen)
        seen |= current
    raw = world._BUILDERS[name]()
    features, labels, folds, fields = world._prepare(*raw)
    assert np.array_equal(features[folds != 2], x) and np.array_equal(features[folds == 2], test)
    assert np.array_equal(labels[folds != 2], y) and np.array_equal(labels[folds == 2], yt)
    assert np.array_equal(fields, groups)
    assert set(folds[folds != 2][tr]) == {0} and set(folds[folds != 2][val]) == {1}
    for key in raw[2] if isinstance(raw[2], tuple) else (raw[2],):
        assert len(set(zip(key, folds))) == len(set(key))


def test_country_year_lag_and_filter(panel):
    parts, labels, country = world._gdpdown()
    assert not set(country).intersection({"USA", "GUM", "VIR", "ASM", "PRI", "MNP"})
    def lookup(key):
        rows = json.loads(world._source(key).read_bytes())[1]
        return {(r["countryiso3code"], int(r["date"])): r["value"] for r in rows}

    growth = lookup("worldbank")
    assert [growth[c, t] < 0 for c, t in zip(country, parts[0])] == list(labels)
    for col, key in zip(parts[1:], ["FP.CPI.TOTL.ZG", "NE.EXP.GNFS.ZS", "NE.IMP.GNFS.ZS",
                                    "NV.IND.TOTL.ZS", "SP.POP.TOTL"], strict=True):
        prev = lookup(key)
        assert [prev[c, t-1] for c, t in zip(country, parts[0])] == list(col)


def test_scoring_positions_and_exclusion(panel):
    parts, labels, races = world._racepoints()
    with ZipFile(world._source("f1.zip")) as z:
        country = pd.read_csv(z.open("f1db-circuits.csv")).set_index("id").countryId
        track = pd.read_csv(z.open("f1db-races.csv")).set_index("id").circuitId
        r = pd.read_csv(z.open("f1db-races-race-results.csv"),
                        usecols=["raceId", "gridPositionNumber", "positionNumber"])
    assert not track.loc[races].map(country).eq("united-states-of-america").any()
    r = r.drop_duplicates(["raceId", "gridPositionNumber"], keep=False)
    positions = r.set_index(["raceId", "gridPositionNumber"]).positionNumber
    rank = positions.loc[list(zip(races, parts[-1]))].to_numpy()
    assert np.array_equal(labels, rank <= np.where(parts[0] < 2003, 6, np.where(parts[0] < 2010, 8, 10)))


def test_film_coordinates_are_uniform(panel):
    x, _, test, *_ = panel["parisfilm"]
    z = np.vstack([x, test])
    assert np.all((z[:, 0] > 48) & (z[:, 0] < 49))
    assert np.all((z[:, 1] > 2) & (z[:, 1] < 3))
    assert np.all(z[:, -1] >= 0)


def test_festival_cutoff_and_post_representatives(panel):
    x, _, test, *_ = panel["festmusic"]
    assert np.vstack([x, test])[:, 0].max() == 2019
    d = pd.read_csv(world._source("vancouver"), sep=";")
    d = d.loc[d.service_status.eq("In Service") & d.time_limit_9am_6pm.notna()]
    d = d.loc[d.groupby("post_feature_id").object_id.idxmin()].sort_values("object_id")
    assert len(d) == d.post_feature_id.nunique()
    _, y, keys = world._vandusk()
    assert list(d.mobile_payment_number) == list(keys[1])
    assert list(y) == [float(a[1:]) > float(b[1:]) for a, b in
                       zip(d.rate_9am_6pm, d.rate_6pm_10pm, strict=True)]
