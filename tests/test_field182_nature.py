"""Checks on the fixed nature panel, never fitting classifiers."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

from research.field182 import nature


FROZEN = {
    "rrmode": "6f3e974bce9093da417c836d59694ff63b63e0307e84a556fca9196fc414cf98",
    "reef": "4760213a4bf2eabee4c0d215b776b56c69e59fcd82cd703f5e587056b8356072",
    "front": "c2b9bf551329f7f8fc0c1c72bb093dbb74eb2534e747a08dff7822c84de43772",
    "ca8h": "89e25e7ac564029c52865277156b37b45f04b193ad006070f9d11f35aeeed50a",
    "arctic": "dc5ba79a37fd35b371a29679838fbecdd5262b1b60576666de005286c615bd74",
    "bernsummer": "d64f12d150454836735273ff93c3011f7ec3722be401f7e56af45172481a6ce1",
    "kpstorm": "65c6a6a5394e6640504408e1f38f96e4b208b0bb1b4883b16ea2ac872b433671",
    "river": "a62d292433e4d68be5bd9b5dcc0dd466ebd06f3577332d1956069a061c36f7a9",
}


def test_unknown_name_and_invalid_cache(tmp_path, monkeypatch):
    assert set(FROZEN) == set(nature.TASKS)
    with pytest.raises(ValueError, match="Unknown task"):
        nature.load("bad")
    monkeypatch.setattr(nature, "CACHE", tmp_path)
    (tmp_path/"stars.txt").write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA-256"):
        nature.load("rrmode")


def test_timestamp_and_new_days_ignored_but_revisions_detected():
    def window(timestamp, value, tail):
        raw = {"timestamp": timestamp, "station": {"id": 39001}, "data-type": {"id": "gdf"},
               "data-stream": ["2024-01-01", value, "2025-01-01", tail]}
        return nature._window("thames.json2", json.dumps(raw).encode())
    assert window("a", 1, 2) == window("b", 1, 3)
    assert window("a", 1, 2) != window("a", 2, 2)


def test_grouping_and_encoded_collisions():
    keys = np.repeat(np.arange(100), 30)
    folds = nature._partition(keys)
    assert np.array_equal(folds, nature._partition(keys))
    assert np.all(np.ptp(folds.reshape(100, 30), axis=1) == 0)
    assert np.bincount(folds).tolist() == [1920, 480, 600]
    x = np.arange(12000).reshape(-1, 4)
    x[np.flatnonzero(folds == 2)[0]] = x[np.flatnonzero(folds == 1)[0]]
    with pytest.raises(ValueError, match="profiles"):
        nature._prepare(x, np.arange(len(keys)) % 2, folds, None)


@pytest.fixture(scope="module")
def panel():
    if not all((nature.CACHE/f).exists() for f in nature.SOURCES):
        pytest.skip("Prepare the 182 nature v1 archives first")
    return {name: nature.load(name) for name in nature.TASKS}


@pytest.mark.parametrize("name", FROZEN)
def test_frozen_arrays_and_assignments(panel, name):
    parts = panel[name]
    x, y, test, yt, tr, val, groups = parts
    assert x.dtype == test.dtype == np.float64
    assert all(a.dtype == np.int64 and a.ndim == 1 for a in (y, yt, tr, val, groups))
    assert np.isfinite(x).all() and np.isfinite(test).all()
    assert x.shape == (len(y), len(groups)) and test.shape == (len(yt), len(groups))
    assert 4 <= len(np.unique(groups)) <= 32 and len(groups) <= 80
    assert np.array_equal(np.unique(groups), np.arange(groups.max()+1))
    assert np.array_equal(np.sort(np.r_[tr, val]), np.arange(len(y)))
    assert all(set(t) == {0, 1} for t in (y[tr], y[val], yt))
    assert 1500 <= len(y) + len(yt) <= 35000
    assert abs(len(yt)/(len(y)+len(yt)) - .2) < .02
    assert abs(len(val)/len(y) - .2) < .02
    pieces = (x[tr], x[val], test)
    assert sum(len(np.unique(a, axis=0)) for a in pieces) == len(np.unique(np.vstack(pieces), axis=0))
    scale = {"rrmode": 2, "reef": 1, "front": 10, "ca8h": 1}.get(name)
    if scale:
        blocks = [set(map(tuple, np.floor(a[:, :2]*scale))) for a in pieces]
        assert sum(map(len, blocks)) == len(set.union(*blocks))
    else:
        assert x[tr, 0].max() < x[val, 0].min() <= x[val, 0].max() < test[:, 0].min()
    h = sha256()
    for a in parts:
        h.update(np.asarray(a.shape, dtype="<i8").tobytes())
        h.update(a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes())
    assert h.hexdigest() == FROZEN[name]


@pytest.mark.parametrize("name", ("arctic", "kpstorm", "bernsummer", "river"))
def test_targets_on_actual_future_dates(panel, name):
    x, y, test, yt, *_ = panel[name]
    rows = np.vstack((x, test))
    dates = pd.DatetimeIndex(pd.to_datetime(dict(zip(("year", "month", "day"), rows[:, :3].T))))
    assert dates.is_unique and dates.is_monotonic_increasing

    def times(delta):
        target = dates + pd.to_timedelta(delta, unit="D")
        assert (dates.year == target.year).all()
        return target

    if name == "arctic":
        a = pd.read_csv(nature.CACHE/"ice.csv", skiprows=[1], skipinitialspace=True, usecols=range(5))
        s = pd.Series(a.Extent.to_numpy(), index=pd.to_datetime(a[["Year", "Month", "Day"]]))
        expected = s.loc[times(8)].to_numpy() < s.loc[times(1)].to_numpy()
        for col, offset in enumerate((0, -1, -7), 3):
            assert np.array_equal(s.loc[times(offset)].to_numpy(), rows[:, col])
    elif name == "bernsummer":
        a = pd.read_csv(nature.CACHE/"ber.csv", sep=";")
        s = pd.Series(a.tre200dx.to_numpy(), index=pd.to_datetime(a.reference_timestamp, dayfirst=True))
        expected = s.loc[times(2)].to_numpy() >= 25.
        assert np.array_equal(s.loc[dates].to_numpy(), rows[:, 4])
    elif name == "kpstorm":
        a = pd.read_csv(nature.CACHE/"gfz.txt", sep=r"\s+", comment="#", header=None)
        a.index = pd.to_datetime(dict(year=a[0], month=a[1], day=a[2]))
        expected = (a.loc[times(1), 7:14].to_numpy() >= 5).any(axis=1)
        assert np.array_equal(a.loc[dates, 7:14].to_numpy(), rows[:, -8:])
        assert np.array_equal(a.loc[dates, 25].to_numpy(), rows[:, 4])
    else:
        a = json.loads((nature.CACHE/"thames.json2").read_bytes())["data-stream"]
        s = pd.Series(a[1::2], index=pd.to_datetime(a[::2]))
        expected = s.loc[times(3)].to_numpy() > s.loc[times(2)].to_numpy()
        assert np.array_equal(s.loc[dates].to_numpy(), rows[:, 3])
        assert np.array_equal(s.loc[times(-1)].to_numpy(), rows[:, 4])
    assert np.array_equal(expected, np.r_[y, yt])


def test_ozone_maxima_on_different_dates(panel):
    x, y, test, yt, *_ = panel["ca8h"]
    a = pd.read_csv(nature.CACHE/"aero.zip", encoding="latin1", low_memory=False)
    a = a[(a["State Code"] == 6) & (a.POC == 1) & (a["Observation Percent"] >= 75)
          & (a["Event Type"] != "Excluded") & (a["Pollutant Standard"] == "Ozone 8-hour 2015")]
    keyed = a.assign(day=pd.to_datetime(a["Date Local"]).dt.day_of_year)
    maxima = keyed.groupby(["Latitude", "Longitude", "day"])["1st Max Value"].agg(["min", "max"])
    rows = np.vstack((x, test))
    for delta in (0, 2):
        keys = pd.MultiIndex.from_arrays([rows[:, 0], rows[:, 1], rows[:, 2]+delta])
        hits = maxima.loc[keys].to_numpy()
        unique = hits[:, 0] == hits[:, 1]
        assert unique.mean() > .99
        if not delta:
            assert np.array_equal(hits[unique, 0], rows[unique, 4])
        else:
            assert np.array_equal(hits[unique, 0] > .070, np.r_[y, yt][unique])
