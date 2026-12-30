"""Independent checks for the additional study 251 sources."""
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from research.corner251 import extra as e


# Width, external size and positives, aggregate of 3 design hashes (X, y, tr, va, te).
EXPECTED = {
    "we90": (32, 1824, 599, "7e5264807b93387ceb2aca7f2aa3614f93510f4dde92b50fa65a293ef567d946"),
    "tvtype": (24, 759, 369, "83af0c51e9ed3aa7a70a77131daf7e0d9388a651d569e1d97594019ef66e14bf"),
    "craftipa": (53, 244, 64, "dc07f22eea57cc1ff9e03412a11dfdadd24557d5436bebe82cc4c751f548ecdc"),
    "coursefee": (13, 711, 633, "55eabb5364698eb0f8cccc69a2a613dbe8dfa2a8a7145e8ee742e8bed2d4d8cf"),
    "kcellar": (12, 4652, 1835, "ba5e35d057ebb2fa189275c72da1a7b2ca764b8732a786876bd2100ab269378c"),
    "breadcup": (20, 1997, 875, "4cf229da4d13939df2db22d617becc1f36655bc4b4d852ef712bd0fff926f598"),
    "casual": (55, 364, 347, "043beda7d7c2ba6a6f2a8732e23398282f8a60791b33aacb5b97cd3af6ae685d"),
    "manualuk": (5, 4946, 3216, "bd17f87291a3957d5098f8fd741099276fc0298bcc275545c08347948b380400"),
    "seatac": (9, 5088, 2223, "434034a8dd64ed03794d7bce8d8214c92f3eea0fe126e5b236f5a8dfe8545867"),
    "pjpeak": (9, 1274, 630, "30cec45e40df81d8e5b516397898549782da982cc286d33e5cb0ce394bc90640"),
    "indair": (34, 5729, 2868, "0ec9b9ff0d39383b0fc6b7aa4ac996be73e7f433b99118e953e82a9d97c145b6"),
}
FILES = dict(zip(EXPECTED, (
    "wine.zip", "netflix.zip", "craft.zip", "courses.zip", "king.zip", "bake.zip",
    "fashion2.zip", "cars.zip", "rain.zip", "load.zip", "air.zip"), strict=True))


def _digest(*arrays):
    h = sha256()
    for a in arrays:
        h.update(str((a.shape, a.dtype.str)).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


def test_contract_and_guard():
    assert tuple(EXPECTED) == e.TASKS
    with patch.object(e, "urlopen", side_effect=AssertionError("Network")):
        for j in (True, 1.0, -1, 3, "1", None):
            with pytest.raises(ValueError):
                e.load("breadcup", j)
        with pytest.raises(ValueError):
            e.load("unknown")
        with pytest.raises(FileNotFoundError):
            e._check("bake.zip", e.CACHE/"absent-251-file")
        with pytest.raises(ValueError, match="SHA-256"):
            e._check("bake.zip", Path(__file__))


def test_source_contract():
    assert set(FILES.values()) == set(e.SOURCES)
    for url, digest in e.SOURCES.values():
        assert url.startswith("https://")
        assert len(bytes.fromhex(digest)) == 32
    assert {t: len(set(v)) for t, v in e.FIELD_GROUPS.items()} == {
        "we90": 4, "tvtype": 6, "craftipa": 4, "coursefee": 7,
        "breadcup": 6, "casual": 4, "indair": 10}


def test_coffee_event_is_removed_before_counting():
    def order(coffee):
        items = ["Bread", "Tea", "Unknown"] + ["Coffee"]*coffee
        d = pd.DataFrame(dict(Transaction=1, Date="2017-03-10", Time="12:30:00", Item=items))
        # Supply all dictionary terms on a separate receipt.
        other = pd.DataFrame(dict(Transaction=2, Date="2017-03-11", Time="10:00:00",
                                  Item=list(e._FOOD)+["NONE", "Coffee"]))
        with patch.object(e, "_read", return_value=pd.concat([d, other], ignore_index=True)):
            return e._breadcup(0)
    x, y, _ = order(0)
    xx, yy, _ = order(2)
    np.testing.assert_array_equal(x, xx)
    assert x[0, 5:].sum() == 3 and not y[0] and yy[0]


def test_cellar_does_not_use_any_derived_area_or_price():
    d = pd.DataFrame(dict(id=[1, 2], date="20150401T000000", bedrooms=3, bathrooms=2,
                          sqft_lot=5800, floors=1, waterfront=0, view=0, condition=3, grade=7,
                          yr_built=1990, sqft_living=[1250, 1800], sqft_basement=[0, 550],
                          sqft_above=1250, price=[450000, 610000]))
    with patch.object(e, "_read", return_value=d):
        x, y, _ = e._kcellar(0)
    np.testing.assert_array_equal(x[0], x[1])
    assert y.tolist() == [False, True]


def test_next_day_only_by_city_and_date_and_within_split():
    d = pd.DataFrame(dict(City=["Chennai"]*4+["Delhi"]*2, Date=[
        "2019-09-27", "2019-09-28", "2019-09-30", "2019-10-01", "2019-10-02", "2019-10-03"],
        NO2=1., CO=2., SO2=3., O3=4., AQI=92.,
        AQI_Bucket=["Satisfactory", "Poor", "Poor", "Good", "Moderate", "Good"]))
    d["PM2.5"] = 20.
    with patch.object(e, "_read", return_value=d):
        x, y, phase = e._indair(0)
        d.loc[1, ["AQI", "AQI_Bucket"]] = [42., "Good"]
        other, target, _ = e._indair(0)
    assert phase.tolist() == [1, -1, -1, -1, 2, -1]
    assert y[0] and not target[0]
    np.testing.assert_array_equal(x[0], other[0])


def _dates(x):
    return pd.to_datetime(dict(zip(("year", "month", "day"), x[:, :3].astype(int).T)))


@pytest.mark.parametrize("task", EXPECTED)
def test_design(task):
    if not (e.CACHE/FILES[task]).exists():
        pytest.skip("Run python -m research.corner251.extra --fetch first")
    width, length, ones, digest = EXPECTED[task]
    parts, outer, inner = [], set(), set()
    groups = e.FIELD_GROUPS.get(task, tuple(range(width)))
    assert len(groups) == width and set(groups) == set(range(max(groups)+1)) and max(groups) >= 3
    for j in range(3):
        x, y, tr, va, te = arrays = e.load(task, j)
        assert x.dtype == np.float64 and x.shape == (len(y), width)
        assert all(i.dtype == np.int64 and i.ndim == 1 for i in arrays[1:])
        assert len(te) == length and y[te].sum() == ones
        assert all(len(ix) >= 100 and set(y[ix]) == {0, 1} for ix in (tr, va, te))
        np.testing.assert_array_equal(np.sort(np.r_[tr, va, te]), np.arange(len(y)))
        for mat in (x, x.astype("f4")):
            assert np.isfinite(mat).all()
            codes = np.unique(mat, axis=0, return_inverse=True)[1]
            assert sum(len(np.unique(codes[ix])) for ix in (tr, va, te)) == len(np.unique(codes))
            if task in ("we90", "craftipa", "casual", "manualuk"):
                assert len(np.unique(codes)) == len(y)
        if task in ("tvtype", "coursefee", "kcellar", "seatac", "pjpeak", "indair"):
            date = _dates(x)
            days = {"seatac": 5, "pjpeak": 9, "indair": 2}.get(task, 1)
            assert date[va].min()-date[tr].max() >= pd.Timedelta(days=days)
            assert date[te].min()-date[va].max() >= pd.Timedelta(days=days)
            if task == "seatac":
                source = e._read("rain.zip", "seattleWeather_1948-2017.csv")
                raw = source.set_index(pd.to_datetime(source.DATE))
                actual = raw.loc[date+pd.Timedelta(days=1)].RAIN.astype(int)
                np.testing.assert_array_equal(y, actual)
            if task == "pjpeak":
                h = e._read("load.zip", "PJME_hourly.csv")
                peak = h.PJME_MW.groupby(pd.to_datetime(h.Datetime).dt.normalize()).max()
                np.testing.assert_array_equal(x[:, 6], peak.loc[date])
                np.testing.assert_array_equal(y, peak.loc[date+pd.Timedelta(days=1)].to_numpy() > x[:, 6])
        if task == "casual":
            assert x[tr, 0].max() < x[va, 0].min() and x[va, 0].max() < x[te, 0].min()
        if task == "breadcup":
            assert np.all(x[:, 5:].sum(axis=1) >= 1)
            assert set(x[te, 0]) == {3, 4}
        if task in e.FIELD_GROUPS and task != "breadcup":
            for k in set(groups):
                ix = np.flatnonzero(np.asarray(groups) == k)
                if len(ix) > 1:
                    assert np.isin(x[:, ix], [0, 1]).all() and (x[:, ix].sum(axis=1) <= 1).all()
        parts.append(_digest(*arrays))
        outer.add(_digest(x[te], y[te]))
        inner.add(_digest(x[tr], y[tr], x[va], y[va]))
    assert len(outer) == 1 and len(inner) == 3
    assert sha256("".join(parts).encode("ascii")).hexdigest() == digest
