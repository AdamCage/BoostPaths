"""Independent data and timestamp checks for the external part of study 169."""
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from research.suite169 import extra


FROZEN = {
    "solarplant": "19b27671a5f3ad01db137d5a7c3b1c45a576cec3826a2ac8c3a7892c05fd08cc",
    "exotransit": "4447d7ef557cedcc07dfa03ff046197607c69d9287c2689b9bf54ed5b3d5cc62",
    "quarry": "e91ff2273f3e0d3b21bbc2397b7f85108d999c5259c302ca06178ce83ac50891",
    "railgate": "c98e19923e94b7eaa9bd55f7e11f117c3b7abef15fcdd12ef0ddee988f193c85",
    "ukfrost": "e8ebb56821a96f138449f104320ec5e9d520bbbedcc29f4ee90204805eb7103a",
    "sncfcancel": "f2e7b1cf20c8fe236c80d496d54da93e2ba85ccfd99cbe156368108668caa03d",
    "roughsea": "a4b4c608f9c6402aa2a32f71b46b6c26850560a41ed21157e9c02368df4daec8",
    "ifaflow": "c552adf45b25edfcb135f30454062f4d6850d42cd97f578e34e49d87061e3a69",
}


def test_unknown_name_and_invalid_cache(tmp_path, monkeypatch):
    assert set(extra.TASKS) == set(FROZEN)
    with pytest.raises(ValueError, match="Unknown task"):
        extra.load("bad")
    monkeypatch.setattr(extra, "CACHE", tmp_path)
    (tmp_path/"rail.csv").write_bytes(b"other version")
    with pytest.raises(ValueError, match="SHA-256"):
        extra.load("sncfcancel")


def test_group_selection_without_labels_and_contamination_check():
    keys = np.repeat(np.arange(100), 60)
    folds = extra._partition(keys)
    assert np.array_equal(folds, extra._partition(keys))
    assert np.all(np.ptp(folds.reshape(100, 60), axis=1) == 0)
    assert np.bincount(folds).tolist() == [3840, 960, 1200]
    x = np.arange(6000*4).reshape(6000, 4)
    x[np.flatnonzero(folds == 2)[0]] = x[np.flatnonzero(folds == 1)[0]]
    with pytest.raises(ValueError, match="profiles"):
        extra._prepare(x, np.arange(6000) % 2, folds, None)


@pytest.fixture(scope="module")
def panel():
    if not all((extra.CACHE/f).exists() for f in extra.SOURCES):
        pytest.skip("Prepare the 169 v1 archives first")
    return {name: extra.load(name) for name in extra.TASKS}


def _parts(data):
    x, y, test, yt, tr, val, _ = data
    return ((x[tr], y[tr]), (x[val], y[val]), (test, yt))


def _disjoint(matrices):
    seen = set()
    for matrix in matrices:
        keys = set(map(tuple, matrix))
        assert not keys & seen
        seen.update(keys)


@pytest.mark.parametrize("name", FROZEN)
def test_arrays_and_profiles(panel, name):
    arrays = panel[name]
    x, y, test, yt, tr, val, g = arrays
    assert sha256(b"".join(a.tobytes() for a in arrays)).hexdigest() == FROZEN[name]
    assert all(a.dtype == np.int64 and a.ndim == 1 for a in (tr, val, y, yt, g))
    assert all(a.dtype == np.float64 and np.isfinite(a).all() for a in (x, test))
    assert 5000 <= len(x)+len(test) <= 100000
    assert x.shape[1] == test.shape[1] == len(g) <= 64
    assert 4 <= g.max()+1 <= 32
    np.testing.assert_array_equal(np.unique(g), np.arange(g.max()+1))
    np.testing.assert_array_equal(np.sort(np.r_[tr, val]), np.arange(len(y)))
    for a, b in _parts(arrays):
        assert len(a) == len(b)
        np.testing.assert_array_equal(np.unique(b), [0, 1])
    _disjoint(a for a, _ in _parts(arrays))


def test_spatial_cells_stations_stars(panel):
    for task, mult in (("solarplant", .5), ("railgate", 2), ("quarry", 4)):
        _disjoint(np.floor(x[:, :2]*mult) for x, _ in _parts(panel[task]))
    _disjoint(x[:, 2:] for x, _ in _parts(panel["ukfrost"]))
    raw = pd.read_csv(extra.CACHE/"planets.csv")
    df = raw[raw.disc_year <= 2025].dropna(subset=["st_teff", "st_mass", "st_rad", "sy_dist", "sy_vmag"])
    host = df.hostname.to_numpy()
    features, _, folds, _ = extra._exotransit()
    assert len(features) == len(host)
    _disjoint(host[folds == k, None] for k in range(3))


def test_cancel_previous_month_with_full_month_gap(panel):
    original = pd.read_csv(extra.CACHE/"rail.csv")
    original["t"] = original.year*12 + original.month
    current = original[["departure_station", "arrival_station", "t", "num_of_canceled_trains"]].copy()
    current["t"] -= 1
    joined = original.merge(current, on=["departure_station", "arrival_station", "t"],
                            validate="one_to_one", suffixes=("", "_next"))
    joined = joined.set_index(["t", "journey_time_avg", "total_num_trips", "num_late_at_departure",
                               "num_arriving_late", "num_of_canceled_trains"])
    used = set()
    for x, y in _parts(panel["sncfcancel"]):
        t = x[:, 0]*12 + x[:, 1]
        dates = set(t) | set(t-1)
        assert not used.intersection(dates)
        used.update(dates)
        check = joined.loc[list(map(tuple, np.column_stack((t-1, x[:, 2:]))))]
        np.testing.assert_array_equal(y, check.num_of_canceled_trains_next > 0)


def test_sea_exact_six_hour_future(panel):
    raw = pd.concat([pd.read_csv(extra.CACHE/f, sep=r"\s+", skiprows=[1])
                     for f in ("ndbc20.gz", "b2021.gz", "b2022.gz", "b2023.gz")])
    obs = raw[raw.mm == 40].set_index(["#YY", "MM", "DD", "hh"])
    for (x, y), years in zip(_parts(panel["roughsea"]), [{2020, 2021}, {2022}, {2023}]):
        assert set(x[:, 0]) == years
        date = pd.to_datetime(dict(year=x[:, 0], month=x[:, 1], day=x[:, 2], hour=x[:, 3]))
        future = (date + pd.Timedelta(hours=6)).dt
        assert set(future.year) == years
        labels = obs.loc[list(zip(future.year, future.month, future.day, future.hour)), "WVHT"]
        assert labels.between(0, 98).all()
        np.testing.assert_array_equal(y, labels >= 2.5)


def test_ifa_previous_local_day_and_calendar_boundaries(panel):
    for (x, y), years in zip(_parts(panel["ifaflow"]), [{2020, 2021, 2022}, {2023}, {2024}]):
        assert set(x[:, 0]) == years
        assert x[:, 1].min() == 2
        for year in years:
            raw = pd.read_csv(extra.CACHE/f"gb{year}.csv")
            raw["day"] = pd.factorize(raw.SETTLEMENT_DATE)[0]+1
            byday = raw.pivot(index="day", columns="SETTLEMENT_PERIOD", values="IFA_FLOW")
            mask = x[:, 0] == year
            day = x[mask, 1].astype(int)
            period = x[mask, 3].astype(int)
            count = byday.count(axis=1).to_numpy()
            assert np.all(count[day-2] == 48) and np.all(count[day-1] == 48)
            np.testing.assert_array_equal(y[mask], byday.to_numpy()[day-1, period-1] > 0)
            np.testing.assert_array_equal(x[mask, -1], byday.to_numpy()[day-2, period-1])
