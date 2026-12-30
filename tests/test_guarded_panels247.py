"""Contract and independent source-row checks. No fitting or network calls."""
from collections import defaultdict
from datetime import date, datetime, timedelta
from hashlib import sha256
from itertools import product
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from research.guarded247 import panels as p


EXPECTED = {
    "bundes": (15, 2347, 1147, "509af3065fc6aa10b4b0a1b5f4714989dc1662cea964b64dcad48e30b7e41c57"),
    "birdwatch": (9, 1098, 732, "d3930ebac7695c3e9b95e6304f3b54420f9c3614e176b9e0c5a94aa6147dd90c"),
    "pwtfall": (7, 375, 148, "db648b366f7d2f452557210c9c0b64db1ae522e8c4f0157bf164dcc8cab005e5"),
    "esflow": (7, 1036, 70, "b0765e05cd10ef5f320dddd827a8baad5f93fa18092f93349df2715507ec019c"),
    "beantrade": (4, 410, 247, "52e0bc1d4e907cf9834a1dac40667ebb0ba7e0bb1afe60e3e5bfa549f19954d7"),
    "biketime": (7, 773, 25, "1ad45d4feb4ce1c366e7ff50709f60e78d5c175b382d2e0b85b35d7c2d94f1c0"),
    "rain5city": (21, 760, 235, "59a20fe97ef8c755aea833f257945d4a89d73c9baec3fa169412943a592fb02a"),
    "ricefarm": (7, 246, 183, "03a1a9747029dd0313ee94f079245564aa8f03b671a4e5eb430b411b3724e5d3"),
}
cached = pytest.mark.skipif(any(not (p.CACHE/name).is_file() for name in p.SOURCES),
                            reason="Requires python -m research.guarded247.panels --fetch")


def test_offline_guards(monkeypatch):
    assert tuple(EXPECTED) == p.TASKS == tuple(p.FIELDS)
    monkeypatch.setattr(p, "urlopen", lambda *a, **k: pytest.fail("unexpected download"))
    for r in (-1, 3, 0., True, None):
        with pytest.raises(ValueError):
            p.load("bundes", r)
    with pytest.raises(ValueError):
        p.load("unknown")
    with pytest.raises(FileNotFoundError, match="fetch"):
        p._check_file("Bundesliga.csv", SimpleNamespace(is_file=lambda: False))
    with pytest.raises(ValueError, match="SHA-256"):
        p._check_file("Bundesliga.csv", SimpleNamespace(is_file=lambda: True, read_bytes=lambda: b"bad"))


def test_profile_collisions_including_float32_and_signed_zero():
    x = np.arange(3600.).reshape(900, 4)
    y = np.arange(900) % 2
    phase = np.repeat([0, 1, 2], 300)
    x[1] = x[0]   # Within-role duplicate is legal.
    p._audit(x, y, phase)
    for delta in (0., 1.e-10):
        x[301] = [-0., 1.+delta, 2., 3.]
        with pytest.raises(ValueError, match="profile"):
            p._audit(x, y, phase)
    with pytest.raises(ValueError, match="class"):
        p._audit(x, np.zeros_like(y), phase)


@cached
@pytest.mark.parametrize("task", EXPECTED)
def test_all_replicates_with_identical_test_and_changed_validation(task):
    digest, validations = sha256(), set()
    width, length, positives, expected = EXPECTED[task]
    for r in range(3):
        x, y, tr, va, test = p.load(task, replication=r)
        assert x.dtype == np.float64 and x.shape == (len(y), width)
        assert x.flags.c_contiguous and np.isfinite(x).all()
        assert 4 <= len(set(p.FIELDS[task])) == width <= 64
        assert 800 <= len(y) <= 300000
        assert all(a.dtype == np.int64 and a.ndim == 1 for a in (y, tr, va, test))
        np.testing.assert_array_equal(np.sort(np.r_[tr, va, test]), np.arange(len(y)))
        assert all(len(i) >= 100 and set(y[i]) == {0, 1} for i in (tr, va, test))
        keys = np.unique(x.astype(np.float32), axis=0, return_inverse=True)[1].ravel()
        assert sum(len(set(keys[i])) for i in (tr, va, test)) == len(set(keys))
        assert (len(test), y[test].sum()) == (length, positives)
        if r == 0:
            target = x[test], y[test]
        np.testing.assert_array_equal(x[test], target[0])
        np.testing.assert_array_equal(y[test], target[1])
        validations.add(sha256(x[va].tobytes()).digest())
        for arr in x, y, tr, va, test:
            digest.update(arr.astype(arr.dtype.newbyteorder("<"), copy=False).tobytes())
    assert len(validations) == 3 and digest.hexdigest() == expected


@cached
def test_club_history_never_uses_the_current_score():
    d = pd.read_csv(p.CACHE/"Bundesliga.csv")
    previous, expected, wins = defaultdict(list), [], []
    d["calendar"] = d.Date.str[:10]
    for row in d.sort_values(["calendar", "rownames"]).itertuples():
        if row.Year in (1963, 1986, 1998):
            continue
        day = date.fromisoformat(row.Date[:10])
        current = [row.Year, row.Round, day.month]
        for club, scored, other in [(row.HomeTeam, row.HomeGoals, row.AwayGoals),
                                    (row.AwayTeam, row.AwayGoals, row.HomeGoals)]:
            games = previous[club, row.Year]
            if len(games) >= 5:
                assert games[-1][0] < day
                current.extend([len(games), (day-games[-1][0]).days-1])
                current.extend(sum(g[i] for g in games[-5:]) for i in range(1, 5))
            games.append((day, scored, other, int(scored > other), int(scored == other)))
        if len(current) == 15:
            expected.append(current)
            wins.append(row.HomeGoals > row.AwayGoals)
    x, y, tr, va, te = p.load("bundes")
    np.testing.assert_array_equal(x, expected)
    np.testing.assert_array_equal(y, wins)
    assert x[tr, 0].max() < x[va, 0].min() <= x[va, 0].max() < x[te, 0].min()


@cached
@pytest.mark.parametrize("name,file,entity,fields,lags", [
    ("birdwatch", "bird_counts.csv", "species", ["count", "hours"], 4),
    ("pwtfall", "SumHes.csv", "country", ["gdp", "pop", "sr"], 2),
    ("beantrade", "coffee_imports.csv", "country", ["value"], 3),
])
def test_annual_windows_are_disjoint_and_strictly_backward(name, file, entity, fields, lags):
    d = pd.read_csv(p.CACHE/file)
    if name == "birdwatch":
        known = set(d.loc[(d.year < 1950) & (d["count"] > 0), "species"])
        d = d[d.species.isin(known)]
    if name == "beantrade":
        d = d[~d.country.isin(["USSR", "Yugoslavia SFR", "Netherlands Antilles (former)"])]
    d = d.sort_values(["year", entity])
    keys = list(zip(d.year, d[entity], strict=True))
    cells = dict(zip(keys, d[fields].to_numpy(), strict=True))
    for r in range(3):
        x, y, *parts = p.load(name, r)
        end = -1
        for ids in parts:
            years = set(x[ids, 0])
            assert min(years)-lags > end
            end = max(years)
            expected, labels = [], []
            for year, key in keys:
                if year not in years or any((year-j, key) not in cells for j in range(1, lags+1)):
                    continue
                past = [v for j in range(1, lags+1) for v in cells[year-j, key]]
                if name == "beantrade" and min(past) <= 0.:
                    continue
                expected.append([year, *past])
                value = cells[year, key][0]
                labels.append({"birdwatch": value > 0., "pwtfall": value < past[0],
                               "beantrade": value > past[0]}[name])
            np.testing.assert_array_equal(x[ids], expected)
            np.testing.assert_array_equal(y[ids], labels)


@cached
def test_chronological_trip_and_rain_labels():
    trips = pd.read_csv(p.CACHE/"nyc_bikes.csv", usecols=["start_time", "stop_time"]).sort_values("start_time")
    start = [datetime.fromisoformat(t.replace("Z", "+00:00")) for t in trips.start_time]
    stop = [datetime.fromisoformat(t.replace("Z", "+00:00")) for t in trips.stop_time]
    weather = pd.read_csv(p.CACHE/"Weather.csv").sort_values(["date", "city"])
    events = {(date.fromisoformat(t), c): ("Rain" in str(e), temp)
              for t, c, e, temp in zip(weather.date, weather.city, weather.events, weather.high_temp)}
    for r in range(3):
        x, y, tr, va, te = p.load("biketime", r)
        np.testing.assert_array_equal(y, [(b-a).total_seconds() > 1800 for a, b in zip(start, stop)])
        np.testing.assert_array_equal(x[:, :5], [[d.month, d.day, d.weekday(), d.hour, d.minute] for d in start])
        for a, b in ((tr, va), (va, te)):
            assert start[a[-1]] + timedelta(minutes=30) < start[b[0]]
        x, y, *parts = p.load("rain5city", r)
        last = date.min
        for ids in parts:
            dates = [date(*map(int, row)) for row in x[ids, :3]]
            assert min(dates)-timedelta(days=1) > last
            last = max(dates)
            for (day, city), i in zip(product(sorted(set(dates)), sorted(weather.city.unique())), ids, strict=True):
                assert y[i] == events[day, city][0]
                assert (x[i, -1], x[i, 3]) == events[day-timedelta(days=1), city]


@cached
def test_group_splits_and_independent_labels():
    firms = pd.read_csv(p.CACHE/"Snmesp.csv").sort_values(["year", "firm"])
    old = firms.loc[firms.year < 1990, ["n", "w", "y", "i", "k", "f"]].to_numpy()
    new = firms[firms.year > 1983]
    farms = pd.read_csv(p.CACHE/"RiceFarms.csv")
    for r in range(3):
        x, y, *parts = p.load("esflow", r)
        np.testing.assert_array_equal(x[:, 1:], old)
        np.testing.assert_array_equal(y, new.f < 0.)
        assert [len(set(new.firm.to_numpy()[ids])) for ids in parts] == [472, 118, 148]
        assert sum(len(set(new.firm.to_numpy()[ids])) for ids in parts) == new.firm.nunique()
        x, y, *parts = p.load("ricefarm", r)
        np.testing.assert_array_equal(y, farms.phosphate > 0.)
        assert "phosphate" not in p.FIELDS["ricefarm"] and "pphosph" not in p.FIELDS["ricefarm"]
        for column in (farms.id, farms.region):
            assert sum(len(set(column.to_numpy()[ids])) for ids in parts) == column.nunique()
