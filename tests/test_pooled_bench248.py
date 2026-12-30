"""Source checks and independent guards against leakage in study 248."""
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from research.pooled248 import bench as b


# Each digest covers X,y,train,validation,test in order for all three replications.
EXPECTED = {
    "brandpick": (12, 155, 73, "5fcf29baf81e3d25cf87c5866debbbaa536f05135beba20c64aa570c0f72c4b0"),
    "sandduo": (12, 15072, 7681, "a8401e7483b66ed8aaffbc2ce692cfd6fe744e54ca70de692298930a19c30914"),
    "bwaysell": (17, 9447, 1788, "889f35712ac1c824e4f72a4c9cd2f730ebef3c0a6a62724f4758daa5ca1e049f"),
    "roadslow": (23, 1866, 100, "04ca897c17e7a083f66360ca8e5ccec46dd50ae6fcc1ee7caa3f46f5585c6ff0"),
    "deair": (12, 5998, 3271, "e28b6b34e576cae56c021a11512494f7bff586bb78792fd02b40b00343aef2b6"),
    "parkfall": (5, 2147, 880, "3b70d13cf7d03ed76c02ff939c79e41c0bfb98d9693e3069fd9e93371b5dc6ca"),
    "gasstep": (11, 834, 415, "9863355c0781fff0d878c6e4f23e05b26a8f64ff3b4bca448478fca8b588dac8"),
    "autrips": (6, 3344, 162, "e152b4eac73a2cf3db84a1a73f533f071bb0ff7ee9deb3afafe94290b4bda6b5"),
    "ausales": (9, 1298, 538, "cff6b0d7e2a0fb00e248fd2278b84ea138f59b82fd6be02edb8ac84de1056af9"),
}
cached = pytest.mark.skipif(any(not b._path(t).is_file() for t in EXPECTED),
                            reason="Requires python -m research.pooled248.bench --fetch")


def test_offline_guard(tmp_path, monkeypatch):
    assert tuple(EXPECTED) == b.TASKS
    monkeypatch.setattr(b, "CACHE", tmp_path)
    monkeypatch.setattr(b, "urlopen", lambda *a, **k: pytest.fail("unexpected download"))
    for bad in (-1, 3, 0., True, "2", None):
        with pytest.raises(ValueError):
            b.load("deair", bad)
    with pytest.raises(ValueError):
        b.load("unknown")
    with pytest.raises(FileNotFoundError):
        b.load("deair")
    path = b._path("brandpick")
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA-256"):
        b.fetch()
    assert path.read_bytes() == b"bad"


def test_collision_after_rounding_or_signed_zero(monkeypatch):
    x = np.arange(1500.).reshape(300, 5)
    x[-1] = x[0]
    x[-1, 0] = -0.
    x[-1, 1] += 1.e-10
    monkeypatch.setitem(b._BUILDERS, "deair", lambda j: (x, np.arange(300)%2, np.arange(300)//100))
    with pytest.raises(ValueError, match="Cross-role"):
        b.load("deair")


def test_windows_must_restart_on_gaps_and_at_role_boundaries():
    d = pd.DataFrame(dict(unit=["a"]*7+["b"]*3, t=[0, 1, 2, 4, 5, 6, 7, 4, 5, 6], obs=np.arange(10)))
    role = np.array([0]*6+[1]*4)
    observed = b._lag(d, ["unit"], "t", ["obs"], (1, 2), role)
    assert role.tolist() == [-1, -1, 0, -1, -1, 0, -1, -1, -1, 1]
    assert observed[role >= 0].tolist() == [[1, 0], [4, 3], [8, 7]]


def test_swapping_winner_and_loser_reverses_target_but_not_current_features(monkeypatch):
    # Input stores winners in the first two columns. No result or rank can enter X.
    d = pd.DataFrame(dict(year=[2012, 2012, 2013, 2014, 2015, 2016, 2017],
                          gender="M", circuit="AVP",
                          w_player1=["A", "A", "A", "D", "B", "B", "C"],
                          w_player2=["B", "C", "B", "C", "A", "C", "B"],
                          l_player1=["C", "B", "D", "A", "C", "D", "A"],
                          l_player2=["D", "D", "C", "B", "D", "A", "D"]))
    d["date"] = d.year.astype(str)+"-05-01"
    monkeypatch.setattr(b, "_read", lambda *a, **k: d.copy())
    x, y, role = b._sandduo(0)
    assert role.tolist() == [-1, -1, -1, 1, 1, -1, 2]
    assert x[-1, 4:].tolist() == [1, 0, 1, 0, 1, 1, 1, 1]
    assert not y[-1]
    d.iloc[-1, 3:7] = d.iloc[-1, [5, 6, 3, 4]].to_numpy()
    other, flipped, rest = b._sandduo(0)
    np.testing.assert_array_equal(x, other)
    np.testing.assert_array_equal(role, rest)
    assert flipped[-1] and np.array_equal(flipped[:-1], y[:-1])


@cached
@pytest.mark.parametrize("task", EXPECTED)
def test_source(task):
    width, length, positive, digest = EXPECTED[task]
    h, outer, inner = sha256(), set(), set()
    for j in range(3):
        x, y, tr, va, te = arrays = b.load(task, j)
        assert x.dtype == np.float64 and x.shape == (len(y), width)
        for i in arrays[1:]:
            assert i.dtype == np.int64 and i.ndim == 1
        assert len(te) == length and y[te].sum() == positive
        assert all(len(i) >= 100 and set(y[i]) == {0, 1} for i in (tr, va, te))
        np.testing.assert_array_equal(np.sort(np.r_[tr, va, te]), np.arange(len(y)))
        for mat in (x, x.astype("f4")):
            assert np.isfinite(mat).all()
            codes = np.unique(mat, axis=0, return_inverse=True)[1]
            assert sum(len(np.unique(codes[ix])) for ix in (tr, va, te)) == len(np.unique(codes))
        if task != "brandpick":
            # First one, two or three columns form the calendar index.
            digits = {"bwaysell": 3, "gasstep": 3, "deair": 3}.get(task, 1)
            for a, c in ((tr, va), (va, te)):
                assert max(map(tuple, x[a, :digits])) < min(map(tuple, x[c, :digits]))
        for v in arrays:
            h.update(v.tobytes())
        outer.add(sha256(x[te].tobytes()+y[te].tobytes()).digest())
        inner.add(sha256(x[va].tobytes()).digest())
    assert len(outer) == 1 and len(inner) == 3 and h.hexdigest() == digest


@cached
def test_brand_buyers_and_profiles():
    d = pd.read_csv(b._path("brandpick"))
    raw = d.iloc[:, 2:-1].to_numpy(dtype=float)
    for j in range(3):
        x, y, role = b._brandpick(j)
        np.testing.assert_array_equal(raw, x)
        np.testing.assert_array_equal(y, d.choice.eq("private"))
        buyers = [set(d.id[role == r]) for r in range(3)]
        assert sum(map(len, buyers)) == len(set.union(*buyers))
        # All held-out offers are novel, even with respect to discarded validation rows.
        offers = set(map(tuple, raw[role == 2].astype("f4")))
        others = set(map(tuple, raw[~d.id.isin(buyers[2])].astype("f4")))
        assert not offers.intersection(others)


@cached
def test_broadway_respects_theatre_and_week():
    d = pd.read_csv(b._path("bwaysell"))
    d["week_ending"] = pd.to_datetime(d.week_ending)
    d = d.set_index(["week_ending", "show", "theatre"]).sort_index()
    x, y, role = b._bwaysell(0)
    for i in np.flatnonzero(role >= 0)[::271]:
        day, show, theatre = d.index[i]
        assert bool(y[i]) == (d.iloc[i].pct_capacity >= 1)
        for back in (1, 2):
            row = d.loc[(day-pd.Timedelta(days=back*7), show, theatre)]
            np.testing.assert_array_equal(x[i, 3+7*(back-1):3+7*back], row[b._THEATRE])


@cached
def test_two_australian_surveys_have_no_common_year():
    for j in range(3):
        assert b.load("ausales", j)[0][:, 0].max() < b.load("autrips", j)[0][:, 0].min()


@cached
def test_visit_and_fuel_windows_with_direct_calendar_lookup():
    d = pd.read_csv(b._path("parkfall"))
    visits = {(k, int(t)): v for k, t, v in zip(d.unit_code, d.year, d.visitors) if t != "Total"}
    expected = []
    for (park, year), count in sorted(visits.items(), key=lambda p: p[0][::-1]):
        if year-4 < (2007 if year >= 2007 else 1999 if year >= 1999 else 1904):
            continue
        h = [visits.get((park, year-j)) for j in range(1, 5)]
        if None not in h:
            expected.append([year, *h, int(count < h[0])])
    x, y, *_ = b.load("parkfall")
    np.testing.assert_array_equal(np.column_stack((x, y)), expected)
    d = pd.read_csv(b._path("gasstep"))
    d = d[(d.fuel == "gasoline") & (d.formulation == "all") & (d.grade != "all")]
    prices = {(pd.Timestamp(t), g): v for t, g, v in zip(d.date, d.grade, d.price)}
    expected = []
    for (day, grade), p in sorted(prices.items()):
        if (day - pd.Timedelta(weeks=8)).year < (2020 if day.year >= 2020 else 2016 if day.year >= 2016 else 1990):
            continue
        h = [prices.get((day-pd.Timedelta(weeks=i), grade)) for i in range(1, 9)]
        if None not in h:
            expected.append([day.year, day.month, day.day, *h, int(p > h[0])])
    x, y, *_ = b.load("gasstep")
    np.testing.assert_array_equal(np.column_stack((x, y)), expected)


@cached
def test_air_target_and_traffic_inputs_from_same_site():
    d = pd.read_csv(b._path("deair"), usecols=["APT_ICAO", "FLT_DATE", "STATE_NAME", "FLT_TOT_1"])
    d = d[d.STATE_NAME == "Germany"].sort_values(["FLT_DATE", "APT_ICAO"])
    flights = {(a, pd.Timestamp(t)): v for a, t, v in zip(d.APT_ICAO, d.FLT_DATE, d.FLT_TOT_1)}
    x, y, role = b._deair(0)
    for i in np.flatnonzero(role >= 0)[::83]:
        r = d.iloc[i]
        t = pd.Timestamp(r.FLT_DATE)
        seen = [flights[r.APT_ICAO, t - pd.Timedelta(days=back)] for back in (1, 2, 7, 14)]
        np.testing.assert_array_equal(x[i, 4:].reshape(-1, 2).sum(axis=1), seen)
        assert bool(y[i]) == (r.FLT_TOT_1 > seen[2])
    s = pd.read_csv(b._path("roadslow")).sort_values(["Report Date", "Time Interval", "SiteId"])
    x, y, role = b._roadslow(0)
    np.testing.assert_array_equal(y, s["0 - 10 mph"] > 0)
    for i in np.flatnonzero(role >= 0)[::77]:
        for back in (1, 2):
            prior = s.iloc[i-4*back]
            assert s.iloc[i].SiteId == prior.SiteId
            np.testing.assert_array_equal(x[i, 5+9*(back-1):5+9*back], prior[b._ROAD])
