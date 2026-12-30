"""Reproduce the external sources of 251, with offline guards for synthetic cases."""
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from research.corner251 import bench as b


# Width, size of common test, positives there, hash of all ordered arrays.
EXPECTED = {
    "ramen5": (31, 654, 180, "a65f170cc55fb4788c9a62a3047519e9d19704c91ef935ab58562621e57bf1d9"),
    "escwin": (8, 285, 11, "237dfd6d631aba153a31afd624885f6cd4be76ed638053b9c1f5fe4e8cef4904"),
    "kart30": (9, 252, 91, "d0205c47cb8e92c6810582db651895a89ec739d51acfeb3c0057f5c8f23fcf62"),
    "milkfall": (15, 300, 118, "53121d2edc3dea444468981fe485db78710fbbde649f80f515922d2c41ad4693"),
    "brewfall": (8, 237, 81, "04cfc0bab058f0a001845e92f06609f1fa288dcc6e8a676ef3d874f0b1329bac"),
    "macprice": (8, 254, 113, "50830fea7e0e3d5eb9f60fb7cfe7a9f9d21d80c4d3a8ac9a950f01ae212a5eab"),
    "novasea": (16, 4507, 2287, "7f3304c7028da905bffa7edeb8ea964784f83843086c621d63ee8459e3b085f7"),
    "clemfrost": (19, 6090, 875, "c3e08c25bdcce2c7cdfa139b97e5f770c9258a3899806ff74f61feea6d10f442"),
    "vicload": (20, 5543, 2732, "da249e4a643adf8f584e4bba3fd0b17893fe281cc4d75a8ae0203a44f9e70e31"),
    "stockfall": (19, 1512, 622, "b375765f8b17690af3b383eeca0286e60d2b9b96d9c06acbe6386703f80fa538"),
    "calls5": (12, 5966, 2755, "86659c2086af2451571f1f41893dcffe59c7433191d2e75f06a612f4441cb545"),
}
cached = pytest.mark.skipif(any(not b._path(f).is_file() for f in b.SOURCES),
                            reason="Requires python -m research.corner251.bench --fetch")


def test_offline_and_guardrails(monkeypatch):
    assert tuple(EXPECTED) == b.TASKS
    assert len({b._path(k) for k in b.SOURCES}) == len(b.SOURCES)
    monkeypatch.setattr(b, "urlopen", lambda *a, **k: pytest.fail("unexpected download"))
    monkeypatch.setattr(b, "CACHE", b.CACHE / "absent")
    for bad in [True, ".0", 3, 0., -1, None]:
        with pytest.raises(ValueError):
            b.load("brewfall", bad)
    with pytest.raises(ValueError):
        b.load("unknown")
    with pytest.raises(FileNotFoundError):
        b.load("ramen5")
    with pytest.raises(ValueError, match="SHA-256"):
        b._check("brewfall", b.Path(__file__))


def test_float32_crossing_and_empty_class(monkeypatch):
    x = np.arange(1500.).reshape(300, 5)
    y = np.arange(300)%2
    monkeypatch.setitem(b._BUILDERS, "escwin", lambda j: (x, y, np.arange(300)//100))
    x[250] = x[0]
    x[250, 0] = -0.
    x[250, 1] += 1.e-10
    with pytest.raises(ValueError, match="Cross-role"):
        b.load("escwin")
    x[250, 1] = 100
    y[100:200] = 1
    with pytest.raises(ValueError, match="Invalid partition"):
        b.load("escwin")


def test_history_never_crosses_gaps_or_parts():
    d = pd.DataFrame(dict(unit=["x"]*8, t=[0, 1, 2, 4, 5, 6, 7, 8], a=np.arange(8)))
    role = np.array([0]*5 + [1]*3)
    x = b._lag(d, ["unit"], "t", ["a"], (1, 2), role)
    assert role.tolist() == [-1, -1, 0, -1, -1, -1, -1, 1]
    np.testing.assert_array_equal(x[role >= 0], [[1, 0], [6, 5]])


def test_history_does_not_use_next_result_or_other_roles(monkeypatch):
    x = pd.DataFrame(dict(review_number=[1501, 1502, 2201, 2202, 2203, 2501],
                          brand="one", style="Pack", country="Japan",
                          variety=list("ABCDEF"), stars=[5., 5., 1., 5., 3., 1.]))
    monkeypatch.setattr(b, "_read", lambda *a, **k: x.copy())
    initial, y, role = b._ramen5(0)
    np.testing.assert_array_equal(role, [0, 0, 1, 1, 1, 2])
    np.testing.assert_array_equal(initial[:, 1:3], [[0, 0], [1, 1], [0, 0], [1, 0], [2, .5], [0, 0]])
    x.loc[3, "stars"] = 1.
    changed, later, _ = b._ramen5(0)
    np.testing.assert_array_equal(initial[:4], changed[:4])
    np.testing.assert_array_equal(initial[5:], changed[5:])
    assert y[3] and not later[3] and changed[4, 2] == 0


def test_final_is_ordered_by_appearance_and_ignores_scores(monkeypatch):
    d = pd.DataFrame(dict(year=[2004]*4+[2005]*2, section=["semi-final"]*2+["final"]*4,
                          artist_country=["B", "A"]*3, host_country="B", running_order=[2, 1]*3,
                          winner=[0, 0, 1, 0, 0, 1], rank=[1, 2, 1, 2, 2, 1]))
    monkeypatch.setattr(b, "_read", lambda *a, **k: d.copy())
    x, y, _ = b._escwin(0)
    np.testing.assert_array_equal(y, [0, 1, 1, 0])
    np.testing.assert_array_equal(x[:, 1], [1, 2, 1, 2])
    np.testing.assert_array_equal(x[:, 6], [0., 0., 0., 1.])
    d["rank"] = 9999
    d.loc[4:, "winner"] = [1, 0]
    np.testing.assert_array_equal(b._escwin(0)[0], x)


def test_kart_daily_collapse_and_right_censoring(monkeypatch):
    d = pd.DataFrame(dict(track="X", type="Single Lap", shortcut="No", time=[8, 7, 6, 5, 4, 3, 2],
                         date=["2014-11-01", "2014-11-01", "2014-12-01", "2014-12-31",
                               "2015-01-01", "2015-02-01", "2018-01-01"]))
    monkeypatch.setattr(b, "_read", lambda *a, **k: d.copy())
    x, later, role = b._kart30(0)
    np.testing.assert_array_equal(role, [0, 0, -1, 1, 1, -1])
    np.testing.assert_array_equal(later[role >= 0], [1, 1, 0, 0])
    assert x[0, 5] == 7 and x[0, 6] == 2
    assert x[3, -2] == x[3, -1] == 0
    assert x[4, -1] == 31


def test_states_are_indivisible_and_fixed_in_test():
    states = np.repeat(np.arange(1, 52), 30)
    validation = []
    for j in range(3):
        assignments = b._brew_roles(states, j).reshape(-1, 30)
        assert np.all(assignments == assignments[:, :1])
        np.testing.assert_array_equal(np.bincount(assignments[:, 0]), [32, 9, 10])
        test = np.flatnonzero(assignments[:, 0] == 2)
        if not j:
            reference = test
        np.testing.assert_array_equal(test, reference)
        validation.append(tuple(np.flatnonzero(assignments[:, 0] == 1)))
    assert len(set(validation)) == 3


def test_price_requires_two_consecutive_releases_in_same_currency(monkeypatch):
    d = pd.DataFrame(dict(iso_a3=["ABC"]*6+["XYZ"]*5, currency_code=["a"]*3+["b"]*3+["c"]*5,
                          date=[f"2000-0{i}-01" for i in [1,2,3,4,5,6,1,2,4,5,6]],
                          local_price=np.arange(11)+1, dollar_price=8., dollar_ex=1.))
    monkeypatch.setattr(b, "_read", lambda *a, **k: d.copy())
    x, y, role = b._macprice(0)
    np.testing.assert_array_equal(np.flatnonzero(role >= 0), [2, 5, 10])
    np.testing.assert_array_equal(x[2, 2:], [2, 1, 8, 1, 1, 8])
    d.loc[2, ["local_price", "dollar_price", "dollar_ex"]] = [1, 2, 3]
    changed, later, _ = b._macprice(0)
    assert y[2] and not later[2]
    np.testing.assert_array_equal(x[role >= 0], changed[role >= 0])


def test_calls_do_not_reuse_yesterday_or_the_current_reading(monkeypatch):
    t = pd.date_range("2003-08-03 07:00", periods=14, freq="5min")
    d = pd.DataFrame(dict(DateTime=t.append(t+pd.Timedelta(days=1)), Calls=np.arange(28)))
    monkeypatch.setattr(b, "_read", lambda *a, **k: d.copy())
    x, y, role = b._calls5(0)
    np.testing.assert_array_equal(np.flatnonzero(role >= 0), [12, 13, 26, 27])
    np.testing.assert_array_equal(x[26, 4:], [25, 24, 23, 22, 21, 20, 17, 14])
    d.loc[26, "Calls"] = 24
    changed, later, _ = b._calls5(0)
    assert y[26] and not later[26]
    np.testing.assert_array_equal(x[26], changed[26])


@cached
def test_direct_lookup_across_clock_change():
    d = b._read("vicload").set_index("Time")
    x, y, _, _, te = b.load("vicload", 1)
    row, = te[(x[te, 0] == 2014) & (x[te, 1] == 10) & (x[te, 2] == 5) & (x[te, 4] == 1)]
    now = pd.Timestamp("2014-10-05T01:00:00Z")
    stamps = [(now-pd.Timedelta(hours=k)).strftime("%Y-%m-%dT%H:%M:%SZ")
              for k in (0, 1, 2, 3, 24, 48, 168, 336)]
    data = d.loc[stamps, ["Demand", "Temperature"]].to_numpy()
    np.testing.assert_array_equal(x[row, 6:], data[1:].ravel())
    assert y[row] == int(data[0, 0] > data[6, 0])


@cached
def test_direct_weekly_event_for_each_depth():
    d = b._read("novasea")
    d["when"] = pd.to_datetime(d.date)
    col, level = "mean_temperature_degree_c", "sensor_depth_at_low_tide_m"
    raw = d.set_index([level, "when"])[col]
    x, y, _, _, te = b.load("novasea", 0)
    for k in np.unique(x[te, 3]):
        row = te[x[te, 3] == k][0]
        t = pd.Timestamp(*x[row, :3].astype(int))
        past = [raw.at[(k, t-pd.Timedelta(days=i))] for i in (1, 2, 3, 5, 7, 14)]
        np.testing.assert_array_equal(x[row, 4::2], past)
        assert y[row] == int(raw.at[(k, t)] > past[4])


@cached
@pytest.mark.parametrize("task", EXPECTED)
def test_frozen_sources(task):
    width, length, ones, digest = EXPECTED[task]
    h, outer, inner = sha256(), set(), set()
    fields = b.FIELD_GROUPS.get(task, range(width))
    assert len(fields) == width and set(fields) == set(range(len(set(fields))))
    assert len(set(fields)) >= 4
    for j in range(3):
        x, y, tr, va, te = b.load(task, j)
        assert x.dtype == np.float64 and x.shape == (len(y), width)
        assert np.isfinite(x).all() and np.isfinite(x.astype("f4")).all()
        assert all(obj.dtype == np.int64 for obj in [y, tr, va, te])
        assert len(te) == length and y[te].sum() == ones
        assert all(len(i) >= 100 and set(y[i]) == {0, 1} for i in [tr, va, te])
        np.testing.assert_array_equal(np.sort(np.r_[tr, va, te]), np.arange(len(y)))
        # A second collision check using sets instead of sorting void views.
        z = x.astype("<f4")
        z[z == 0] = 0.
        seen = set()
        for i in (tr, va, te):
            part = set(map(bytes, z[i]))
            assert part.isdisjoint(seen)
            seen.update(part)
        if task != "brewfall":
            t = x[:, 0]
            if task in ("calls5", "macprice", "vicload", "novasea"):
                t = t*100+x[:, 1]
            assert t[tr].max() < t[va].min() and t[va].max() < t[te].min()
        outer.add(sha256(x[te].tobytes()+y[te].tobytes()).digest())
        inner.add(sha256(x[va].tobytes()+y[va].tobytes()).digest())
        for a in (x, y, tr, va, te):
            h.update(a.tobytes())
    assert len(outer) == 1 and len(inner) == 3
    assert h.hexdigest() == digest
