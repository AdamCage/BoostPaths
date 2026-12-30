"""Reproduce the external sources of 250, with offline guards for synthetic cases."""
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from research.common250 import bench as b


# Width, size of common test, positives there, hash of all ordered arrays.
EXPECTED = {
    "ewf": (14, 792, 354, "d67554b38a9e754d23c41fbafb6786b3e9d9348f1a24dd561cefc649ffeb5279"),
    "sevens": (13, 1108, 579, "8978525b6c1bf9ff516f453bc63d830519073e6463b9815d9b911126e9a44057"),
    "emmy": (21, 858, 172, "4c94d6800a1827d90b0c9ce9668b00f764954886c4f4133b6baa913c1a572401"),
    "spi9": (37, 5952, 1959, "c2674dac56ff7af94c04a71c1167df5813759c2e8bb63b91fcd3591ae132feaa"),
    "msrs": (21, 3553, 957, "6119e4b328c8987a602a4b393865078f30f5f174d85c1d372da000c21c6b70ab"),
    "melwalk": (13, 6670, 3235, "f5fdc1442327528fd8c8090e254ce8573912633882428b28bc676ee91bcbdf60"),
    "noxrise": (13, 1268, 625, "a82a155d45320015e4ca417d810971ec4c298a3b649b8048987f18e4c97c2b75"),
    "cartrade": (9, 750, 360, "49368803d813161a04cfdeec12773f0ec068563ced2ed4ce42951044321bdc03"),
}
cached = pytest.mark.skipif(any(not b._path(f).is_file() for f in b.SOURCES),
                            reason="Requires python -m research.common250.bench --fetch")


def test_offline_and_guardrails(monkeypatch):
    assert tuple(EXPECTED) == b.TASKS
    assert len({b._path(k) for k in b.SOURCES}) == len(b.SOURCES)
    monkeypatch.setattr(b, "urlopen", lambda *a, **k: pytest.fail("unexpected download"))
    monkeypatch.setattr(b, "CACHE", b.CACHE / "absent")
    for bad in [True, ".0", 3, 0., -1, None]:
        with pytest.raises(ValueError):
            b.load("msrs", bad)
    with pytest.raises(ValueError):
        b.load("unknown")
    with pytest.raises(FileNotFoundError):
        b.load("emmy")
    with pytest.raises(ValueError, match="SHA-256"):
        b._check("msrs", b.Path(__file__))


def test_float32_crossing_and_empty_class(monkeypatch):
    x = np.arange(1500.).reshape(300, 5)
    y = np.arange(300)%2
    monkeypatch.setitem(b._BUILDERS, "ewf", lambda j: (x, y, np.arange(300)//100))
    x[250] = x[0]
    x[250, 0] = -0.
    x[250, 1] += 1.e-10
    with pytest.raises(ValueError, match="Cross-role"):
        b.load("ewf")
    x[250, 1] = 100
    y[100:200] = 1
    with pytest.raises(ValueError, match="Invalid partition"):
        b.load("ewf")


def test_history_never_crosses_gaps_or_parts():
    d = pd.DataFrame(dict(unit=["x"]*8, t=[0, 1, 2, 4, 5, 6, 7, 8], a=np.arange(8)))
    role = np.array([0]*5 + [1]*3)
    x = b._lag(d, ["unit"], "t", ["a"], (1, 2), role)
    assert role.tolist() == [-1, -1, 0, -1, -1, -1, -1, 1]
    np.testing.assert_array_equal(x[role >= 0], [[1, 0], [6, 5]])


def test_history_excludes_same_day_and_resets_each_period():
    period = pd.Series([1, 1, 1, 1, 2])
    date = pd.Series([1, 2, 2, 3, 4])
    left = pd.Series(["a", "a", "a", "b", "b"])
    right = pd.Series(["b", "c", "b", "a", "a"])
    gf = pd.Series([3, 7, 0, 9, 2])
    ga = pd.Series([2, 7, 1, 4, 2])
    x = b._history(period, date, left, right, gf, ga)
    np.testing.assert_array_equal(x[[0, 4]], np.zeros((2, 10)))
    np.testing.assert_array_equal(x[1:3, :5], [[1, 3, 2, 1, 0]]*2)
    np.testing.assert_array_equal(x[2, 5:], [1, 2, 3, 0, 0])
    np.testing.assert_allclose(x[3], [2, 1.5, 1.5, .5, 0, 3, 10/3, 10/3, 1/3, 1/3])


def test_sevens_orientation_no_winner_ordering(monkeypatch):
    d = pd.DataFrame(dict(date=["2018-01-03", "2018-01-06", "2018-01-10", "2018-01-10",
                                "2018-01-15", "2018-01-20", "2022-10-25"],
                          team_1=["Zed", "Alpha", "Alpha", "ZED", "Alpha", "Zed", "Zed"],
                          team_2=["Alpha", "Zed", "zed", "Alpha", "Zed", "Alpha", "Alpha"],
                          score_1=[3, 3, 6, 8, "W", 6, 2], score_2=[2, 3, 2, 4, "L", 7, 1],
                          notes=[""]*7))
    monkeypatch.setattr(b, "_read", lambda *a, **k: d.copy())
    x, y, role = b._sevens(0)
    assert role.tolist() == [-1, 1, 1] and y.tolist() == [0, 0, 1]
    np.testing.assert_array_equal(x[2, 3:], [2, 2.5, 3, 0, .5, 2, 3, 2.5, .5, .5])
    d["team_1"], d["team_2"] = d.team_2, d.team_1
    d["score_1"], d["score_2"] = d.score_2, d.score_1
    for arr, expected in zip(b._sevens(0), (x, y, role), strict=True):
        np.testing.assert_array_equal(arr, expected)
    d.loc[5, "score_1"] = 0
    changed, later, _ = b._sevens(0)
    np.testing.assert_array_equal(x, changed)
    assert later[-1] == 0


def test_emmy_ignores_credits_and_awards_when_building_features(monkeypatch):
    d = pd.DataFrame(dict(year=[2017]*6, category=["Outstanding Drama Series"]*3
                         + ["Outstanding Directing"]*2+["Outstanding Individual Achievement In Animation"],
                         title=["A", "A", "B", "B", "C", "A"],
                         type=["Winner", "Nominee", "Nominee", "Nominee", "Winner", "Winner"]))
    monkeypatch.setattr(b, "_read", lambda *a, **k: d.copy())
    x, y, role = b._emmy(0)
    assert role.tolist() == [1]*4 and y.sum() == 2 and x.shape == (4, 21)
    assert sorted(x[:, 2]) == [1, 1, 2, 2]
    d = pd.concat([d, d.iloc[[1, 2]]])
    d["type"] = "Nominee"
    after, wins, _ = b._emmy(0)
    np.testing.assert_array_equal(x, after)
    assert not wins.any()


def test_states_are_indivisible_and_fixed_in_test():
    fips = np.repeat(np.arange(1, 52), 30)
    validation = []
    for j in range(3):
        assignments = b._state_roles(fips, j).reshape(-1, 30)
        assert np.all(assignments == assignments[:, :1])
        np.testing.assert_array_equal(np.bincount(assignments[:, 0]), [33, 8, 10])
        test = np.flatnonzero(assignments[:, 0] == 2)
        if not j:
            reference = test
        np.testing.assert_array_equal(test, reference)
        validation.append(tuple(np.flatnonzero(assignments[:, 0] == 1)))
    assert len(set(validation)) == 3


def test_spi_drops_first_twenty_months_of_each_role(monkeypatch):
    dates = pd.date_range("1998-01", "2012-01", freq="MS")
    d = pd.DataFrame(dict(DATE=dates.strftime("d_%Y%m01"), state="Alabama"))
    for name in ("-9", "D0", "D1", "D2", "D3", "D4", "W1", "W3"):
        d[name] = 0.
    monkeypatch.setattr(b, "_read", lambda *a, **k: d.copy())
    x, y, role = b._spi9(0)
    row = dates.get_loc("2011-09-01")
    assert role[row] == 2 and np.all(role[row-20:row] == -1)
    d.loc[row, "D3"] = 1.
    after, hit, _ = b._spi9(0)
    assert not y[row] and hit[row]
    np.testing.assert_array_equal(x[:row+1], after[:row+1])
    assert after[row+1, 5] == 1.


def test_retail_no_contemporaneous_estimate_or_uncertainty(monkeypatch):
    d = pd.DataFrame(dict(year=2021, month=np.arange(1, 9), fips=8, naics=447,
                          change_yoy=np.arange(8.), change_yoy_se=np.arange(8.)/2))
    monkeypatch.setattr(b, "_read", lambda *a, **k: d.copy())
    x, y, role = b._msrs(0)
    assert role.tolist() == [-1]*6+[2, 2]
    np.testing.assert_array_equal(x[-1, 2:10], [4, 2, 3, 1.5, 2, 1, 1, .5])
    d.loc[5:, "change_yoy"] = -1
    d.loc[5:, "change_yoy_se"] = 100
    after, hit, _ = b._msrs(0)
    np.testing.assert_array_equal(after[-2:], x[-2:])
    assert not y[-1] and hit[-1]


@cached
def test_direct_lookup_at_daylight_saving_transition():
    d = b._read("melwalk")
    d = d[d.Sensor == "Southern Cross Station"].set_index("Date_Time")
    x, y, _, _, te = b.load("melwalk", 1)
    # 2 Oct 2016, noon in Melbourne, after the clock advanced one hour.
    row, = te[(x[te, 0] == 2016) & (x[te, 1] == 10) & (x[te, 2] == 2)
              & (x[te, 4] == 12) & (x[te, 5] == 1)]
    now = pd.Timestamp("2016-10-02T01:00:00Z")
    stamps = [(now-pd.Timedelta(hours=k)).strftime("%Y-%m-%dT%H:%M:%SZ")
              for k in (0, 1, 2, 3, 24, 48, 168, 336)]
    counts = d.loc[stamps, "Count"].to_numpy()
    np.testing.assert_array_equal(x[row, 6:], counts[1:])
    assert y[row] == int(counts[0] > counts[6])
    assert d.at[stamps[6], "Time"] == 11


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
        if task != "msrs":
            t = x[:, 0]
            if task in ("ewf", "melwalk", "spi9"):
                t = t*100+x[:, 1]
            assert t[tr].max() < t[va].min() and t[va].max() < t[te].min()
        outer.add(sha256(x[te].tobytes()+y[te].tobytes()).digest())
        inner.add(sha256(x[va].tobytes()+y[va].tobytes()).digest())
        for a in (x, y, tr, va, te):
            h.update(a.tobytes())
    assert len(outer) == 1 and len(inner) == 3
    assert h.hexdigest() == digest
