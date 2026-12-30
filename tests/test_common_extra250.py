"""Independent checks for the nine additional study 250 designs."""
from hashlib import sha256
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from research.common250 import extra as e


# Width, external size and positives, aggregate of 3 design hashes (X, y, tr, va, te).
EXPECTED = {
    "roundct": (13, 1689, 864, "7aec3667fbe5ee112e17cf4184e06cfce8d98640cd0e051fb18bf594b330bfb2"),
    "appfee": (30, 728, 48, "b1aa301018a615df41c4246593e7ec7e85f8bc932a936febb2c3e4e94a0f378d"),
    "cartday": (9, 3476, 1032, "0e3c7508f1536f85dcdab89c01d1ba7e7cc66dee690f63d23068ddd36ad2f780"),
    "aflhalf": (11, 846, 478, "225cd04076a67af4e2a9ec212152d154079d4ac1ce2a83961aa7392684b5b56b"),
    "sungain": (10, 710, 330, "89698f2082fca9e7a2fdee1cb23c71673b67a89a9eafd0e2bd62c000aee0011a"),
    "consolejp": (37, 1151, 478, "d07e3b8884f64b4f62ad9f7a52992f178eefff6420400a69cfe37e497c7ab567"),
    "metglass": (6, 218, 139, "4918cde6560ec1a123594391cbde1fe33dd90b1d76dca4379f3a435d83bdaf97"),
    "zmetal": (8, 201, 98, "3e646d63fe9fbb3d1108cec8c67a5a1ae740b4fd427a4f0d7cd07a404f087c0d"),
    "hklead": (18, 1256, 208, "89512712588255cf53b6a1cdd78ae13a5babfd63631d19bbf68ec8cc9c534ba5"),
}
FILES = {
    "roundct": ["csgo.zip"], "appfee": ["play.zip"], "cartday": ["retail.zip"],
    "aflhalf": [f"afl{y}.csv" for y in range(2005, 2025)], "sungain": ["solar.zip"],
    "consolejp": ["vg.zip"], "metglass": ["glass.json"], "zmetal": ["metal.json", "glass.json"],
    "hklead": ["race.zip"],
}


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
                e.load("cartday", j)
        with pytest.raises(ValueError):
            e.load("unknown")
        with pytest.raises(FileNotFoundError):
            e._check("play.zip", e.CACHE/"absent-250-file")
        with pytest.raises(ValueError, match="SHA-256"):
            e._check("play.zip", e.Path(__file__))


def test_source_contract():
    assert {f for group in FILES.values() for f in group} == set(e.SOURCES)
    for url, digest in e.SOURCES.values():
        assert url.startswith("https://")
        assert len(bytes.fromhex(digest)) == 32
    assert len(e._STEAM) == 44
    assert set(e.FIELD_GROUPS) == {"appfee", "consolejp", "hklead"}


def test_past_and_future_events_separated():
    start = pd.Timestamp("2015-08-20 10:11")

    def design(extra):
        events = [(-259200, "view"), (-86400, "view"), (-1, "view"),
                  (0, "view"), (0, "addtocart"), (120, "view"), *extra]
        d = pd.DataFrame(dict(timestamp=[start.value//10**6+sec*1000 for sec, _ in events],
                              event=[event for _, event in events], itemid=5))
        with patch.object(e, "_read", return_value=d):
            return e._cartday(0)
    x, y, role = design([])
    assert x.tolist() == [[8, 20, 3, 10, 11, 1, 2, 1, 0]]
    assert y.tolist() == [False] and role.tolist() == [2]
    for sec in (1, 86400, 86401):
        other, target, _ = design([(sec, "transaction")])
        np.testing.assert_array_equal(x, other)
        assert target.tolist() == [sec <= 86400]
    assert design([(0, "transaction")])[2].tolist() == [-1]


def test_atomic_composition_and_separate_experiments():
    assert e._composition("Al2(Ni11B5)3") == {13: 2, 28: 33, 5: 15}
    assert e._composition("Ag0.5Ge1Pb1.75Se4") == {47: 0.5, 32: 1, 82: 1.75, 34: 4}
    for bad in ("A1", "Fe0B", "()", "Au+", "Fe(Fe2", "Ag?"):
        with pytest.raises(ValueError):
            e._composition(bad)
    if not all((e.CACHE/name).exists() for name in FILES["zmetal"]):
        pytest.skip("Material files unavailable")
    a = {k for k, _, _ in e._matter("glass.json")}
    b = {k for k, _, _ in e._matter("metal.json")}
    assert (len(a), len(b), len(a & b)) == (263, 923, 12)
    z = e.load("zmetal")[0][:, :4]
    assert {tuple(row[row > 0]) for row in z} == b-a


def test_cannot_read_final_result_from_race_features():
    def sample(won):
        races = pd.DataFrame(dict(race_id=[2, 5], date=["1998-06-05", "2005-07-26"],
                                  venue=["ST", "HV"], surface=1, distance=1650, race_class=2,
                                  sec_time1=[24, 23]))
        runs = pd.DataFrame(dict(race_id=[2, 2, 5, 5], position_sec1=[1, 2, 1, 2],
                                 behind_sec1=.75, draw=[1, 3, 2, 4], declared_weight=1000,
                                 actual_weight=116, won=won, result=2-np.array(won)))
        with patch.object(e, "_read", side_effect=[races, runs]):
            return e._hklead(0)
    x, y, part = sample([1, 0, 0, 1])
    other, flipped, _ = sample([0, 1, 1, 0])
    assert part.tolist() == [0, 2] and (flipped != y).all()
    np.testing.assert_array_equal(x, other)


def test_round_maps_remain_separate():
    if not (e.CACHE/"csgo.zip").is_file():
        pytest.skip("CS:GO file unavailable")
    d = e._read("csgo.zip", "csgo_round_snapshots.csv", usecols=[
        "map", "time_left", "bomb_planted", "ct_players_alive", "t_players_alive"])
    maps = d.loc[d.time_left.between(54, 55) & ~d.bomb_planted &
                 d.ct_players_alive.gt(0) & d.t_players_alive.gt(0), "map"].to_numpy()
    for j, val in enumerate(("de_dust2", "de_mirage", "de_nuke")):
        _, _, phase = e._roundct(j)
        assert set(maps[phase == 2]) == {"de_inferno"}
        assert set(maps[phase == 1]) == {val}
        assert set(maps[phase == 0]).isdisjoint({"de_inferno", val})


def test_one_hour_forecast_from_raw_readings():
    if not (e.CACHE/"solar.zip").is_file():
        pytest.skip("Solar file unavailable")
    x, y, *_ = e.load("sungain", 0)
    for plant in (1, 2):
        data = e._read("solar.zip", f"Plant_{plant}_Generation_Data.csv")
        time = pd.to_datetime(data.DATE_TIME, dayfirst=(plant == 1))
        total = data.groupby(time).AC_POWER.sum()
        ix = np.flatnonzero(x[:, -1] == plant)
        subset = x[ix]
        when = pd.Timestamp("2020-05-15")+pd.to_timedelta(subset[:, :3] @ [1440, 60, 1], unit="m")
        np.testing.assert_allclose(total.loc[when].to_numpy(), subset[:, 6])
        target = total.loc[when+pd.Timedelta(hours=1)].to_numpy() > subset[:, 6]
        np.testing.assert_array_equal(target, y[ix])


@pytest.mark.parametrize("task", EXPECTED)
def test_design(task):
    if not all((e.CACHE/path).exists() for path in FILES[task]):
        pytest.skip("Run python -m research.common250.extra --fetch first")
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
            if task in ("roundct", "appfee"):
                assert len(np.unique(codes)) == len(y)
        if task in ("aflhalf", "sungain", "consolejp"):
            assert x[tr, 0].max() < x[va, 0].min() and x[va, 0].max() < x[te, 0].min()
        if task == "aflhalf":
            np.testing.assert_array_equal(x[te[0], :1], [2021])
            # Official scorecard of the 16 March 2023 opener ending in a draw.
            i, = np.flatnonzero((x[:, :3] == [2023, 3, 16]).all(axis=1))
            assert x[i, 3:].tolist() == [1, 4, 3, 1, 2, 4, 4, 6] and y[i] == 0
        if task == "cartday":
            t = pd.to_datetime(dict(year=2015, month=x[:, 0], day=x[:, 1], hour=x[:, 3],
                                    minute=x[:, 4]))
            assert t[va].min()-t[tr].max() >= pd.Timedelta(days=4)
            assert t[te].min()-t[va].max() >= pd.Timedelta(days=4)
            assert (x[:, 5] <= x[:, 6]).all()
        if task in ("metglass", "zmetal"):
            z, f = np.hsplit(x, 2)
            np.testing.assert_allclose(f.sum(axis=1), 1)
            assert np.array_equal(f > 0, z > 0)
            a, b, c = (set(map(tuple, z[ix])) for ix in (tr, va, te))
            assert a.isdisjoint(b) and a.isdisjoint(c) and b.isdisjoint(c)
        if task in e.FIELD_GROUPS:
            for k in set(groups):
                ix = np.flatnonzero(np.asarray(groups) == k)
                if len(ix) > 1:
                    assert np.isin(x[:, ix], [0, 1]).all() and (x[:, ix].sum(axis=1) <= 1).all()
        parts.append(_digest(*arrays))
        outer.add(_digest(x[te], y[te]))
        inner.add(_digest(x[tr], y[tr], x[va], y[va]))
    assert len(outer) == 1 and len(inner) == 3
    assert sha256("".join(parts).encode("ascii")).hexdigest() == digest
