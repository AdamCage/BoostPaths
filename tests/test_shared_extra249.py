"""Independent partition, provenance and temporal checks for 249's extra panel."""

from hashlib import sha256
from io import BytesIO
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from research.shared249 import extra as e


# Width, external size and positives, aggregate of 3 design hashes (X, y, tr, va, te).
EXPECTED = {
    "basketweek": (8, 23740, 7688, "2e4396b5695820d8d5b67495f6157399e926fad803e351a664468b722bbbb768"),
    "olistlate": (10, 22897, 1463, "42cd0ef916f3ed5d32e348a3eedc31552057571b64d47e8960b2be7fc56599fa"),
    "steamos": (16, 3087, 582, "df85b1cac0a2d3b34ac4e1b16b7a3003e4eb0049310e6e8ccdadb3baceb6bcc5"),
    "atprank": (11, 5095, 3409, "51b19eb5ef336d48234d23b2e5a6f5568ebc128d438be0f7f518c90cf249ac78"),
    "nhlhome": (13, 3491, 1920, "3756bc9322935a9908061cd07710b75bc31bd85d6e78b2462e77dec8bdcaf695"),
    "deload": (10, 15000, 9103, "17c1cfc1ff6f7f7fe27112fa6b1dd58aaba3047144bae63270074cfee265b98a"),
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
                e.load("basketweek", j)
        with pytest.raises(ValueError):
            e.load("unknown")
        with pytest.raises(FileNotFoundError):
            e._check("steamos", e.CACHE/"absent-249-file")
        with pytest.raises(ValueError, match="SHA-256"):
            e._check("steamos", e.Path(__file__))


def test_swapping_ranks_and_points_changes_only_target():
    def read(winner, loser):
        b = BytesIO()
        with ZipFile(b, "w") as z:
            for season in range(2005, 2014):
                z.writestr(f"atp_matches_{season}.csv", "tourney_id,match_num,tourney_level,"
                           "tourney_date,surface,draw_size,best_of,winner_rank,loser_rank,"
                           "winner_rank_points,loser_rank_points,score\n"
                           f"1,2,G,{season}0301,Clay,32,5,{winner},{loser},"
                           f"{100-winner},{100-loser},6-4 6-4 6-4\n")
        with ZipFile(b) as source:
            return e._atprank(source, 1)
    x, y, role = read(2, 8)
    u, v, part = read(8, 2)
    assert np.array_equal(x, u) and np.array_equal(role, part) and np.all(y != v)


def test_current_nhl_result_cannot_enter_its_features():
    def build(flipped):
        buf = BytesIO()
        data = ["game_id,type,season,home_team_id,away_team_id,home_goals,away_goals,date_time_GMT,outcome"]
        for i in range(1, 8):
            away = 5 if flipped and i == 6 else 1
            side = "away" if away > 3 else "home"
            data.append(f"{i},R,20162017,30,31,3,{away},2017-01-0{i}T17:00:00Z,{side} win REG")
        with ZipFile(buf, "w") as z:
            z.writestr("game.csv", "\n".join(data))
        with ZipFile(buf) as z:
            return e._nhlhome(z, 0)
    x, y, role = build(False)
    xx, yy, _ = build(True)
    assert role.tolist() == [-1]*5+[2, 2]
    assert np.array_equal(x[5], xx[5]) and y[5] != yy[5]
    assert not np.array_equal(x[6], xx[6])


def _dates(x):
    return pd.to_datetime(dict(zip(("year", "month", "day"), x[:, :3].astype(int).T)))


@pytest.mark.parametrize("task", EXPECTED)
def test_design(task):
    if not (e.CACHE/e.SOURCES[task][0]).exists():
        pytest.skip("Run python -m research.shared249.extra --fetch first")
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
            if task in ("steamos", "basketweek"):
                assert len(np.unique(codes)) == len(y)
        if task in ("atprank", "nhlhome"):
            assert x[tr, 0].max() < x[va, 0].min() and x[va, 0].max() < x[te, 0].min()
        if task == "atprank":
            assert np.all(x[:, 4] < x[:, 5]) and np.all(x[:, -3:].sum(1) <= 1)
        if task == "basketweek":
            assert np.all(x[:, :3] < 7) and np.all(x[:, 3:6] < 24) and np.all(x[:, 6:] <= 30)
        if task == "olistlate":
            days = _dates(x)
            ends = days+pd.to_timedelta(x[:, 5], unit="D")
            assert ends[tr].max() < days[va].min() and ends[va].max() < days[te].min()
        if task == "deload":
            days = _dates(x)
            assert days[tr].max()+pd.Timedelta(days=14) < days[va].min()
            assert days[va].max()+pd.Timedelta(days=14) < days[te].min()
            time = days+pd.to_timedelta(x[:, 4], unit="h")
            for ix in (tr, va, te):
                past = pd.Series(ix, index=time[ix]).reindex(time[ix]-pd.Timedelta(days=7))
                now = ix[past.notna()]
                then = past.dropna().to_numpy(dtype=int)
                np.testing.assert_array_equal(x[now, 7], x[then, 5])
                np.testing.assert_array_equal(x[now, 6] > x[now, 7], y[then])
        parts.append(_digest(*arrays))
        outer.add(_digest(x[te], y[te]))
        inner.add(_digest(x[tr], y[tr], x[va], y[va]))
    assert len(outer) == 1 and len(inner) == 3
    assert sha256("".join(parts).encode("ascii")).hexdigest() == digest
