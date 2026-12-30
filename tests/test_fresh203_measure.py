"""Fixed designs, dates and direct references for the measurement panel of 203."""
import csv
from hashlib import sha256
from io import BytesIO, TextIOWrapper
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from research.fresh203 import measure as m


# Delay to the last input needed to ascertain the response, in hours, and
# SHA-256 of the seven C-order arrays in API order.
FROZEN = {
    "heliodisk": (168, "5b9a406c3d18e04eadaa4a1119648d3bba8d530a8a8daabea9c18272ca75047f"),
    "daylength": (672, "03c8a75062831c233503815a03c95cd89d3c52f6f60f6221794e1199dcf417a8"),
    "tidalres": (6, "11a0abf69188163887e2cd710f1e7ca8a4c4b058565ff9a8f9b1e5e32c28c28f"),
    "snowgain": (48, "6b673d491cbf0c54129511e26495282e625907ac43b2ebd92e840f2f2b5c50e9"),
    "turbidity": (24, "d40992b3e5c103e397e7446a2d0f050ac0fd57733c3c6be189f264874ef0198f"),
    "nosun": (48, "bab84152751a40d99a5de6debf243a88b1610697020dee2e9c4f1de19ea8c126"),
    "fifth": (0, "cb3f30d3ee7ab8318a1194ff8f77300ea61ebf381b584fce574627ddf5686802"),
    "defend": (0, "32c5758a3a1d45e3e0e4f69f3464c281fdf7fd3636aa4c73fe2c5ccc6e908d84"),
}
cached = pytest.mark.skipif(any(not (m.CACHE/k).is_file() for k in m.SOURCES),
                            reason="Local measure/v1 snapshots required")


def test_unknown_and_corruption(tmp_path, monkeypatch):
    assert set(FROZEN) == set(m.TASKS)
    with pytest.raises(ValueError, match="Unknown task"):
        m.load("invalid")
    monkeypatch.setattr(m, "CACHE", tmp_path)
    (tmp_path/"sun.csv").write_bytes(b"2019;bad data\n")
    with pytest.raises(ValueError, match="SHA-256"):
        m.load("heliodisk")


def test_fixed_windows_ignore_new_records_and_response_stamps():
    original = b"2017;01;02;3\n"
    assert m._fingerprint("sun.csv", original) == m._fingerprint("sun.csv", original+b"2030;01;03;8\n")
    assert m._fingerprint("sun.csv", original) != m._fingerprint("sun.csv", b"2017;01;02;4\n")
    for name in ("river.txt", "snow663.csv"):
        assert m._fingerprint(name, b"# yesterday\nA\r\n") == m._fingerprint(name, b"# today\nA\n")


def test_drop_crossing_events_first_profile_and_missing_outcomes():
    dates = pd.date_range("2020-01-01", periods=12)
    x = np.arange(12.0).reshape(-1, 1)
    x[8] = x[0]
    x[9] = np.nan
    y = np.arange(12.0)
    y[-1] = np.nan
    a, _, f, _ = m._events(x, y, dates, dates[4], dates[8], 24)
    assert a.ravel().tolist() == [0, 1, 2, 4, 5, 6, 10]
    assert f.tolist() == [0, 0, 0, 1, 1, 1, 2]


@cached
@pytest.mark.parametrize("task", m.TASKS)
def test_arrays_and_dates(task):
    lag, signature = FROZEN[task]
    result = m.load(task)
    assert sha256(b"".join(v.tobytes() for v in result)).hexdigest() == signature
    x, y, test, yt, tr, val, groups = result
    assert x.dtype == test.dtype == np.float64 and x.ndim == test.ndim == 2
    assert all(v.dtype == np.int64 and v.ndim == 1 for v in (tr, val, groups, y, yt))
    assert 1000 <= len(y)+len(yt) <= 12000 and len(yt) >= 32
    assert 6 <= len(groups) <= 40 and np.array_equal(groups, np.arange(x.shape[1]))
    assert np.array_equal(np.sort(np.r_[tr, val]), np.arange(len(y)))
    assert np.all(np.ptp(x[tr], axis=0) > 0)
    assert all(set(part) == {0, 1} for part in (y[tr], y[val], yt))
    data = np.vstack((x, test))
    assert np.isfinite(data).all() and len(np.unique(data, axis=0)) == len(data)
    original, labels, fold, dates = m.LOADERS[task]()
    assert np.array_equal(original, data) and np.array_equal(labels, np.r_[y, yt])
    assert np.array_equal(fold[tr], np.zeros(len(tr))) and np.all(fold[val] == 1)
    assert np.all(fold[len(y):] == 2)
    for k in (0, 1):
        assert dates[fold == k].max() + np.timedelta64(lag, "h") < dates[fold == k+1].min()


def _verify(task, source, label, feature):
    x, y, _, dates = m.LOADERS[task]()
    idx = pd.DatetimeIndex(dates)
    np.testing.assert_array_equal(x[:, 0], np.asarray(source.loc[idx, feature], dtype=float))
    expected = label.loc[idx]
    assert expected.notna().all()
    np.testing.assert_array_equal(y, expected.gt(0))


@cached
def test_daily_targets_by_calendar():
    a = pd.read_csv(m._read("sun.csv"), sep=";", header=None)
    a.index = pd.to_datetime(dict(year=a[0], month=a[1], day=a[2]))
    _verify("heliodisk", a, (a[5]-a[6]).shift(-7, freq="D"), 5)
    b = pd.read_csv(m._read("ier.csv"), sep=";")
    b.index = pd.to_datetime(dict(year=b.Year, month=b.Month, day=b.Day))
    _verify("daylength", b, b.LOD.shift(-28, freq="D"), "x_pole")
    c = pd.read_csv(m._read("snow663.csv"), comment="#", index_col=0, parse_dates=[0])
    _verify("snowgain", c, c.iloc[:, 0].diff().shift(-2, freq="D"), c.columns[0])
    d = pd.read_csv(m._read("vienna.csv"))
    d.index = pd.to_datetime(d.time.str[:10])
    _verify("nosun", d, d.so_h.eq(0).shift(-2, freq="D"), "tlmin")
    f = pd.read_csv(m._read("river.txt"), sep="\t", comment="#", dtype=str).iloc[1:]
    f.index = pd.to_datetime(f.datetime)
    med = pd.to_numeric(f["216071_63680_00008"], errors="coerce")
    _verify("turbidity", f, med.shift(-1, freq="D")-med, "172771_00010_00001")


@cached
def test_tide_response_by_hour():
    level, pred = [pd.read_csv(m._read(name+".csv"), skipinitialspace=True,
                               index_col=0, parse_dates=[0]) for name in ("tide", "pred")]
    _verify("tidalres", level, (level["Water Level"]-pred.Prediction).shift(-6, freq="h"), "Water Level")
    dates = pd.DatetimeIndex(m._tidal()[3])
    assert not level.I.reindex(dates.union(dates+pd.Timedelta(hours=6))).any()


@cached
def test_game_outcomes():
    # Match the very first game against the original score and first five innings.
    with ZipFile(m._read("retro19.zip")) as archive:
        row = next(csv.reader(TextIOWrapper(archive.open("gl2016.txt"), encoding="latin1")))
    x, y, _, _ = m._baseball()
    assert y[0] == (int(row[10]) > int(row[9]))
    assert x[0, 2:].tolist() == list(map(int, row[19][:5]+row[20][:5]))
    # Independent reference from the combined file. After a D/L adjustment
    # a victory by runs need not mean that the first batting team won.
    with ZipFile(BytesIO((m.CACHE/"cricket.zip").read_bytes())) as archive:
        winners, margins = {}, {}
        for name in archive.namelist():
            if name.endswith("_info.csv"):
                lines = archive.read(name).decode().splitlines()
                date = next(l[10:] for l in lines if l.startswith("info,date,"))
                if date[:4] <= "2025" and any(l.startswith("info,winner,") for l in lines):
                    key = int(name.split("_")[0])
                    winners[key] = next(l.split(",", 2)[2] for l in lines if l.startswith("info,winner,"))
                    if not any(l.startswith("info,method,") for l in lines):
                        margins[key] = any(l.startswith("info,winner_runs,") for l in lines)
        cols = ["match_id", "innings", "extras", "runs_off_bat", "batting_team"]
        data = pd.read_csv(archive.open("all_matches.csv"), usecols=cols)
    innings = data.loc[data.innings.eq(1)].groupby("match_id")
    first = innings[["runs_off_bat", "extras"]].sum()
    batting = innings["batting_team"].first()
    assert all(v == (batting[k] == winners[k]) for k, v in margins.items())
    expected = sorted((first.loc[k].sum(), first.loc[k, "extras"], w == batting[k]) for k, w in winners.items())
    x, y, _, _ = m._cricket()
    seen = sorted(zip(x[:, :10].sum(axis=1), x[:, -1], y))
    assert seen == expected
