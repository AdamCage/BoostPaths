"""Contract, disjointness and direct target checks on the eight scientific collections."""
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from research.wide194 import science as s


FROZEN = {
    "spectra": "6888a8c34255e69cd58eb6d0975b5526eda0cc18afc22eb09af0cb2dfabbb4b7",
    "riversize": "82234ccf2378dcfd89079aa2172d36f1bb7ffd47c47f429590263fcddc4a1193",
    "bottles": "a68b22f40161395f1415508d05857f3ef7bf08fc844bf3012d67537f692f0e32",
    "snowpack": "742dabb262df0fb8c9bd804a90f13eb036458dd1eaba6dac70f337a3a09ce480",
    "lowvis": "36336ab93624319d5c27ea41cb95b0b6406c16c1a3d3e655f51e8431410082cd",
    "airno2": "64ee1ea9714be022a56fdb875481c7c94e1d4c42b49323532452b98a7a1a696d",
    "rainhour": "1cb5a7977eda158fb8843d28a5f163d3ca9f114a9c44a5a6eb5e602dce5723d0",
    "soilrise": "53be60f39e938989a160401a91abdc4f80e670fce1e0dfd4a7f2a2560a9bf2ab",
}


def test_names_and_cache(tmp_path, monkeypatch):
    assert set(s.TASKS) == set(FROZEN)
    with pytest.raises(ValueError, match="Unknown"):
        s.load("not-a-task")
    monkeypatch.setattr(s, "CACHE", tmp_path)
    (tmp_path/"sdss.csv").write_bytes(b"other version")
    with pytest.raises(ValueError, match="SHA-256"):
        s.load("spectra")


def test_knmi_window_rejects_revisions():
    def fake(year, present):
        data = BytesIO()
        with ZipFile(data, "w") as archive:
            archive.writestr("etmgeg_260.txt", f"# STN,day,value\n  260,20240101,{present}\n  260,{year}0101,9\n")
        return s._knmi_window(data.getvalue())
    assert fake(2025, 1) == fake(2026, 1)
    assert fake(2025, 1) != fake(2025, 2)


def test_disjoint_blocks_and_encoded_collision():
    keys = np.repeat(np.arange(100), 30)
    folds = s._partition(keys)
    assert np.array_equal(folds, s._partition(keys))
    assert np.all(np.ptp(folds.reshape(100, 30), axis=1) == 0)
    assert np.bincount(folds).tolist() == [1920, 480, 600]
    x = np.arange(24000).reshape(-1, 8)
    x[np.flatnonzero(folds == 2)[0]] = x[np.flatnonzero(folds == 1)[0]]
    with pytest.raises(ValueError, match="profiles"):
        s._prepare(x, np.arange(len(keys)) % 2, folds)


@pytest.fixture(scope="module")
def panel():
    if not all((s.CACHE/f).exists() for f in s.SOURCES):
        pytest.skip("Prepare the 194 science v1 archives first")
    return {name: s.load(name) for name in s.TASKS}


@pytest.mark.parametrize("name", FROZEN)
def test_arrays(panel, name):
    parts = panel[name]
    x, y, test, yt, tr, val, groups = parts
    assert x.dtype == test.dtype == np.float64
    assert all(a.dtype == np.int64 and a.ndim == 1 for a in (y, yt, tr, val, groups))
    assert np.isfinite(x).all() and np.isfinite(test).all()
    assert x.shape == (len(y), len(groups)) and test.shape == (len(yt), len(groups))
    assert 8 <= len(np.unique(groups)) <= 32 and len(groups) <= 96
    assert np.array_equal(groups, np.arange(x.shape[1]))
    assert np.array_equal(np.sort(np.r_[tr, val]), np.arange(len(y)))
    assert all(set(t) == {0, 1} for t in (y[tr], y[val], yt))
    assert 1800 <= len(y)+len(yt) <= 40000
    assert abs(len(yt)/(len(y)+len(yt)) - .2) < .02
    assert abs(len(val)/len(y) - .2) < .02
    pieces = (x[tr], x[val], test)
    assert len(np.unique(np.vstack(pieces), axis=0)) == len(y)+len(yt)
    assert np.all(np.ptp(x[tr], axis=0) > 0)
    h = sha256()
    for a in parts:
        h.update(np.asarray(a.shape, dtype="<i8").tobytes())
        h.update(a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes())
    assert h.hexdigest() == FROZEN[name]


@pytest.mark.parametrize("name", ("spectra", "riversize", "bottles"))
def test_grouped_observations(panel, name, monkeypatch):
    partition = s._partition

    def audit(keys):
        folds = partition(keys)
        blocks = [set(np.asarray(keys)[folds == k]) for k in range(3)]
        assert sum(map(len, blocks)) == len(set.union(*blocks))
        return folds
    monkeypatch.setattr(s, "_partition", audit)
    x, y, _ = s._BUILDERS[name]()
    if name == "spectra":
        a = pd.read_csv(s.CACHE/"sdss.csv", skiprows=1)
        actual = a.set_index(list(x.columns))["class"].reindex(pd.MultiIndex.from_frame(x))
        assert not actual.isna().any()
        assert np.array_equal(actual == "QSO", y)
    elif name == "riversize":
        a = pd.read_csv(s.CACHE/"rivers.csv", encoding="latin1", low_memory=False)
        b = pd.read_csv(s.CACHE/"sites.csv", encoding="latin1")
        key = list(x.columns)
        raw = a.merge(b[["UID", "STRAH_CAT"]], on="UID").drop_duplicates(key)
        actual = raw.set_index(key).STRAH_CAT.reindex(pd.MultiIndex.from_frame(x))
        assert set(actual) == {"RV", "LS", "SS"}
        assert np.array_equal(actual == "RV", y)
    else:
        a = pd.read_csv(s.CACHE/"casts.csv")
        assert "oxygen_ml_l" not in x
        assert np.array_equal(a.oxygen_ml_l < 1.4, y)


@pytest.mark.parametrize("name,horizon", (("lowvis", 24), ("snowpack", 48), ("rainhour", 1),
                                           ("airno2", 1), ("soilrise", 48)))
def test_future_target_and_boundary(panel, name, horizon):
    x, y, fold = s._BUILDERS[name]()
    idx = x.index
    assert idx.is_unique and idx.is_monotonic_increasing
    when = idx + pd.to_timedelta(horizon, unit="h")
    for k in (0, 1):
        assert when[fold == k].max() < idx[fold == k+1].min()
    if name == "snowpack":
        with ZipFile(s.CACHE/"dwd.zip") as z:
            a = pd.read_csv(z.open(next(k for k in z.namelist() if k.startswith("produkt_"))),
                            sep=";", skipinitialspace=True)
        a.index = pd.to_datetime(a.MESS_DATUM.astype(str), format="%Y%m%d")
        expected = a.loc[when, "SHK_TAG"].to_numpy() > 0
    elif name == "lowvis":
        with ZipFile(s.CACHE/"knmi.zip") as z:
            day = z.read("etmgeg_260.txt")
        a = pd.read_csv(BytesIO(day[day.index(b"# STN,"):]), skipinitialspace=True)
        a.index = pd.to_datetime(a.YYYYMMDD.astype(str), format="%Y%m%d")
        expected = a.loc[when, "VVN"].to_numpy() < 10
    elif name == "soilrise":
        a = pd.concat([pd.read_csv(s.CACHE/f"us{yr}.txt", sep=r"\s+", header=None)
                       for yr in range(2017, 2026)])
        a.index = pd.to_datetime(a[1].astype(str), format="%Y%m%d")
        expected = a.loc[when, 18].to_numpy() > a.loc[when - pd.Timedelta(days=1), 18].to_numpy()
    elif name == "rainhour":
        a = pd.concat([pd.read_csv(s.CACHE/k, encoding="latin1") for k in ("jena.zip", "jena3.zip")])
        a.index = pd.to_datetime(a["Date Time"], format="%d.%m.%Y %H:%M:%S")
        hourly = a["rain (mm)"].resample("h", closed="right", label="right").sum(min_count=6)
        expected = hourly.loc[when].to_numpy() > 0
    else:
        with ZipFile(s.CACHE/"air.zip") as z:
            a = pd.read_csv(z.open("AirQualityUCI.csv"), sep=";", decimal=",").dropna(subset=["Date"])
        a.index = pd.to_datetime(a.Date+" "+a.Time, format="%d/%m/%Y %H.%M.%S")
        expected = a.loc[when, "NO2(GT)"].to_numpy() > 200
    assert np.array_equal(y, expected)
