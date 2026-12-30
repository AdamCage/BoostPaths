"""Source alignment, grouping and frozen-array checks for the wide external panel."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

from research.wide194 import globaldata as world


EXPECTED = {
    "ukmajor": "33541e2ff5e8e7c9617f4c00d692056442d3f1f112f7ee39a3e66e56a6672ddf",
    "dkbelow": "5ff2948d6bdac038d3b507068e4c2f6c8fb87b35d142b9c3b407a920b927eebe",
    "rdwbody": "c5cf468fb9c7a95f2af88824325e98f1187a33cf030cd0f055fa2d26e34139c1",
    "brair": "7d838d4fac65c38c9b2b5ded07d34bd308b3f46d06ff7ead18e81defcdac9668",
    "irvecard": "f9837143191696b02d3490218c38c3590b636ca783bdf2a821cd9e0a24f1c1a3",
    "sportgate": "32da3d430a359e4ffc99bc651209c0890d07024fa8e62d918016714252131b28",
    "dpeelec": "709ca2eb3e1ade663913e5725619ef897efee9c278f7d91f3a1f7d497854ae7f",
    "curbcheck": "e710e5c794ff0002d96800cb04e13ba92256f75d667a3fe6d6a0661f340f8105",
}


def test_inventory_and_changed_source(tmp_path, monkeypatch):
    assert world.SEED == 194011 and tuple(EXPECTED) == world.TASKS
    with pytest.raises(ValueError, match="Unknown task"):
        world.load("missing")
    monkeypatch.setattr(world, "CACHE", tmp_path)
    (tmp_path / "ukr").write_bytes(b"version 2")
    with pytest.raises(ValueError, match="SHA-256"):
        world.load("ukmajor")


def test_connected_components_and_target_independence():
    a, b = np.arange(2000), np.arange(2000)
    x = np.arange(16000, dtype=float).reshape(-1, 8)
    a[1] = a[0]
    b[2] = b[1]
    x[3] = x[2]
    folds = world._prepare(list(x.T), a % 2, (a, b))[2]
    assert np.unique(folds[:4]).size == 1
    assert np.array_equal(folds, world._prepare(list(x.T), 1 - a % 2, (a, b))[2])
    assert np.bincount(world._partition(np.repeat(np.arange(100), 20))).tolist() == [1280, 320, 400]
    with pytest.raises(ValueError, match="One-class"):
        world._prepare(list(x.T), np.zeros(len(x)), (a, b))
    with pytest.raises(ValueError, match="Invalid group"):
        world._partition(np.zeros(50))
    with pytest.raises(ValueError, match="Invalid design"):
        world._prepare(list(x.T[:7]), a % 2, (a, b))
    x[:, 2] = 0
    with pytest.raises(ValueError, match="Constant raw"):
        world._prepare(list(x.T), a % 2, (a, b))


@pytest.fixture(scope="module")
def panel():
    if not all((world.CACHE / key).exists() for key in world.SOURCES):
        pytest.skip("Prepare the 194 international snapshots first")
    return {name: world.load(name) for name in world.TASKS}


@pytest.mark.parametrize("name", EXPECTED)
def test_all_arrays_groups_and_rebuild(name, panel):
    data = panel[name]
    x, y, test, yt, tr, val, groups = data
    assert sha256(b"".join(a.tobytes() for a in data)).hexdigest() == EXPECTED[name]
    assert x.dtype == test.dtype == np.float64 and all(
        a.dtype == np.int64 for a in (y, yt, tr, val, groups))
    assert 1800 <= len(y) + len(yt) <= 40000 and x.shape[1] == test.shape[1] == len(groups) <= 96
    assert 8 <= groups.max() + 1 <= 32
    assert np.array_equal(np.unique(groups[np.ptp(x[tr], axis=0) > 0]), np.arange(groups.max()+1))
    assert abs(len(test)/(len(test) + len(x)) - .2) < .02
    assert abs(len(val)/len(x) - .2) < .02
    assert np.array_equal(np.sort(np.r_[tr, val]), np.arange(len(y)))
    seen = set()
    for a, b in ((x[tr], y[tr]), (x[val], y[val]), (test, yt)):
        assert set(b) == {0, 1} and np.isfinite(a).all()
        current = set(map(tuple, a))
        assert not current.intersection(seen)
        seen |= current
    raw = world._BUILDERS[name]()
    features, labels, folds, fields = world._prepare(*raw)
    assert np.array_equal(features[folds != 2], x) and np.array_equal(features[folds == 2], test)
    assert np.array_equal(labels[folds != 2], y) and np.array_equal(labels[folds == 2], yt)
    assert np.array_equal(fields, groups)
    assert set(folds[folds != 2][tr]) == {0} and set(folds[folds != 2][val]) == {1}
    if raw[2] is None:
        assert name == "dkbelow" and np.all(np.diff(folds) >= 0)
    else:
        for key in raw[2] if isinstance(raw[2], tuple) else (raw[2],):
            assert len(set(zip(key, folds))) == len(set(key))


def test_danish_history_never_crosses_folds(panel):
    power, price = [pd.DataFrame(json.loads(world._source(k).read_bytes())["records"])
                    for k in ("dkpower", "dkprice")]
    x, y, test, yt, tr, val, groups = panel["dkbelow"]
    fields = ["CentralPowerMWh", "LocalPowerMWh", "CommercialPowerMWh", "LocalPowerSelfConMWh",
              "OffshoreWindLt100MW_MWh", "OffshoreWindGe100MW_MWh", "OnshoreWindLt50kW_MWh",
              "OnshoreWindGe50kW_MWh", "HydroPowerMWh", "SolarPowerLt10kW_MWh",
              "SolarPowerGe10Lt40kW_MWh", "SolarPowerGe40kW_MWh", "SolarPowerSelfConMWh",
              "GrossConsumptionMWh", "PowerToHeatMWh"]
    start = 0
    for a, b in [(x[tr], y[tr]), (x[val], y[val]), (test, yt)]:
        past = power.iloc[start:start+len(a)]
        future = price.iloc[start+168:start+168+len(a)]
        delta = pd.to_datetime(future.HourUTC).to_numpy() - pd.to_datetime(past.HourUTC).to_numpy()
        assert np.all(delta == np.timedelta64(168, "h"))
        np.testing.assert_array_equal(a[:, groups > 0], past[fields].to_numpy())
        np.testing.assert_array_equal(b, future.SpotPriceEUR.to_numpy() < 0.)
        start += 168 + len(a)
    assert start == len(power) == len(price)


def test_directional_counts_and_unseen_sites(panel):
    x, y, test, yt, tr, val, _ = panel["ukmajor"]
    ids = []
    lookup = {}
    for key in ("ukr", "ukr2"):
        for record in json.loads(world._source(key).read_bytes())["data"]:
            site = (record["easting"], record["northing"])
            ids.append(record["id"])
            assert lookup.setdefault(site, record["road_type"]) == record["road_type"]
    assert len(set(ids)) == len(y) + len(yt)
    seen = set()
    for a, b in ((x[tr], y[tr]), (x[val], y[val]), (test, yt)):
        sites = list(map(tuple, a[:, 9:11]))
        assert not seen.intersection(sites)
        assert [lookup[site] == "Major" for site in sites] == list(b)
        seen.update(sites)


def test_car_coverage_and_no_plate_feature(panel):
    d = pd.read_csv(world._source("rdwmonth"))
    assert "kenteken" not in d.columns
    assert d.shape[0] == pd.read_csv(world._source("rdwcount")).iloc[0, 0]
    d = d[d.inrichting.isin(["hatchback", "stationwagen"])].dropna()
    fields, labels, names = world._rdwbody()
    assert len(fields) == 11 and list(labels) == list(d.inrichting.eq("stationwagen"))
    assert list(names) == list(zip(d.merk, d.handelsbenaming, strict=True))


def test_trade_lookup_and_target_exclusion(panel, monkeypatch):
    seen = {}
    original = world._trade_rows

    def capture(states, countries, sections, units):
        forbidden = pd.read_csv(world._source("PAIS"), sep=";", encoding="latin-1")
        forbidden = forbidden.loc[forbidden.CO_PAIS_ISOA3.isin(["USA", "CAN"]), "CO_PAIS"]
        assert not set(forbidden).intersection(countries)
        seen["rows"] = original(states, countries, sections, units)
        return seen["rows"]

    monkeypatch.setattr(world, "_trade_rows", capture)
    fields, target, groups = world._brair()
    d = seen["rows"]
    assert set(d.CO_ANO) == {2019, 2023} and set(d.CO_VIA) == {1, 4}
    assert len(d) == 30000 and d["rank"].is_monotonic_increasing
    assert np.array_equal(target, d.CO_VIA == 4)
    assert np.array_equal(groups, d.CO_NCM // 10000)
    assert np.array_equal(np.column_stack(fields[:2]), d[["CO_ANO", "CO_MES"]])
    assert np.array_equal(np.column_stack(fields[-3:]), d[["QT_ESTAT", "KG_LIQUIDO", "VL_FOB"]])
    for matrix in fields[2:6]:
        assert np.all(matrix.sum(axis=1) == 1)


def test_irve_point_is_chosen_before_label_use(panel):
    fields, target, _ = world._irvecard()
    cols = ["id_pdc_itinerance", "id_station_itinerance", "paiement_cb",
            "date_mise_en_service", "raccordement", "consolidated_is_lon_lat_correct",
            "nbre_pdc", "puissance_nominale"]
    d = pd.read_csv(world._source("irve.csv"), usecols=cols, low_memory=False)
    d = d[~d.id_pdc_itinerance.duplicated(keep=False)].dropna()
    d = d[d.consolidated_is_lon_lat_correct & d.date_mise_en_service.str[:4].between("2010", "2025")
          & d.puissance_nominale.gt(0) & d.nbre_pdc.gt(0)]
    first = d.groupby("id_station_itinerance").id_pdc_itinerance.min()
    d = d[d.id_pdc_itinerance.isin(first)].sort_values("id_pdc_itinerance")
    assert d.id_station_itinerance.is_unique
    assert np.array_equal(d.paiement_cb, target)
    assert np.array_equal(d.puissance_nominale, fields[2])
