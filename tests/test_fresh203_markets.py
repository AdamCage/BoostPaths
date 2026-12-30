"""Audit fresh203.markets offline when the pinned source cache is present."""
from decimal import Decimal
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from research.fresh203 import markets as us


FROZEN = {
    "fares": "d2e1dd3418408bdf8dab90ed7a5df3514bd8cbe4ebb2f6604ad7aeacb831c001",
    "works": "dfd6a1c7559854d8c248a4761de8b604b6ce4c85e9f3f00b036b8440701c0838",
    "towns": "3c90bb4deef214c637dcb29f2687b4d5caa7a2ff116a5c9938817149ba03186c",
    "airload": "20e9539672de0ac054161bbc64dcb5b24c776c53e779d1fdd2b4b1a4f76a5c31",
    "permits": "610306c299e33fbad3d908f579d1fd73781d4babf7ff95214cd78cf036571e1f",
    "pvbuy": "6bcd0cb768871720ae2c9d0e9f3496f4e307fde21001fc833d2fe3aaddde823d",
    "seatrade": "3125563d080a0ae182a467fa96f373584b5d86bfbb49e94bb28cc0f5371affbf",
    "idajobs": "de0ec53358a269be49fb9729ca0540f25fc7dc206f4b080760672cdc417618cc",
}


def test_registry_and_invalid_cache(tmp_path, monkeypatch):
    assert tuple(FROZEN) == us.TASKS
    assert len(set(us.SOURCES.values())) == 8
    with pytest.raises(ValueError, match="Unknown task"):
        us.load("unknown")
    monkeypatch.setattr(us, "CACHE", tmp_path)
    (tmp_path / "airfare.csv").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        us.load("fares")


def test_partition_is_grouped_and_vocabulary_is_train_only():
    blocks = np.repeat(np.arange(100), 5)
    folds = us._partition(blocks)
    np.testing.assert_array_equal(folds, us._partition(blocks))
    assert np.bincount(folds).tolist() == [320, 80, 100]
    assert not np.ptp(folds.reshape(-1, 5), axis=1).any()
    d = pd.DataFrame(dict(num=[1, 2, 3, 4], field=["a", "test", "b", "valid"]))
    x, groups = us._encode(d, [0, 1], np.array([True, False, True, False]))
    assert groups.tolist() == [0, 1, 1]
    assert x.tolist() == [[1, 1, 0], [2, 0, 0], [3, 0, 1], [4, 0, 0]]
    d = pd.DataFrame(dict(x=np.arange(42000)))
    ids = us._representatives(pd.concat([d, d], ignore_index=True))
    assert len(ids) == 12000
    assert len(set(ids % len(d))) == len(ids)


@pytest.fixture(scope="module")
def panel():
    if not all((us.CACHE / f).is_file() for f in us.SOURCES):
        pytest.skip("Prepare the 203 markets data cache first")
    return {name: us.load(name) for name in us.TASKS}


@pytest.mark.parametrize("name", FROZEN)
def test_arrays_classes_profiles_blocks_and_hash(panel, name):
    arrays = panel[name]
    assert sha256(b"".join(v.tobytes() for v in arrays)).hexdigest() == FROZEN[name]
    x, y, test, yt, tr, val, groups = arrays
    assert all(a.dtype == np.float64 and a.ndim == 2 and np.isfinite(a).all() for a in (x, test))
    assert all(a.dtype == np.int64 and a.ndim == 1 for a in (y, yt, tr, val, groups))
    assert x.shape[1] == test.shape[1] == len(groups) <= 90
    np.testing.assert_array_equal(np.unique(groups), np.arange(groups.max()+1))
    assert 6 <= groups.max()+1 <= 40
    assert 1000 <= len(x)+len(test) <= 12000 and len(test) >= 32
    assert len(x) == len(y) and len(test) == len(yt)
    assert 0.15 < len(test)/(len(test)+len(x)) < 0.25
    assert 0.15 < len(val)/len(x) < 0.25
    assert np.all(np.diff(tr) > 0) and np.all(np.diff(val) > 0)
    np.testing.assert_array_equal(np.sort(np.r_[tr, val]), np.arange(len(y)))
    for labels in (y[tr], y[val], yt):
        assert np.unique(labels).tolist() == [0, 1]
    assert len(np.unique(np.vstack([x, test]), axis=0)) == len(x)+len(test)

    # Reconstruct the fold plan before any one-hot expansion.
    frame, label, keys, _ = us._BUILDERS[name]()
    assert frame.nunique().gt(1).all()
    ids = us._representatives(frame)
    rows = np.asarray(keys)[ids]
    if rows.dtype == object:
        rows = rows.astype(str)
    fold = us._partition(rows)
    np.testing.assert_array_equal(np.flatnonzero(fold[fold != 2] == 1), val)
    np.testing.assert_array_equal(label.iloc[ids[fold == 2]].to_numpy(), yt)
    np.testing.assert_array_equal(label.iloc[ids[fold != 2]].to_numpy(), y)
    seen = set()
    for i in range(3):
        part = set(map(tuple, rows[fold == i].reshape(sum(fold == i), -1)))
        assert not (part & seen)
        seen.update(part)


def test_calendar_gaps_and_keys():
    raw = pd.DataFrame(dict(period=[10, 11, 13, 11, 12], unit=list("aaabb"),
                            amount=[0, 3, 5, 6, 8]))
    nxt = us._with_next(raw, "period", ["unit"], "amount")
    assert nxt[["period", "amount", "future"]].values.tolist() == [[10, 0, 3], [11, 6, 8]]
    with pytest.raises(ValueError, match="Invalid record ID"):
        us._with_next(pd.concat([raw, raw.iloc[:1]]), "period", ["unit"], "amount")


def test_airfare_yearly_match_exact_decimal(panel):
    d = pd.read_csv(us.CACHE / "airfare.csv", dtype={"passengers": str})
    d["pair"] = list(map(tuple, np.sort(d[["airportid_1", "airportid_2"]], axis=1)))
    nxt = d[d.year == 2024].set_index(["pair", "quarter"]).passengers.map(Decimal)
    base = d[d.year == 2023].dropna().set_index(["pair", "quarter"], drop=False)
    base = base[base.index.isin(nxt.index)]
    x, y, keys, _ = us._fares()
    np.testing.assert_array_equal(x.to_numpy(), base[x.columns].to_numpy())
    np.testing.assert_array_equal(y, nxt.loc[base.index] > base.passengers.map(Decimal))
    np.testing.assert_array_equal(keys, np.sort(base[["citymarketid_1", "citymarketid_2"]], axis=1))
    assert "passengers" not in x


def test_town_and_office_next_reports(panel):
    x, y, keys, _ = us._towns()
    d = pd.read_csv(us.CACHE / "fiscal.csv").dropna(subset=["municipality_fips"])
    nxt = d.set_index(["municipality_fips", "fiscal_year_end"]).net_change_in_fund_balance
    idx = pd.MultiIndex.from_arrays([keys, x.fiscal_year_end + 1])
    np.testing.assert_array_equal(y, nxt.loc[idx] > 0)
    assert "net_change_in_fund_balance" not in x and len(x) == 169 * 9

    x, y, keys, groups = us._permits()
    d = pd.read_csv(us.CACHE / "license.csv", parse_dates=["a_o"])
    d = d[d.actos_admin_expedidos > 0].set_index(["curaduria", "a_o"])
    offices, months = d.index.levels
    idx = pd.MultiIndex.from_arrays([d.index.get_level_values(0),
                                     d.index.get_level_values(1) + pd.offsets.MonthBegin()])
    keep = idx.isin(d.index)
    np.testing.assert_array_equal(y, d.subdivisi_n.loc[idx[keep]] > 0)
    np.testing.assert_array_equal(keys, d.cod_municipio[keep])
    np.testing.assert_array_equal(x.subdivisi_n, d.subdivisi_n[keep])
    assert groups[-2:] == [6, 6] and len(offices) > 1 and len(months) >= 12


def test_ports_same_month_and_location(panel):
    x, y, keys, _ = us._seatrade()
    d = pd.read_csv(us.CACHE / "ports.csv")
    d = d[d.anno <= 2025].set_index(["sociedad_portuaria", "zona_portuaria", "anno", "mes"])
    later = [(co, zone, year+1, month) for co, zone, year, month in d.index]
    keep = [i in d.index for i in later]
    nxt = d.loc[[i for i in later if i in d.index]]
    np.testing.assert_array_equal(y, nxt.exp.to_numpy() > d.exp[keep].to_numpy())
    np.testing.assert_array_equal(x.imp, d.imp[keep])
    assert "exp" not in x and x.anno.max() == 2024
    assert keys.nunique() == d[keep].index.get_level_values(0).nunique()


def test_snapshot_labels_and_omissions(panel):
    for name, file, field, positive, excluded in (
        ("works", "contract", "habilita_pago_adelantado", "Si", {"codigo_entidad", "id_contrato"}),
        ("pvbuy", "panels", "purchase_type", "Purchase", {"county", "date_install", "project_number"}),
    ):
        x, y, _, _ = us._BUILDERS[name]()
        d = pd.read_csv(us.CACHE / f"{file}.csv").loc[x.index]
        assert field not in x and set(x.columns).isdisjoint(excluded)
        np.testing.assert_array_equal(y, d[field] == positive)
    x, y, keys, _ = us._airload()
    d = pd.read_csv(us.CACHE / "freight.csv").loc[x.index]
    assert not any("carga" in c for c in x.columns)
    np.testing.assert_array_equal(y, d.carga_correo_a_bordo_kg > 0)
    np.testing.assert_array_equal(keys, np.sort(d[["origen", "destino"]].to_numpy(dtype=str), axis=1))
    x, y, _, _ = us._idajobs()
    d = pd.read_csv(us.CACHE / "project.csv").loc[x.index]
    assert not any("ftes" in c or "retained" in c for c in x.columns)
    np.testing.assert_array_equal(y, d.current_of_ftes > d.of_ftes_before_ida_status)
    assert (d.date_project_approved <= d.fiscal_year_end_date).all()
