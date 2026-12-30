"""Audit only the input data of the European and Australian panel of 203."""
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from research.fresh203 import catalog as w


EXPECTED = {
    "airlinks": "6481455929b126d6e60be37f9978fa6d4e3aac4515fb306f26bea03800158da8",
    "railchange": "c058d74a0b8096204c3ad830c58269c509b504fd6fe72f28f64880f70d1b73cf",
    "melcycle": "666b1a9380819172b8957985cc8657c94594fe40726afe582a3cb1439ca225eb",
    "terrace": "452366fba4c6b5b0b3811f4efe431d1baf83fff435abe29ad52d037a44b96ace",
    "screenkeep": "ad2d59666ef7a3f024ee5bb5ea70f1e795fc3b16436a983282d84f1786eefe25",
    "minterms": "50b56ea74d4aa5d993d667a1cfa704e048aca8e807c0eb0a4798f14ef2e2a9f2",
    "civicdone": "c84c757eb71c08ad5365b31f4153bb62fd504b2f73852997cc52cb0ea45fbb3b",
    "streetsite": "3b922b9666105c4aaee77bd329c5b6952c8f7b0cffcd5e3e6228dde9989c6088",
    "rackroof": "9721eb8fe0da35105f0a4a69e0ca62a5876ef86a3a30705ffb1dada99aa7aba0",
}


def test_invalid_snapshot_and_task(monkeypatch, tmp_path):
    assert w.SEED == 203011 and tuple(EXPECTED) == w.TASKS
    monkeypatch.setattr(w, "CACHE", tmp_path)
    (tmp_path/"orr").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        w.load("railchange")
    with pytest.raises(ValueError, match="Unknown task"):
        w.load("no such task")


def test_component_closure_target_blindness_and_unseen_category():
    x = np.arange(6000).reshape(1000, 6)
    u, v = np.arange(1000), np.arange(1000)
    u[0] = u[1]
    v[1] = v[2]
    x[2] = x[3]
    fields = list(x.T)
    folds = w._prepare(fields, u % 2, (u, v))[2]
    assert np.unique(folds[:4]).size == 1
    np.testing.assert_array_equal(folds, w._prepare(fields, 1-u % 2, (u, v))[2])
    encoded = w._matrix(pd.Series(["x", "z", "w"]), np.array([True, True, False]))
    np.testing.assert_array_equal(encoded, [[1, 0], [0, 1], [0, 0]])
    with pytest.raises(ValueError, match="One-class"):
        w._prepare(fields, np.zeros(len(u)), (u, v))
    with pytest.raises(ValueError, match="Constant raw"):
        w._prepare(fields + [np.zeros(len(u))], u % 2, (u, v))
    with pytest.raises(ValueError, match="Invalid block"):
        w._partition(np.ones(len(u)))


@pytest.fixture(scope="module")
def panel():
    if not all((w.CACHE / key).exists() for key in w.SOURCES):
        pytest.skip("Prepare the snapshots under outputs/fresh203/catalog first")
    return {t: w.load(t) for t in EXPECTED}


@pytest.mark.parametrize("task", EXPECTED)
def test_rebuild_splits_profiles_and_groups(panel, task):
    data = panel[task]
    assert sha256(b"".join(a.tobytes() for a in data)).hexdigest() == EXPECTED[task]
    x, y, z, yt, tr, val, groups = data
    assert x.dtype == z.dtype == np.float64 and all(
        a.dtype == np.int64 for a in (y, yt, tr, val, groups))
    assert 1000 <= len(y)+len(yt) <= 12000 and len(yt) >= 32
    assert x.shape[1] == z.shape[1] == len(groups) <= 90 and 6 <= groups.max()+1 <= 40
    assert abs(len(yt)/(len(y)+len(yt))-.2) < .02 and abs(len(val)/len(y)-.2) < .02
    np.testing.assert_array_equal(np.sort(np.r_[tr, val]), np.arange(len(y)))
    np.testing.assert_array_equal(np.unique(groups[np.ptp(x[tr], axis=0) > 0]), np.arange(groups.max()+1))
    seen = set()
    for a, b in ((x[tr], y[tr]), (x[val], y[val]), (z, yt)):
        assert set(b) == {0, 1} and np.isfinite(a).all()
        current = set(map(tuple, a))
        assert not current.intersection(seen)
        seen |= current
    fields, labels, keys = w._BUILDERS[task]()
    X, Y, folds, indices = w._prepare(fields, labels, keys)
    for k in keys:
        assert len(set(zip(k, folds, strict=True))) == len(set(k))
    np.testing.assert_array_equal(groups, indices)
    train = folds != 2
    for a, b in zip((x, y, z, yt), (X[train], Y[train], X[~train], Y[~train]), strict=True):
        np.testing.assert_array_equal(a, b)
    assert np.all(folds[train][tr] == 0) and np.all(folds[train][val] == 1)


def test_air_changes_only_outcome_when_next_period_disappears(panel, monkeypatch):
    old, labels, keys = w._airlinks()
    read = pd.read_csv

    def missing(path, *args, **kwargs):
        d = read(path, *args, **kwargs)
        if path.name == "caa24":
            d["number_flights_matched"] = 0
        return d

    monkeypatch.setattr(pd, "read_csv", missing)
    new, zero, same = w._airlinks()
    assert labels.any() and not zero.any() and keys[0].equals(same[0])
    assert len(old) == 16 and (old[3] >= 12).all()
    for before, after in zip(old, new, strict=True):
        np.testing.assert_array_equal(before, after)


def test_rail_estimates_and_missing_values(panel):
    raw = pd.read_csv(w._source("orr"))
    fields, labels, keys = w._railchange()
    # Column names include newlines. Keep all records with a published transfer count.
    transfers = pd.to_numeric(raw.Interchanges.str.replace(",", "", regex=False), errors="coerce")
    valid = raw.loc[transfers.notna()]
    np.testing.assert_array_equal(labels, transfers.dropna() > 0)
    assert list(keys[0]) == list(valid["Main origin or destination station"])
    for a, i in zip(fields[:4], [1, 2, 3, 8], strict=True):
        np.testing.assert_array_equal(a, valid.iloc[:, i].str.replace(",", "", regex=False).astype(int))


def test_cinema_two_registers_and_permit_columns(panel):
    fields, labels, _ = w._screenkeep()
    future = set(w._cinemas(w._source("cnc"), 2025).A)
    old = w._cinemas(w._source("cnc"), 2019).dropna(subset=["D"])
    assert len(fields) == 6 and list(labels) == [key in future for key in old.A]
    np.testing.assert_array_equal(fields[0], old.C.astype(int))
    np.testing.assert_array_equal(fields[1], old.D.astype(int))
    d = w._read("madrid")
    fields, labels, _ = w._terrace()
    d = d[(d.coordenada_x_local > 0) & (d.coordenada_y_local > 0) & d.desc_situacion_terraza.eq("Abierta")]
    np.testing.assert_array_equal(labels, d.id_periodo_terraza.eq(2))
    # No _RA (rest of the year) amount may enter the matrix.
    assert d.Superficie_RA.isna().equals(labels)
    for col, field in zip(["Superficie_ES", "mesas_es", "sillas_es", "sombrillas_es"], fields[-4:], strict=True):
        np.testing.assert_array_equal(field, d[col])


@pytest.mark.parametrize("name,builder,source,label", [
    ("melcycle", w._melcycle, "mel", "bicycle_spaces"),
    ("minterms", w._minterms, "contract", "montant_min"),
    ("civicdone", w._civicdone, "vote", "avancement_operation"),
    ("streetsite", w._streetsite, "work", "localisation_detail"),
    ("rackroof", w._rackroof, "bikeidf", "couvert"),
])
def test_registry_target_and_excluded_fields(panel, name, builder, source, label, monkeypatch):
    fields, labels, keys = builder()
    d = w._read(source)
    raw = d.loc[labels.index, label]
    if name in ("melcycle", "minterms"):
        expected = raw.gt(0)
    elif name == "streetsite":
        expected = raw.str.split(",").map(lambda places: "EMPRISE_CHAUSSEE" in places)
    else:
        expected = raw.eq("FIN" if name == "civicdone" else "OUI")
    np.testing.assert_array_equal(labels, expected)
    # Changing every available target must leave all grouping keys and all predictors intact.
    d.loc[raw.index, label] = 0 if name in ("melcycle", "minterms") else "NON"
    monkeypatch.setattr(w, "_read", lambda _: d)
    new, changed, other = builder()
    assert not changed.any()
    for a, b in zip([*keys, *fields], [*other, *new], strict=True):
        np.testing.assert_array_equal(a, b)
