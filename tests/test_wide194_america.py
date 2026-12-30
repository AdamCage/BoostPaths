"""Audit wide194.america offline when the pinned source cache is present."""
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from research.wide194 import america as us


FROZEN = {
    "suitepower": "dff0a60827db893738c883d79a5050f26fc2fcc9d4974af756a277275ccb9fc0",
    "vegetable": "49783f3c216e4b5eacb8392f9d6ab1fdf4d75049ad23f9c5ecbcf29be7f654d2",
    "farmmarket": "c9da4c81be5a32608f25e2631c5d643dee924318e31629c7bebc7c28caacb6c7",
    "rigid": "682a650a2baf847162b27cc2298dffc79c64491d0f7ff433f21b9f7508267aee",
    "retailspace": "690e2ea6534dd8f478e01ed6b4fd20f7915a0756c605a218474109f1a29618a7",
    "recovery": "9c1b1bf31a16f667c281afd6217c3f7107ad9ac4e4197ca6ffc14c48bee75171",
    "entries": "cf062aabd2262963c88fc74d2705d99dceef87356502d07f1e1223dd7c6d26c3",
    "gridmeters": "9b0abd53c440db9b59b12403e9df37fcaf3eeb88baadde5f79e69ead9eb3fcdc",
}


def test_registry_and_invalid_cache(tmp_path, monkeypatch):
    assert tuple(FROZEN) == us.TASKS
    assert len(set(us.SOURCES.values())) == 9
    with pytest.raises(ValueError, match="Unknown task"):
        us.load("unknown")
    monkeypatch.setattr(us, "CACHE", tmp_path)
    (tmp_path / "apt.csv").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        us.load("suitepower")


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
    assert len(ids) == d.shape[0] - 12000
    assert len(set(ids % len(d))) == len(ids)


@pytest.fixture(scope="module")
def panel():
    if not all((us.CACHE / f).is_file() for f in us.SOURCES):
        pytest.skip("Prepare the 194 US and Canada data cache first")
    return {name: us.load(name) for name in us.TASKS}


@pytest.mark.parametrize("name", FROZEN)
def test_arrays_classes_profiles_blocks_and_hash(panel, name):
    arrays = panel[name]
    assert sha256(b"".join(v.tobytes() for v in arrays)).hexdigest() == FROZEN[name]
    x, y, test, yt, tr, val, groups = arrays
    assert all(a.dtype == np.float64 and a.ndim == 2 and np.isfinite(a).all() for a in (x, test))
    assert all(a.dtype == np.int64 and a.ndim == 1 for a in (y, yt, tr, val, groups))
    assert x.shape[1] == test.shape[1] == len(groups) <= 96
    np.testing.assert_array_equal(np.unique(groups), np.arange(groups.max()+1))
    assert 8 <= groups.max()+1 <= 32
    assert 1800 <= len(x)+len(test) <= 40000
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


def test_county_dates_and_disclosure(panel):
    from zipfile import ZipFile

    with ZipFile(us.CACHE / "market.zip") as archive:
        with archive.open("StateAndCountyData.csv") as f:
            raw = pd.read_csv(f, dtype=str, usecols=["FIPS", "Variable_Code", "Value"])
    frame, y, state, _ = us._farmmarket()
    actual = raw[raw.Variable_Code.eq("FMRKT18")].set_index("FIPS").loc[frame.index]
    assert all(c.endswith(("16", "17")) for c in frame)
    assert frame.index.is_unique and (frame.values >= 0).all()
    np.testing.assert_array_equal(state, frame.index.str[:2])
    np.testing.assert_array_equal(y, pd.to_numeric(actual.Value) > 0)


def test_lagged_sector_counts(panel):
    cols = ["year", "msa", "sector", "emp", "estabs_entry", "estabs_exit"]
    raw = pd.read_csv(us.CACHE / "metro.csv", usecols=cols, dtype=str)
    past, future = (raw[raw.year.eq(t)].set_index(["msa", "sector"]) for t in ("2021", "2023"))
    x, y, area, _ = us._entries()
    keys = pd.MultiIndex.from_arrays([area, x.sector])
    assert keys.is_unique and not any("future" in c for c in x)
    for col in ("emp", "estabs_entry", "estabs_exit"):
        np.testing.assert_array_equal(x[col], pd.to_numeric(past.loc[keys, col]))
    np.testing.assert_array_equal(y, pd.to_numeric(future.loc[keys, "estabs_entry"]) >
                                  pd.to_numeric(future.loc[keys, "estabs_exit"]))


def test_reporting_units_and_omissions(panel):
    x, y, _, _ = us._recovery()
    assert x.index.is_unique
    assert set(x.columns).isdisjoint({*range(90, 96), 107, 108})
    raw = pd.read_csv(us.CACHE / "tri.csv", encoding="latin1", usecols=[2, 49, 50, 94])
    raw.columns = ["frs", "form", "unit", "recycled"]
    reports = raw[(raw.form == "R") & (raw.unit == "Pounds")]
    positive = reports.groupby("frs").recycled.sum().loc[x.index].gt(0)
    np.testing.assert_array_equal(y, positive)
    x, _, ids, _ = us._gridmeters()
    assert ids.nunique() < len(ids) and set(x.year) == {2022, 2023}
    assert list(x.columns) == ["year", "ownership", *"JKLMNOPQR"]
    assert x[list("JKLMNOPQR")].ge(0).all().all()
