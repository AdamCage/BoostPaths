"""Audit field182.us offline when the pinned source cache is present."""
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from research.field182 import us


FROZEN = {
    "growth": "444a8ea6f6b2d14dde67b252c2f7b3f1b6c05df735dc0e76fac95582aaa54e9d",
    "restock": "fd2d314143e8aadeba811b92c86b030f2ed899bd99b4701be15bcc06a920cf92",
    "patrol": "43aca86eb02be21d1a3f31229f686b20f191858ec9da50e997d011340e67d099",
    "usbpower": "98a882a153aee543d647a8c9ac4c4a50d206aa1eb316b1544a32c088665b0a9b",
    "wellkind": "1cc5ab902c013571c615c0d89601d23dba77df80e7d593fe8f3f58e2b0c02b80",
    "parkarea": "81d111d1eada40f3167c4c12b657c2547c3ee91a6337e21173f0176bbae45ee0",
    "busfuel": "dd057a8d9b3f9510839b129d9743348a94d62b6274d43c83e7670783f46634dd",
    "overdue": "909181f6dbb1a71535f57fc7d65335ac6b93a4e7bcca743bf7dfea5f60f9d78e",
    "erate": "73c296a3897fd3f4c9b3e89355b22e8a5b937e143fd2ab88e5c9ca8f6c28fd2e",
}


def test_registry_and_invalid_cache(tmp_path, monkeypatch):
    assert tuple(FROZEN) == us.TASKS
    assert len(set(us.SOURCES.values())) == 10
    with pytest.raises(ValueError, match="Unknown task"):
        us.load("unknown")
    monkeypatch.setattr(us, "CACHE", tmp_path)
    (tmp_path / "bls22.csv").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        us.load("growth")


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
    d = pd.DataFrame(dict(x=np.arange(36000)))
    ids = us._representatives(pd.concat([d, d], ignore_index=True))
    assert len(ids) == 30000
    assert len(set(ids % len(d))) == len(ids)


@pytest.fixture(scope="module")
def panel():
    if not all((us.CACHE / f).is_file() for f in us.SOURCES):
        pytest.skip("Prepare the 182 US data cache first")
    return {name: us.load(name) for name in us.TASKS}


@pytest.mark.parametrize("name", FROZEN)
def test_arrays_classes_profiles_blocks_and_hash(panel, name):
    arrays = panel[name]
    assert sha256(b"".join(v.tobytes() for v in arrays)).hexdigest() == FROZEN[name]
    x, y, test, yt, tr, val, groups = arrays
    assert all(a.dtype == np.float64 and a.ndim == 2 and np.isfinite(a).all() for a in (x, test))
    assert all(a.dtype == np.int64 and a.ndim == 1 for a in (y, yt, tr, val, groups))
    assert x.shape[1] == test.shape[1] == len(groups) <= 80
    np.testing.assert_array_equal(np.unique(groups), np.arange(groups.max()+1))
    assert 4 <= groups.max()+1 <= 32
    assert 1500 <= len(x)+len(test) <= 35000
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


def test_lagged_sales_and_grouped_dates(panel):
    raw = pd.read_csv(us.CACHE / "sales.csv", dtype={"item_code": str})
    raw = raw.set_index(["item_code", "supplier", "item_type", "cal_month_num"])
    frame, label, _, _ = us._restock()
    for when in (7, 8, 9):
        for field in ("whs_sales", "rtl_sales", "rtl_transfers"):
            values = raw.xs(when, level="cal_month_num")[field].reindex(frame.index)
            np.testing.assert_array_equal(values, frame[f"{field}_{when}"])
    actual = raw.xs(10, level="cal_month_num").rtl_transfers.reindex(frame.index)
    assert actual.notna().all()
    np.testing.assert_array_equal(actual > 0, label)
    assert panel["restock"][-1].tolist() == [0]*3 + [1]*3 + [2]*3 + [3]*3
    assert panel["patrol"][-1].tolist() == [0, 1] + [2]*6 + [3, 3]


def test_county_time_separation_and_space_blocks(panel):
    frame, target, _, _ = us._growth()
    past = pd.read_csv(us.CACHE / "bls22.csv", dtype={"area_fips": str})
    future = pd.read_csv(us.CACHE / "bls24.csv", dtype={"area_fips": str})
    assert past.year.eq(2022).all() and future.year.eq(2024).all()
    prior = past[past.agglvl_code == 70].set_index("area_fips")
    outcome = future[future.agglvl_code == 70].set_index("area_fips")
    pd.testing.assert_frame_equal(frame, prior.loc[frame.index, frame.columns])
    np.testing.assert_array_equal(target, outcome.loc[frame.index, "oty_annual_avg_emplvl_chg"] > 0)
    for name, grid in (("patrol", 100), ("parkarea", 100), ("wellkind", 10)):
        x, _, test, _, tr, val, _ = panel[name]
        cells = [set(map(tuple, np.floor(a[:, :2]*grid))) for a in (x[tr], x[val], test)]
        assert len(set.union(*cells)) == sum(map(len, cells))


def test_application_no_duplicate_district(panel):
    raw = pd.read_csv(us.CACHE / "erate.csv")
    f, y, key, _ = us._erate()
    district = raw.loc[f.index, "epc_organization_id"]
    assert district.is_unique
    assert raw.loc[f.index, "chosen_category_of_service"].eq("Category1").all()
    positive = set(raw[raw.chosen_category_of_service == "Category2"].epc_organization_id)
    np.testing.assert_array_equal(district.isin(positive), y)
    np.testing.assert_array_equal(raw.loc[f.index, "org_state"], key)
    assert list(f) == ["latitude", "longitude", "full_time_students", "urban"]
