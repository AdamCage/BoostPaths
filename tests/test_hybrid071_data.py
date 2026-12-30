"""071 panel checks. The optional full replay reads only SHA-256-pinned public sources."""

import hashlib
import io
import os

import numpy as np
import pandas as pd
import pytest

from research.hybrid071 import data


def test_sources_disjoint_and_pinned():
    assert len(set(data.tasks())) == len(data.tasks()) == 32
    assert len(data.external_tasks()) == 12
    assert len(data.fixed_tasks()) == 7
    assert set(data.fixed_tasks()) < set(data.external_tasks()) < set(data.tasks())
    sources = []
    for name in data.tasks():
        if name in data._UCI:
            sources.append(data._UCI[name])
        else:
            source = (data.holdout_data._SOURCES | data.random_sources._SOURCES)[name]
            sources.append((source.uci_id, source.sha256))
    assert len({key for key, _ in sources}) == len(data.tasks())
    assert len({bytes.fromhex(value) for _, value in sources}) == len(data.tasks())
    with pytest.raises(ValueError, match="Unknown"):
        data.load_split("missing", 42)


def test_external_cache_checks_bytes_before_parsing(tmp_path, monkeypatch):
    blob = b"ID,feature\n3,2\n"
    monkeypatch.setattr(data, "_CACHE", tmp_path)
    monkeypatch.setitem(data._UCI, "example", (1, hashlib.sha256(blob).hexdigest()))
    monkeypatch.setattr(data, "urlopen", lambda url, timeout: io.BytesIO(b"wrong"))
    with pytest.raises(ValueError, match="SHA-256"):
        data._read("example")
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(data, "urlopen", lambda url, timeout: io.BytesIO(blob))
    assert data._read("example").feature.tolist() == [2]
    cached = tmp_path / "1.csv"
    assert cached.read_bytes() == blob
    cached.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        data._read("example")


def test_duplicate_blocks_keep_both_labels_and_signed_zeros(monkeypatch):
    n = 20
    X = np.column_stack((np.repeat(np.arange(n), 2), np.tile([0.0, -0.0], n)))
    X.setflags(write=False)
    y = np.tile([0, 1], n).astype(np.int8)
    monkeypatch.setattr(data, "_familiar", lambda name: (X, y))
    train, labels, test, targets = data.load_split("rice", 123)
    assert (len(train), len(test)) == (30, 10)
    assert set(train[:, 0]).isdisjoint(test[:, 0])
    assert labels.sum() == 15 and targets.sum() == 5
    monkeypatch.setattr(data, "_familiar", lambda name: (X, 1 - y))
    a, b, c, d = data.load_split("rice", 123)
    for observed, expected in zip((a, b, c, d), (train, 1 - labels, test, 1 - targets)):
        np.testing.assert_array_equal(observed, expected)


def test_occupancy_uses_future_block_with_gap_and_drops_repeated_test_profile(monkeypatch):
    fixture = pd.DataFrame({
        "id": np.arange(6),
        "date": ["2015-02-13"] * 2 + ["2015-02-14"] + ["2015-02-15"] * 3,
        "Light": [1, 2, 3, 4, 5, 1],
        "Occupancy": [1, 0, 0, 0, 1, 0],
    })
    monkeypatch.setattr(data, "_read", lambda name: fixture.copy())
    for seed in range(3):
        x, y, z, t = data.load_split("occupancy", seed)
        assert x.shape == z.shape == (2, 1)
        assert dict(zip(x[:, 0], y)) == {1: 1, 2: 0}
        assert dict(zip(z[:, 0], t)) == {4: 0, 5: 1}


def test_grouped_readmission_excludes_terminal_cases_and_unseen_levels():
    columns = (
        "age gender race admission_type_id admission_source_id discharge_disposition_id "
        "max_glu_serum A1Cresult metformin insulin change diabetesMed "
        "time_in_hospital num_lab_procedures num_procedures num_medications "
        "number_outpatient number_emergency number_inpatient number_diagnoses"
    ).split()
    df = pd.DataFrame(1, columns=columns, index=np.arange(20))
    df["readmitted"] = ["<30", "NO"] * 10
    df["patient_nbr"] = np.repeat(np.arange(10), 2)
    df.loc[[18, 19], "discharge_disposition_id"] = [11, 13]
    df["race"] = "train"
    X, y, train, test = data._readmission(df, 1)
    assert len(y) == 18 and int(y.sum()) == 9
    assert set(df.iloc[train].patient_nbr).isdisjoint(df.iloc[test].patient_nbr)
    df.loc[test, "race"] = "held_out_only"
    changed = data._readmission(df, 1)[0]
    assert X.shape == changed.shape
    np.testing.assert_array_equal(X[train], changed[train])
    assert not np.array_equal(X[test], changed[test])


@pytest.mark.skipif(os.environ.get("BOOSTPATHS_071_AUDIT") != "1", reason="opt-in public data replay")
def test_all_82_outer_splits():
    checksum = hashlib.sha256()
    for name in data.tasks():
        seeds = (71031,) if name in data.fixed_tasks() else (71031, 71032, 71033)
        for seed in seeds:
            x, y, z, t = data.load_split(name, seed)
            assert x.dtype == z.dtype == np.float64 and y.dtype == t.dtype == np.int8
            assert not np.isin(data._profile_keys(z), data._profile_keys(x)).any()
            for a in (x, y, z, t):
                checksum.update(str((a.shape, a.dtype.str)).encode())
                checksum.update(np.ascontiguousarray(a).view("u1"))
    assert checksum.hexdigest() == "8d450ac606bbe0de4ff8e00891680ac0b35927352309e29ff9ea627353568a7d"
