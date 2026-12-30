"""Verify the frozen public 074 register without fitting classifiers."""

import csv
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.external074 import panel
from research.hybrid071 import data


def test_sources_not_recycled():
    sources = list(panel._SOURCES.values())
    paths = {s.path for s in sources}
    checksums = {s.sha256 for s in sources}
    names = set(panel.tasks())
    assert len(paths) == len(checksums) == len(names) == 25
    assert names.isdisjoint(data.tasks())
    assert checksums.isdisjoint(sha for _, sha in data._UCI.values())
    root = Path(__file__).resolve().parents[1] / "research"
    for path in ("development-registry.csv", "renew070/units_sources.csv"):
        with (root / path).open(encoding="utf-8-sig", newline="") as stream:
            for record in csv.DictReader(stream):
                assert record["task"] not in names
                assert paths.isdisjoint(record.get("source", "").split(" | "))
                assert not any(d in record["raw_sha256"] for d in checksums)
    for s in sources:
        assert len(bytes.fromhex(s.sha256)) == 32
        columns = s.features.split()
        assert len(set(columns)) == len(columns)
        assert {s.label, "rownames", "caseid", "id"}.isdisjoint(columns)


def test_unverified_download_cannot_enter_panel(monkeypatch, tmp_path):
    monkeypatch.setattr(panel, "_CACHE", tmp_path)
    (tmp_path / "AER_Affairs.csv").write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA256"):
        panel.load_split("affairs", 74011)


def test_conflicting_labels_stay_together_and_categories_use_training_only(monkeypatch):
    groups = np.repeat(np.arange(32), 2)
    frame = pd.DataFrame({"n": groups, "c": [f"level-{g}" for g in groups]})
    labels = np.tile([0, 1], 32)
    monkeypatch.setattr(panel, "_prepare", lambda _: (frame, labels))
    x, y, z, t = panel.load_split("synthetic", 74012)
    assert x.shape == (48, 25) and z.shape == (16, 25)
    assert np.all(x[:, 1:].sum(1) == 1) and not z[:, 1:].any()
    assert set(x[:, 0]).isdisjoint(z[:, 0])
    assert y.sum() == 24 and t.sum() == 8


def test_one_occupant_per_crash_within_year(monkeypatch):
    source = panel._SOURCES["nass"]
    frame = pd.DataFrame({name: np.arange(6) for name in source.features.split()})
    frame["caseid"] = ["1:3:1", "1:3:1", "1:3:2", "1:3:1", "1:4:1", "2:4:1"]
    frame["yearacc"] = [1998, 1998, 1998, 1999, 1999, 1999]
    frame["dead"] = ["dead", "alive"] * 3
    monkeypatch.setattr(panel, "_read", lambda _: frame)
    prepared, y = panel._prepare("nass")
    assert sorted(prepared.index)[1:] == [3, 4, 5]
    frame["dead"] = frame["dead"].map({"dead": "alive", "alive": "dead"})
    changed, t = panel._prepare("nass")
    pd.testing.assert_frame_equal(prepared, changed)
    np.testing.assert_array_equal(y, 1 - t)


@pytest.mark.skipif(os.environ.get("BOOSTPATHS_074_AUDIT") != "1", reason="needs public CSVs")
def test_all_75_splits():
    checksum = hashlib.sha256()
    total = 0
    for name in panel.tasks():
        for seed in (74011, 74012, 74013):
            x, y, z, t = panel.load_split(name, seed)
            assert 200 <= len(y) + len(t) <= 15000
            assert 4 <= x.shape[1] == z.shape[1] <= 27
            assert np.isfinite(x).all() and np.isfinite(z).all()
            keys = panel._profile_keys(x)
            assert not np.isin(panel._profile_keys(z), keys).any()
            _, ids = np.unique(keys, return_inverse=True)
            order = np.random.default_rng(seed + 500).permutation(ids.max() + 1)
            val = order[ids] < (len(order) + 4) // 5
            for part in (y[~val], y[val], t):
                assert set(part) == {0, 1}
            if seed == 74011:
                total += len(y) + len(t)
                features, labels = np.vstack([x, z]), np.r_[y, t]
                for label in (0, 1):
                    assert not (features[labels == label].min(0) >
                                features[labels != label].max(0)).any()
            for a in (x, y, z, t):
                checksum.update(str((a.shape, a.dtype.str)).encode())
                checksum.update(np.ascontiguousarray(a).view("u1"))
    assert total == 82389
    assert checksum.hexdigest() == "6899e52106b9924db715ddab95760127fc3fe2ce888f97d6ba954c292a49e143"
