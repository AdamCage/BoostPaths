"""Verify the frozen public 078 sources without training classifiers."""

import csv
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.external074 import panel as previous
from research.hybrid071 import data
from research.validation078 import panel


def test_source_boundaries():
    sources = list(panel._SOURCES.values())
    names = set(panel.tasks())
    hashes = {s.sha256 for s in sources}
    assert len(names) == len(sources) == len(hashes) == 22
    assert len({s.url for s in sources}) == len({s.file for s in sources}) == 22
    assert names.isdisjoint(previous.tasks() + data.tasks())
    assert hashes.isdisjoint(s.sha256 for s in previous._SOURCES.values())
    assert hashes.isdisjoint(sha for _, sha in data._UCI.values())
    uci = {int(s.url.split("/")[-2]) for s in sources if "archive.ics.uci.edu" in s.url}
    # OpenML 23512 is an excerpt of UCI HIGGS.
    uci.add(280)
    assert len(uci) == 7 and uci.isdisjoint(i for i, _ in data._UCI.values())
    paths = {f"uci-{i}" for i in uci}
    rdatasets = {s.url.split("/csv/")[-1][:-4] for s in sources if "Rdatasets" in s.url}
    assert len(rdatasets) == 5
    assert rdatasets.isdisjoint(s.path for s in previous._SOURCES.values())
    paths.update(rdatasets)
    research = Path(__file__).resolve().parents[1] / "research"
    for path in ("development-registry.csv", "renew070/units_sources.csv"):
        with (research / path).open(encoding="utf-8-sig", newline="") as src:
            for row in csv.DictReader(src):
                assert row["task"] not in names and row.get("source_id") not in paths
                assert paths.isdisjoint(row.get("source", "").split(" | "))
                assert not any(d in row["raw_sha256"] for d in hashes)
    for s in sources:
        assert len(bytes.fromhex(s.sha256)) == 32
        assert len(s.features) == len(set(s.features))
        assert {s.label, "rownames", "GameID", "id", "PatientId", "AppointmentID",
                "pidnum", "Study", "Run"}.isdisjoint(s.features)


def test_reject_modified_arff(tmp_path, monkeypatch):
    monkeypatch.setattr(panel, "_CACHE", tmp_path)
    (tmp_path / "451.arff").write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA256"):
        panel.load_split("irishcert", 78011)


def test_train_only_categories_and_conflicting_repeats(monkeypatch):
    groups = np.repeat(np.arange(32), 2)
    frame = pd.DataFrame({"n": groups, "c": [f"level-{g}" for g in groups]})
    labels = np.tile([0, 1], 32)
    monkeypatch.setattr(panel, "_prepare", lambda _: (frame, labels))
    x, y, z, t = panel.load_split("synthetic", 78012)
    assert x.shape == (48, 25) and z.shape == (16, 25)
    assert np.all(x[:, 1:].sum(1) == 1) and not z[:, 1:].any()
    assert set(x[:, 0]).isdisjoint(z[:, 0])
    assert y.sum() == 24 and t.sum() == 8


def test_appointment_representative_and_cap_independent_of_label(monkeypatch):
    n = 60_100
    df = pd.DataFrame({
        "PatientId": np.repeat(np.arange(n // 2), 2),
        "ScheduledDay": "2016-04-25T18:12:00Z",
        "AppointmentDay": "2016-05-01T00:00:00Z",
        "Age": 18, "Gender": "F", "Scholarship": 1, "Hipertension": 0,
        "Diabetes": 0, "Alcoholism": 0, "Handcap": 0, "SMS_received": 1,
        "No-show": np.tile(["Yes", "No"], n // 2),
    })
    monkeypatch.setattr(panel, "_read", lambda _: df)
    before, y = panel._prepare("noshow")
    df["No-show"] = df["No-show"].map({"Yes": "No", "No": "Yes"})
    after, t = panel._prepare("noshow")
    assert len(before) == 30_000 and df.loc[before.index, "PatientId"].is_unique
    assert before.lead_days.eq(6).all() and "SMS_received" not in before
    pd.testing.assert_frame_equal(before, after)
    np.testing.assert_array_equal(y, 1 - t)


@pytest.mark.skipif(os.environ.get("BOOSTPATHS_078_AUDIT") != "1", reason="needs public files")
def test_all_66_splits():
    checksum = hashlib.sha256()
    total = distinct = large = 0
    for name in panel.tasks():
        for seed in (78011, 78012, 78013):
            x, y, z, t = panel.load_split(name, seed)
            assert 200 <= len(y) + len(t) <= 30_000
            assert 4 <= x.shape[1] == z.shape[1] <= 150
            assert np.isfinite(x).all() and np.isfinite(z).all()
            keys = panel._profile_keys(x)
            assert not np.isin(panel._profile_keys(z), keys).any()
            _, ids = np.unique(keys, return_inverse=True)
            assert set(t) == {0, 1}
            for j in range(16):
                order = np.random.default_rng(seed + 500 + j * 100).permutation(ids.max() + 1)
                val = order[ids] < (len(order) + 4) // 5
                assert set(y[~val]) == set(y[val]) == {0, 1}, (name, seed, j)
            if seed == 78011:
                total += len(y) + len(t)
                large += int(len(y) + len(t) >= 10_000)
                features, labels = np.vstack([x, z]), np.r_[y, t]
                distinct += np.unique(panel._profile_keys(features)).size
                for label in (0, 1):
                    left = features[labels == label].min(0)
                    right = features[labels != label].max(0)
                    assert not (left > right).any()
            for a in (x, y, z, t):
                checksum.update(str((a.shape, a.dtype.str)).encode())
                checksum.update(np.ascontiguousarray(a).view("u1"))
    assert (total, distinct, large) == (216632, 179653, 7)
    assert checksum.hexdigest() == "98c04c110a9197d55e0446b129e7fa8bd4dcd05b9b3b0aa050dddc1bb7005c07"
