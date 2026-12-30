"""Verify the frozen 088 data panel without training or inspecting estimators."""

import csv
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.external074 import panel as panel74
from research.holdout088 import panel
from research.hybrid071 import data
from research.validation078 import panel as panel78


def test_source_boundaries():
    names = set(panel.tasks())
    sources = list(panel._SOURCES.values())
    hashes = {s.sha256 for s in sources}
    urls = {s.url for s in sources}
    local = {s.file for s in sources}
    assert len(names) == len(sources) == len(hashes) == len(urls) == len(local) == 30
    assert names.isdisjoint(data.tasks() + panel74.tasks() + panel78.tasks())
    assert urls.isdisjoint(s.url for s in panel78._SOURCES.values())
    assert local.isdisjoint(s.file for s in panel78._SOURCES.values())
    assert hashes.isdisjoint(s.sha256 for p in (panel74, panel78) for s in p._SOURCES.values())
    assert hashes.isdisjoint(sha for _, sha in data._UCI.values())
    uci = {int(s.url.split("/")[-2]) for s in sources if "archive.ics.uci.edu" in s.url}
    assert uci == {351, 412, 579, 1150}
    assert uci.isdisjoint(i for i, _ in data._UCI.values())
    rdatasets = {u.split("/csv/")[-1][:-4] for u in urls if "Rdatasets" in u}
    assert len(rdatasets) == 17 and sum("openml.org" in u for u in urls) == 9
    assert rdatasets.isdisjoint(s.path for s in panel74._SOURCES.values())
    paths = rdatasets | {f"uci-{i}" for i in uci}
    research = Path(__file__).resolve().parents[1] / "research"
    for path in ("development-registry.csv", "renew070/units_sources.csv"):
        with (research / path).open(encoding="utf-8-sig", newline="") as src:
            for row in csv.DictReader(src):
                assert row["task"] not in names and row.get("source_id") not in paths
                assert paths.isdisjoint(row.get("source", "").split(" | "))
                assert not any(d in row["raw_sha256"] for d in hashes)
    for s in sources:
        assert len(bytes.fromhex(s.sha256)) == 32
        assert len(set(s.features)) == len(s.features)
        assert {s.label, "rownames", "patient_id", "subject_id", "diagnostic", "name",
                "desc", "ct_result", "img_id", "ID", "SCH_ID", "case", "book_id",
                "author", "TimeToRecurrence", "uniqueid", "skadkost"}.isdisjoint(s.features)


def test_modified_cache_is_rejected_before_parsing(monkeypatch, tmp_path):
    monkeypatch.setattr(panel, "_CACHE", tmp_path)
    for task in ("meso351", "brant", "jobchange"):
        (tmp_path / panel._SOURCES[task].file).write_bytes(b"modified")
        with pytest.raises(ValueError, match="SHA256"):
            panel.load_split(task, 88011)


def test_conflicting_labels_same_group_unseen_categories_zero(monkeypatch):
    group = np.repeat(np.arange(32), 2)
    frame = pd.DataFrame({"n": group, "c": [f"level-{g}" for g in group]})
    y = np.tile([0, 1], 32)
    monkeypatch.setattr(panel, "_prepare", lambda _: (frame, y))
    x, train, z, test = panel.load_split("example", 88012)
    assert x.shape == (48, 25) and z.shape == (16, 25)
    assert set(x[:, 0]).isdisjoint(z[:, 0])
    assert np.all(x[:, 1:].sum(1) == 1) and not z[:, 1:].any()
    assert train.sum() == 24 and test.sum() == 8


def test_school_selection_and_cap_ignore_labels(monkeypatch):
    n = 40_010
    source = panel._SOURCES["els2002"]
    df = pd.DataFrame({field: np.arange(n) for field in source.features})
    df["SCH_ID"] = np.repeat(np.arange(n // 2), 2)
    df["fight"] = np.tile([0, 1], n // 2)
    monkeypatch.setattr(panel, "_read", lambda _: df)
    before, y = panel._prepare("els2002")
    df["fight"] = 1 - df.fight
    after, z = panel._prepare("els2002")
    pd.testing.assert_frame_equal(before, after)
    np.testing.assert_array_equal(y, 1 - z)
    assert len(before) == 20_000 and df.loc[before.index, "SCH_ID"].is_unique


def test_original_test_block_cannot_enter_cellquality(monkeypatch):
    s = panel._SOURCES["cellquality"]
    df = pd.DataFrame({field: np.arange(4) for field in s.features})
    df["case"] = ["Test", "Train", "Test", "Train"]
    df["class"] = ["PS", "WS", "WS", "PS"]
    monkeypatch.setattr(panel, "_read", lambda _: df)
    x, y = panel._prepare("cellquality")
    np.testing.assert_array_equal(x.index, [1, 3])
    np.testing.assert_array_equal(y, [1, 0])


@pytest.mark.skipif(os.environ.get("BOOSTPATHS_088_AUDIT") != "1", reason="needs public files")
def test_all_90_splits():
    digest = hashlib.sha256()
    total = distinct = capped = 0
    for name in panel.tasks():
        for seed in (88011, 88012, 88013):
            x, y, z, t = panel.load_split(name, seed)
            assert 200 <= len(y) + len(t) <= 20_000
            assert 2 <= x.shape[1] == z.shape[1] <= 150
            assert np.isfinite(x).all() and np.isfinite(z).all()
            keys = panel._profile_keys(x)
            assert not np.isin(panel._profile_keys(z), keys).any()
            _, ids = np.unique(keys, return_inverse=True)
            assert set(t) == {0, 1}
            for j in range(16):
                order = np.random.default_rng(seed + 500 + j * 100).permutation(ids.max() + 1)
                val = order[ids] < (len(order) + 4) // 5
                assert set(y[~val]) == set(y[val]) == {0, 1}, (name, seed, j)
            if seed == 88011:
                total += len(y) + len(t)
                capped += int(len(y) + len(t) == 20_000)
                features, labels = np.vstack([x, z]), np.r_[y, t]
                distinct += np.unique(panel._profile_keys(features)).size
                for label in (0, 1):
                    left = features[labels == label].min(0)
                    right = features[labels != label].max(0)
                    assert not (left > right).any()
            for a in (x, y, z, t):
                digest.update(str((a.shape, a.dtype.str)).encode())
                digest.update(np.ascontiguousarray(a).view("u1"))
    assert (total, distinct, capped) == (148515, 127891, 4)
    assert digest.hexdigest() == "f641ce2186ff637cb5076512fd6960350b385bc59735f87f29bf3cf389c91d0f"
