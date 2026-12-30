"""Metadata and offline checks for the 072 transfer panel."""

from collections import Counter
import hashlib
import os

import numpy as np
import pytest

from research.sparse072 import panel


def test_frozen_frame_and_source_boundaries():
    rows = panel.inventory()
    names = panel.tasks()
    assert len(rows) == 165 and len(names) == len(set(names)) == 84
    assert not set(names).intersection(panel.previous_tasks())
    assert len({rows[t]["family"] for t in names}) == len(names)
    assert len({rows[t]["source"] for t in names}) == len(names)
    assert len(panel._EXPANDED) == 18 and set(panel._EXPANDED) < set(names)
    assert all(int(rows[t]["matrix"]["n"]) == 3000 for t in panel._EXPANDED)
    reasons = Counter(r["status"].split(":")[0] for r in rows.values())
    assert reasons == {
        "group": 41, "include": 84, "071": 19, "constructed": 8, "prior_related": 1,
        "definition": 5, "temporal": 5, "sensor_missing": 2,
    }
    for r in rows.values():
        if r["status"].startswith("group:"):
            chosen = r["status"].split(":")[1]
            assert chosen in names and rows[chosen]["family"] == r["family"]
    with pytest.raises(ValueError, match="Unknown"):
        panel.load_split("adult", 72041)


def test_legacy_sample_checked_before_expansion(monkeypatch):
    # 061 used first occurrence for equal profiles, including conflicting labels.
    x = np.arange(16000, dtype=np.float64)[:, None]
    y = (x[:, 0] % 2).astype(np.int8)
    idx = np.sort(np.random.default_rng([61031, 1]).choice(len(y), 3000, replace=False))
    digest = panel._digest(x[idx], y[idx])
    monkeypatch.setattr(panel, "inventory", lambda: {"a": {"matrix": {"sha256": digest}}})
    a, b = panel._expand("a", np.vstack([x, x]), np.r_[y, 1 - y], None, 1)
    assert len(b) == len(np.unique(a)) == 15000
    np.testing.assert_array_equal(a[:, 0] % 2, b)
    with pytest.raises(ValueError, match="070 control"):
        panel._expand("a", x, 1 - y, None, 1)


def test_bad_cache_does_not_trigger_silent_replacement(monkeypatch, tmp_path):
    monkeypatch.setattr(panel, "_CACHE", tmp_path)
    x = np.zeros((361, 9), dtype=float)
    np.savez(tmp_path / "cars04.npz", x=x, y=(np.arange(len(x)) % 2).astype(np.int8))
    with pytest.raises(ValueError, match="unexpected prepared matrix"):
        panel.load_split("cars04", 72041)


def test_concrete_mixtures_are_disjoint_at_all_ages(monkeypatch):
    group = np.repeat(np.arange(100), 3)
    age = np.tile([7, 28, 90], 100)
    x = np.column_stack((group, age)).astype(float)
    y = (age > 7).astype(np.int8)
    monkeypatch.setattr(panel, "_matrix", lambda name: (x, y))
    train, labels, test, targets = panel.load_split("concrete", 22)
    assert len(labels) == 225 and len(targets) == 75
    assert set(train[:, 0]).isdisjoint(test[:, 0])
    np.testing.assert_array_equal(labels, train[:, 1] > 7)
    np.testing.assert_array_equal(targets, test[:, 1] > 7)


@pytest.mark.skipif(os.environ.get("BOOSTPATHS_072_AUDIT") != "1", reason="needs local public caches")
def test_all_252_splits():
    checksum = hashlib.sha256()
    n = 0
    for task in panel.tasks():
        x, y = panel._matrix(task)
        assert len(y) == np.unique(panel._profile_keys(x)).size
        n += len(y)
        for label in (0, 1):
            assert not (x[y == label].min(0) > x[y != label].max(0)).any()
        for seed in (72041, 72042, 72043):
            x, y, z, t = panel.load_split(task, seed)
            assert not np.isin(panel._profile_keys(z), panel._profile_keys(x)).any()
            for a in (x, y, z, t):
                checksum.update(str((a.shape, a.dtype.str)).encode())
                checksum.update(np.ascontiguousarray(a).view("u1"))
    assert n == 206094
    assert checksum.hexdigest() == "19179eb9606db0c8fc7708a4d2e30195d3ef1cfdfb8591fbbaefee52845ea262"
