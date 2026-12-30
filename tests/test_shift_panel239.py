"""Offline ARFF fixtures for the 239 block design. No files or models required."""

from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

from research.shift239 import panel


class _Memory(dict):
    def __truediv__(self, path):
        return SimpleNamespace(read_bytes=lambda: self[path])


def _put(monkeypatch, source, body):
    path = panel.SOURCES[source][0]
    panel.ROOT[path] = body
    monkeypatch.setitem(panel.SOURCES, source, (path, sha256(body).hexdigest()))


def _install(monkeypatch, task, *, flip=None):
    monkeypatch.setattr(panel, "ROOT", _Memory())
    blocks = panel.BLOCKS[task]
    k = len(blocks)
    n = 8*k
    monkeypatch.setitem(panel._SIZE, task, (n, 2))
    lines = ["% small dense synthetic file", "@RELATION example"]
    if task == "fires":
        lines += ["@attribute 'image' numeric", "@attribute 'y' {'burned','no burn'}"]
    if task == "trees":
        lines += ["@attribute 'region3' string", "@attribute 'y' {'Not tree','Tree'}"]
    lines += ["@attribute U real", "@attribute V real"]
    if task == "jannis":
        lines.append("@attribute class STRING")
    lines.append("@data")
    for i in range(n):
        # A sorted class column makes accidental use of the original order visible.
        positive = int((i >= n//2) != (i % k == flip))
        block = blocks[i % k]
        if task == "jannis":
            lines.append(f"{i},{1000-i},{positive}")
        elif task == "fires":
            label = ("no burn", "burned")[positive]
            lines.append(f'{block},"{label}",{i},{1000-i}')
        else:
            label = ("Not tree", "Tree")[positive]
            lines.append(f'"{block}","{label}",{i},{1000-i}')
    _put(monkeypatch, task, "\n".join(lines).encode())
    if task == "jannis":
        splits = ["@relation jannis_splits", "@attribute type {TRAIN,TEST}",
                  "@attribute rowid numeric", "@attribute repeat numeric",
                  "@attribute fold numeric", "@data"]
        # The split archive order must not become the ordering of the rows.
        for fold in reversed(blocks):
            for i in reversed(range(n)):
                mode = "TEST" if i % k == fold else "TRAIN"
                splits.append(f"{mode},{i},0,{fold}")
        _put(monkeypatch, "jannis_splits", "\n".join(splits).encode())


def test_frozen_sources_and_design():
    assert panel.TASKS == ("jannis", "fires", "trees")
    assert panel.BLOCKS == {"jannis": tuple(range(10)), "fires": (306, 326, 329, 395),
                            "trees": ("NE", "NW", "S")}
    assert panel._SIZE == {"jannis": (57580, 54), "fires": (1491, 46), "trees": (5956, 21)}
    assert set(panel.SOURCES) == set(panel.TASKS) | {"jannis_splits"}
    assert all(len(bytes.fromhex(h)) == 32 for _, h in panel.SOURCES.values())


@pytest.mark.parametrize("task", panel.TASKS)
def test_every_block_and_next_validation_block(monkeypatch, task):
    _install(monkeypatch, task)
    blocks = panel.BLOCKS[task]
    k = len(blocks)
    source = np.arange(8*k, dtype=np.int64)
    tested, validated = [], []
    for fold, label in enumerate(blocks):
        data, meta = panel.load(task, np.int64(fold))
        assert json.loads(json.dumps(meta, allow_nan=False)) == meta
        x, y, test, yt, tr, va, groups = data
        assert all(a.flags.c_contiguous for a in data)
        assert x.dtype == test.dtype == np.float64
        assert all(a.dtype == np.int64 for a in (y, yt, tr, va, groups))
        np.testing.assert_array_equal(groups, [0, 1])
        outer, held = x[:, 0].astype(np.int64), test[:, 0].astype(np.int64)
        np.testing.assert_array_equal(x[:, 1], 1000-outer)
        np.testing.assert_array_equal(test[:, 1], 1000-held)
        assert x.shape == (8*(k-1), 2) and test.shape == (8, 2)
        np.testing.assert_array_equal(y, outer >= 4*k)
        np.testing.assert_array_equal(yt, held >= 4*k)
        np.testing.assert_array_equal(np.sort(np.r_[outer, held]), source)
        np.testing.assert_array_equal(np.sort(np.r_[tr, va]), np.arange(len(outer)))
        assert (np.diff(tr) > 0).all() and (np.diff(va) > 0).all()
        assert np.all(held % k == fold) and np.all(outer[va] % k == (fold+1) % k)
        assert set(outer[tr] % k) == set(range(k)) - {fold, (fold+1) % k}
        tested.extend(held)
        validated.extend(outer[va])
        assert meta["seed"] == 239011+fold and meta["fold"] == fold and meta["task"] == task
        assert meta["test_block"] == label and meta["valid_block"] == blocks[(fold+1) % k]
        assert meta["n_train"] == meta["profiles_train"] == len(outer)
        assert meta["n_test"] == meta["profiles_test"] == len(held)
        assert meta["n_inner"] == len(tr) and meta["n_valid"] == len(va)
        assert meta["inner_positive"] == 4*(k-2) and meta["valid_positive"] == 4
        assert meta["train_positive"] == 4*(k-1) and meta["test_positive"] == 4
        assert meta["overlap"] == meta["missing_train"] == meta["missing_test"] == 0
        assert meta["features"] == meta["groups"] == 2
        assert meta["source_sha256"] == panel.SOURCES[task][1]
        assert meta["train_order_hash"] == panel.digest(outer)
        assert meta["test_order_hash"] == panel.digest(held)
        assert meta["groups_hash"] == panel.digest(groups)
        assert meta["data_hash"] == panel.digest(x, y, test, yt)
        assert meta["split_hash"] == panel.digest(tr, va)
        for role, actual in enumerate((outer, held)):
            expected = np.sort(actual)
            np.random.default_rng([239011+fold, role]).shuffle(expected)
            np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(sorted(tested), source)
    np.testing.assert_array_equal(sorted(validated), source)


@pytest.mark.parametrize("task", panel.TASKS)
def test_fixed_split_and_order_independent_of_test_labels(monkeypatch, task):
    _install(monkeypatch, task)
    orig, meta = panel.load(task, 1)
    assert panel.load(task, 1)[1] == meta
    _install(monkeypatch, task, flip=1)
    after, changed = panel.load(task, 1)
    assert meta["data_hash"] != changed["data_hash"]
    for key in ("train_order_hash", "test_order_hash", "groups_hash", "split_hash"):
        assert meta[key] == changed[key]
    for i, a in enumerate(orig):
        np.testing.assert_array_equal(after[i], 1-a if i == 3 else a)


@pytest.mark.parametrize("old,new,reason", [
    (b"TRAIN,1,0,0", b"TRAIN,1,1,0", "split records"),
    (b"TRAIN,1,0,0", b"TRAIN,1,0,10", "fold/rowid"),
    (b"TRAIN,1,0,0", b"TRAIN,0,0,0", "fold/rowid"),
    (b"TRAIN,1,0,0", b"TRAIN,80,0,0", "fold/rowid"),
    (b"TRAIN,1,0,0", b"TEST,1,0,0", "TEST coverage"),
    (b"TEST,0,0,0", b"TRAIN,0,0,0", "TEST coverage"),
    (b"TEST,0,0,0", b"UNKNOWN,0,0,0", "split records"),
])
def test_official_jannis_split_integrity(monkeypatch, old, new, reason):
    _install(monkeypatch, "jannis")
    key = "jannis_splits"
    body = panel.ROOT[panel.SOURCES[key][0]]
    _put(monkeypatch, key, body.replace(old, new))
    with pytest.raises(ValueError, match=reason):
        panel.load("jannis", 0)


@pytest.mark.parametrize("old,new,reason", [
    (b',1,999\n', b',-0.0,1000\n', "Duplicate or overlapping"),
    (b',4,996\n', b',0,1000\n', "Duplicate or overlapping"),
    (b',1,999\n', b',inf,999\n', "Nonfinite"),
    (b',1,999\n', b',?,999\n', "Nonfinite"),
    (b'"burned"', b'"UNKNOWN"', "target code"),
    (b'306,"no burn"', b'309,"no burn"', "block labels"),
    (b'306,"no burn"', b'306,"burned"', "single-class"),
])
def test_bad_features_codes_and_duplicates(monkeypatch, old, new, reason):
    _install(monkeypatch, "fires")
    body = panel.ROOT[panel.SOURCES["fires"][0]]
    _put(monkeypatch, "fires", body.replace(old, new))
    with pytest.raises(ValueError, match=reason):
        panel.load("fires", 0)


@pytest.mark.parametrize("source", tuple(panel.SOURCES))
def test_both_data_and_split_files_are_pinned(monkeypatch, source):
    task = "jannis" if source == "jannis_splits" else source
    _install(monkeypatch, task)
    panel.ROOT[panel.SOURCES[source][0]] += b"\n"
    with pytest.raises(ValueError, match="SHA-256"):
        panel.load(task, 0)


@pytest.mark.parametrize("task,fold", [("other", 0), ("trees", 3), ("fires", -1),
                                        ("jannis", 10), ("trees", True), ("fires", 1.5)])
def test_unknown_task_or_fold_rejected_before_io(task, fold):
    with pytest.raises(ValueError, match="Unknown"):
        panel.load(task, fold)
