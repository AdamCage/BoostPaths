"""Verify the frozen row assignment, chronology, groups and cached roles for 263."""
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
import pytest

from research.external263 import data


_TEMPORAL = {"ttc": (182, 274, 366), "shelter": (182, 274, 366), "gas": (6, 8, 10)}
_UNITS = {"circor": 872, "icu": 4000, "mice": 72, "musk": 102, "parkinson": 252, "trans": 304}


def test_frozen_sources_and_rows():
    registry = json.loads(data.REGISTRY.read_bytes())
    design = json.loads(data.SOURCES.read_bytes())
    assert design["seed"] == data.SEED == 263011
    assert sha256(data.REGISTRY.read_bytes()).hexdigest() == design["registry_sha256"] == data.REGISTRY_SHA
    assert sum(len(s["files"]) for s in registry.values()) == 10
    assert set(design["meta"]) == set(registry) == set(_TEMPORAL) | set(_UNITS)
    digest = sha256()
    for task, folds in sorted(design["meta"].items()):
        raw = registry[task]
        digest.update(task.encode("ascii"))
        assert len(folds) == (1 if task in _TEMPORAL else 3)
        if task in _UNITS:
            assert sum(i["units"][2] for i in folds) == _UNITS[task]
            assert sum(i["positive"][2] for i in folds) == raw["events"]
            assert sum(i["n"][2] for i in folds) == raw["n"]
        for info in folds:
            assert sum(info["n"]) == raw["n"] and sum(info["positive"]) == raw["events"]
            assert info["groups_x"] == list(range(info["width"]))
            assert info["width"] == len(set(info["fields"])) == raw["p"] + int(task in ("ttc", "shelter"))
            assert len(info["levels"]) == len(set(info["cats"]))
            assert set(info["cats"]) <= set(info["groups_x"])
            assert info["overlap32"] == {p: [0, 0] for p in ("train_valid", "train_test", "valid_test")}
            for h in info["row_hash"]:
                digest.update(bytes.fromhex(h))
    # Independently calculated from ordered row indices in the pre-run audit.
    assert digest.hexdigest() == "09ca4b7e8aef5d81bd96af2b20895c070ec6c9bb3ba1333008013f337c7a207a"


def test_authenticate_before_caching_download(tmp_path, monkeypatch):
    b = b"fixture"
    item = dict(local="sample", size=len(b), sha256=sha256(b).hexdigest(), url="https://example.invalid/")
    registry = tmp_path / "registry.json"
    registry.write_bytes(data.encode({"synthetic": {"files": [item]}}))
    monkeypatch.setattr(data, "REGISTRY", registry)
    monkeypatch.setattr(data, "REGISTRY_SHA", sha256(registry.read_bytes()).hexdigest())
    monkeypatch.setattr(data, "RAW", tmp_path)
    monkeypatch.setattr(data, "urlopen", lambda *args, **kw: BytesIO(b"changed"))
    with pytest.raises(ValueError, match="SHA-256"):
        data._inventory(True)
    assert not (tmp_path / "sample").exists()
    monkeypatch.setattr(data, "urlopen", lambda *args, **kw: BytesIO(b))
    data._inventory(True)
    assert (tmp_path / "sample").read_bytes() == b
    with pytest.raises(ValueError, match="offline"):
        data.prepare(check=True, fetch=True)


def test_role_authenticates_units_and_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "ARRAYS", tmp_path)
    path = tmp_path / "example-0-0.npz"
    x = np.arange(6, dtype=np.float64).reshape(3, 2)
    y = np.array([0, 1, 0], np.int64)
    g = np.array([1, 2, 1], np.int64)
    u = np.arange(3, dtype=np.int64)
    np.savez(path, x=x, y=y, g=g, u=u)
    info = dict(sha256=[sha256(path.read_bytes()).hexdigest()], groups=[2], width=2,
                n=[3], positive=[1], units=[3])
    for a, b in zip(data.part("example", 0, 0, info), (x, y, g, u), strict=True):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="counts"):
        data.part("example", 0, 0, dict(info, units=[2]))
    np.savez(path, x=x, y=y, g=g, u=u[::-1])
    with pytest.raises(ValueError, match="SHA-256"):
        data.part("example", 0, 0, info)
    with pytest.raises(ValueError, match="fold and role"):
        data.part("example", 0, -1, info)


@pytest.mark.skipif(not data.ARRAYS.is_dir(), reason="Run python -B -m research.external263.data")
def test_saved_roles_groups_calendar_and_train_ranks():
    for task, folds in json.loads(data.SOURCES.read_bytes())["meta"].items():
        for j, info in enumerate(folds):
            roles = [data.part(task, j, z, info) for z in range(3)]
            for col, field in ((2, "groups"), (3, "units")):
                assert len(np.unique(np.concatenate([r[col] for r in roles]))) == sum(info[field])
            train = roles[0][0]
            for k, levels in zip(info["cats"], info["levels"], strict=True):
                values, counts = np.unique(train[:, k], return_counts=True)
                np.testing.assert_array_equal(values, np.arange(1, levels + 1))
                assert (np.diff(counts) <= 0).all()
                for x, *_ in roles:
                    assert ((x[:, k] >= 0) & (x[:, k] <= levels)).all()
            if task in _TEMPORAL:
                start = 1
                for (x, _, g, u), end in zip(roles, _TEMPORAL[task], strict=True):
                    np.testing.assert_array_equal(np.unique(u), np.arange(start, end + 1))
                    if task == "gas":
                        assert len(np.unique(g)) == len(x)
                    else:
                        np.testing.assert_array_equal(x[:, info["fields"].index("day_of_year")], u)
                    start = end + 1
