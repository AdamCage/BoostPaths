"""Role provenance, isolation and grouping for experiment 259."""
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
import pytest

from research.relay259 import data


def _meta():
    return json.loads(data.SOURCES.read_bytes())["meta"]


def test_parent_roles_and_coverage():
    meta = _meta()
    arena = json.loads((data.ROOT / "results/257/protocol.json").read_bytes())["meta"]
    carte = json.loads((data.ROOT / "results/258/sources.json").read_bytes())["meta"]
    assert len(arena) == 18 and len(carte) == 5 and len(meta) == 23
    assert set(meta) == set(arena) | set(carte)
    assert sum(i["n"][2] for folds in meta.values() for i in folds) == 331189
    for t, folds in meta.items():
        assert len(folds) == 3
        for j, info in enumerate(folds):
            parent = (arena if t in arena else carte)[t][j]
            assert info["panel"] == ("arena" if t in arena else "carte")
            assert all(info[k] == parent[k] for k in ("n", "positive", "cats"))
            assert info["width"] == len(set(parent["groups_x"])) == len(set(info["fields"]))
            assert info["groups_x"] == list(range(info["width"]))
            assert info["overlap32"]["train_valid"] == info["overlap32"]["train_test"] == [0, 0]
            if t in arena:
                assert info["overlap32"]["valid_test"] == [0, 0]
            else:
                assert all(info[k] == parent[k] for k in ("row_hash", "groups", "overlap32", "fields"))


def test_part_reads_only_requested_role_and_authenticates_groups(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "ARRAYS", tmp_path)
    x = np.arange(6, dtype=np.float64).reshape(3, 2)
    y = np.array([0, 1, 0], np.int64)
    g = np.array([1, 2, 1], np.int64)
    path = tmp_path / "example-2-0.npz"
    np.savez(path, x=x, y=y, g=g)
    info = dict(sha256=[sha256(path.read_bytes()).hexdigest()], groups=[2], width=2,
                n=[3], positive=[1])
    for a, b in zip(data.part("example", 2, 0, info), (x, y, g), strict=True):
        np.testing.assert_array_equal(a, b)
    np.savez(path, x=x, y=y, g=g+1)
    with pytest.raises(ValueError, match="SHA-256"):
        data.part("example", 2, 0, info)
    with pytest.raises(ValueError, match="fold and role"):
        data.part("example", 2, -1, info)


def test_rejects_split_entities_and_float32_twins():
    x = np.array([[1.], [1.+2.**-30], [2.], [3.]])
    parts = [np.array([0, 1]), np.array([2]), np.array([3])]
    with pytest.raises(ValueError, match="Shared group"):
        data._audit(x, np.array([0, 0, 0, 1]), parts, "carte")
    with pytest.raises(ValueError, match="Split training profile"):
        data._audit(x, np.arange(4), parts, "arena")
    data._audit(x, np.array([0, 0, 1, 2]), parts, "carte")
    x[3] = 2.
    with pytest.raises(ValueError, match="Shared encoded profile"):
        data._audit(x, np.array([0, 0, 1, 2]), parts, "arena")
    _, overlaps = data._audit(x, np.array([0, 0, 1, 2]), parts, "carte")
    assert overlaps["valid_test"] == [1, 1]


@pytest.mark.skipif(not data.ARRAYS.is_dir(), reason="Run python -m research.relay259.data")
def test_258_inputs_are_identical_without_group_column():
    old = json.loads((data.ROOT / "results/258/sources.json").read_bytes())["meta"]
    new = _meta()
    for t, folds in old.items():
        for j, info in enumerate(folds):
            for z, checksum in enumerate(info["sha256"]):
                x, y, _ = data.part(t, j, z, new[t][j])
                stream = BytesIO()
                np.savez(stream, x=x, y=y)
                assert sha256(stream.getvalue()).hexdigest() == checksum


@pytest.mark.skipif(not data.ARRAYS.is_dir(), reason="Run python -m research.relay259.data")
def test_saved_groups_and_training_ranks():
    for t, folds in _meta().items():
        for j, info in enumerate(folds):
            roles = [data.part(t, j, z, info) for z in range(3)]
            assert len(np.unique(np.concatenate([g for _, _, g in roles]))) == sum(info["groups"])
            x, _, g = roles[0]
            _, first, ids = np.unique(x.astype(np.float32), axis=0, return_index=True, return_inverse=True)
            np.testing.assert_array_equal(g[first[ids]], g)
            for k, levels in zip(info["cats"], info["levels"], strict=True):
                values, counts = np.unique(x[:, k], return_counts=True)
                np.testing.assert_array_equal(values, np.arange(1, levels+1))
                assert (np.diff(counts) <= 0).all()
                assert all((u[:, k] >= 0).all() and (u[:, k] <= levels).all() for u, _, _ in roles)
