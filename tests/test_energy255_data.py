"""Verify repeat selection, role isolation and the full pinned design for 255."""
from hashlib import sha256
import json
from unittest.mock import patch

import numpy as np
import pytest

from research.energy255 import data


def _splits():
    rows = [f"{'TEST' if (i + r) % 3 == j else 'TRAIN'},{i},{r},{j}"
            for r in range(3) for j in range(3) for i in range(6)]
    return ("@data\r\n" + "\r\n".join(rows)).encode()


def test_second_repeat_with_header_newline():
    np.testing.assert_array_equal(data._repeat(_splits(), 6), [1, 2, 0, 1, 2, 0])


@pytest.mark.parametrize("old,new", [
    (b"TRAIN,0,1,0", b"TRAIN,0,0,0"),
    (b"TRAIN,0,1,0", b"TRAIN,1,1,0"),
    (b"TRAIN,0,1,0", b"TEST,0,1,0"),
    (b"TEST,2,1,0", b"TRAIN,2,1,0"),
])
def test_bad_repeat_is_rejected(old, new):
    with pytest.raises(ValueError):
        data._repeat(_splits().replace(old, new), 6)


def test_part_is_role_local_and_rejects_tampering(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "BASE", tmp_path)
    x, y = np.arange(12.0).reshape(4, 3), np.array([0, 0, 1, 1])
    for v, a in (("x", x), ("y", y)):
        np.save(tmp_path / f"amazon-0-0-{v}.npy", a)
    info = dict(groups=[data.digest(x, y)], n=[4], positive=[2], width=3)
    a, b = data.part("amazon", 0, 0, info)
    np.testing.assert_array_equal(a, x)
    np.testing.assert_array_equal(b, y)
    np.save(tmp_path / "amazon-0-0-y.npy", 1-y)
    with pytest.raises(ValueError, match="Changed input"):
        data.part("amazon", 0, 0, info)
    for key in [("unknown", 0, 0), ("amazon", True, 0), ("amazon", 0, -1)]:
        with pytest.raises(ValueError, match="Unknown"):
            data.part(*key, info)


@pytest.mark.skipif(not data.META.exists(), reason="Run python -m research.energy255.data --fetch")
def test_full_repeat_and_cache_read_only():
    expected = "265001b5ab85e53afa202a718db1383eadb69c6a5869c4011063c53324c1729e"
    assert sha256(data.META.read_bytes()).hexdigest() == expected
    with patch.object(np, "save", side_effect=AssertionError), patch.object(
            data, "save", side_effect=AssertionError):
        meta = data.materialize(check=True)
    assert len(meta) == 18 and meta == json.loads(data.META.read_bytes())
    assert [a["width"] for a in meta["campaign"]] == [36, 35, 35]
    for t, folds in meta.items():
        s = data.arena.SOURCES[t]
        assert len(folds) == 3 and sum(a["n"][2] for a in folds) == s.n
        # Independently identify test IDs by the repeat field instead of a byte/row offset.
        official = np.full(s.n, -1)
        with (data.arena.CACHE / f"{s.task}_split.arff").open("rb") as f:
            for line in f:
                if line.strip().lower() == b"@data":
                    break
            for line in f:
                kind, row, repeat, fold = line.strip().split(b",")
                if repeat == b"2":
                    break
                if kind == b"TEST" and repeat == b"1":
                    assert official[int(row)] == -1
                    official[int(row)] = int(fold)
        blob = (data.arena.CACHE / f"{s.task}_split.arff").read_bytes()
        np.testing.assert_array_equal(data._repeat(blob, s.n), official)
