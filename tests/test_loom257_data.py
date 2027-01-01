"""Role isolation and an independent membership audit for TabArena repeat 3."""
from hashlib import sha256
import json
from unittest.mock import patch

import numpy as np
import pytest

from research.energy255 import native
from research.offset256 import data as previous
from research.loom257 import data


def _splits():
    rows = [f"{'TEST' if (i + r) % 3 == j else 'TRAIN'},{i},{r},{j}"
            for r in range(5) for j in range(3) for i in range(6)]
    return ("@data\r\n" + "\r\n".join(rows)).encode()


def test_fourth_repeat_and_separate_store():
    np.testing.assert_array_equal(data._fourth(_splits(), 6), [0, 1, 2, 0, 1, 2])
    assert previous.SEED == 256011 and previous.BASE != data.BASE
    assert data._roles.SEED == 257011 and data._roles.BASE == data.BASE


@pytest.mark.parametrize("old,new", [
    (b"TRAIN,1,3,0", b"TRAIN,1,1,0"),
    (b"TRAIN,1,3,0", b"TRAIN,0,3,0"),
    (b"TRAIN,1,3,0", b"TEST,1,3,0"),
    (b"TEST,0,3,0", b"TRAIN,0,3,0"),
])
def test_inconsistent_repeat_is_rejected(old, new):
    with pytest.raises(ValueError):
        data._fourth(_splits().replace(old, new), 6)


@pytest.mark.skipif(not data.META.exists(), reason="Run python -m research.loom257.data --fetch")
def test_full_snapshot():
    assert sha256(data.META.read_bytes()).hexdigest() == data.META_SHA
    with patch.object(np, "save", side_effect=AssertionError), patch.object(
            data, "save", side_effect=AssertionError):
        meta = data.materialize(check=True)
    assert len(meta) == 18 and meta == json.loads(data.META.read_bytes())
    for t, folds in meta.items():
        s = data.arena.SOURCES[t]
        assert len(folds) == 3 and sum(a["n"][2] for a in folds) == s.n
        assert all(a["cats"] == native.categorical(s) for a in folds)
        path = data.arena.CACHE / f"{s.task}_split.arff"
        official = np.full(s.n, -1)
        # Select by the repeat field, independently of the block position.
        with path.open("rb") as f:
            for line in f:
                if line.strip().lower() == b"@data":
                    break
            for line in f:
                kind, row, repeat, fold = line.strip().split(b",")
                if repeat == b"4":
                    break
                if repeat == b"3" and kind == b"TEST":
                    assert official[int(row)] == -1
                    official[int(row)] = int(fold)
        np.testing.assert_array_equal(data._fourth(path.read_bytes(), s.n), official)
    altered = dict(meta["amazon"][0], groups=["0"*64]*3)
    with pytest.raises(ValueError, match="Changed input cache"):
        data.part("amazon", 0, 0, altered)
