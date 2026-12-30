"""Independent fold, preprocessing and digest checks for the standard 169 tasks."""

from hashlib import sha256
import os
import re

import numpy as np
import pandas as pd
import pytest

from research.suite169 import standard as s


# n_outer_train (after exclusions), n_test, width, original retained fields, output SHA-256
EXPECTED = {
    "electricity": (40780, 4532, 13, 7, "2049ff684d76dacc534ae14259a14a5ca9603d58ce0ead665026df693803d47b"),
    "cpu_act": (7372, 820, 21, 21, "cd3e3f4837c6a3d2c0de52d91af2380b6a3cb254d0e01fc231ef1a08ea144513"),
    "wind": (5916, 658, 14, 14, "f25d1beb5c8d7203f746fd19d1913ae5a77ed6c46aafff339e4a4969f97e59e6"),
    "numerai": (86688, 9632, 21, 21, "d093b086ad78e2bffc8f0cfb1186b72d837c246c95544760caeb726864426f61"),
    "runwalk": (79729, 8859, 6, 6, "a7a91fa64506a81c3138c582b2964d4d6cdf4311eacffa871853c73ce3a435ba"),
    "shipping": (7332, 3667, 15, 7, "b650eec882d3f3d99336537f3824769a7c91624e3289361b6d189707c795a486"),
    "2dplanes": (33104, 4077, 10, 10, "1bf07e8792919f5eed4fd8fd80b58b144a54bf35cbc5c4814bfada7e406edfb3"),
    "ailerons": (12375, 1375, 40, 40, "3f773f17538534c74d38eea4a7f5e03e3365b0e2cf7e93df822be2c7de9c12d6"),
    "puma32h": (7372, 820, 32, 32, "adb37d7a6fceefddaba8c3d0655fbcf6ebef0a0373fd18bfb57877ea849fab8d"),
    "kin8nm": (7372, 820, 8, 8, "133348f720700486164482d0f10d406e57778fc4e355d75f6a3ab800b0941e1f"),
    "bank32nh": (7372, 820, 32, 32, "842412a8798e4305aeea5ed89826231e90ce699ab4599aec165910704abd7ec1"),
}


def test_registry_and_invalid_inputs(tmp_path, monkeypatch):
    assert s.TASKS == s.REAL + s.SIM == tuple(EXPECTED) == tuple(s.SOURCES)
    assert len(set(s.TASKS)) == 11 and len(s.SIM) == 5
    with pytest.raises(KeyError):
        s.load("not-an-OpenML-task")
    monkeypatch.setattr(s, "CACHE", tmp_path)
    for kind in ("data", "split"):
        (tmp_path / f"219_{kind}.arff").write_bytes(b"edited")
        with pytest.raises(ValueError, match="SHA-256"):
            s._get(s.SOURCES["electricity"], kind)


def test_one_hot_fits_training_rows_only():
    frame = pd.DataFrame({"n": [2, 1, 0, 3], "class": ["z", "x", "a", "y"]})
    x, groups = s._encode(frame, {"class"}, [0, 2])
    np.testing.assert_array_equal(x, [[2, 0, 1], [1, 0, 0], [0, 1, 0], [3, 0, 0]])
    np.testing.assert_array_equal(groups, [0, 1, 1])


def test_exclude_outer_train_matches_and_preserve_inner_groups():
    frame = pd.DataFrame({"a": np.repeat(np.arange(6), 2), "b": 10.0})
    keep, tr, val = s._partition(frame, np.arange(len(frame)) == 10)
    np.testing.assert_array_equal(np.flatnonzero(keep), np.arange(10))
    assert len(val) == 2 and val[0] // 2 == val[1] // 2
    np.testing.assert_array_equal(np.sort(np.r_[tr, val]), np.arange(10))


def test_bad_rowids_rejected():
    rows = (b"@attribute type {TRAIN,TEST}\n@attribute rowid numeric\n"
            b"@attribute repeat numeric\n@attribute fold numeric\n@data\nTRAIN,0,0,0\n")
    for line in (b"TEST,0,0,0", b"TEST,1,1,0", b"TEST,1,0,1"):
        with pytest.raises(ValueError, match="Invalid OpenML"):
            s._official_test(rows + line, 2)


@pytest.mark.parametrize("name", s.TASKS)
def test_frozen_inputs_and_official_test_rows(name):
    source = s.SOURCES[name]
    if os.getenv("BOOSTPATHS_169_AUDIT") != "1" and not all(
        (s.CACHE / f"{source.task}_{kind}.arff").is_file() for kind in ("data", "split")
    ):
        pytest.skip("Set BOOSTPATHS_169_AUDIT=1 to fetch and verify the standard tasks")
    arrays = s.load(name)
    x, y, test, yt, tr, val, groups = arrays
    n, m, p, k, digest = EXPECTED[name]
    assert sha256(b"".join(v.astype(v.dtype.newbyteorder("<")).tobytes()
                           for v in arrays)).hexdigest() == digest
    assert x.shape == (n, p) and test.shape == (m, p)
    assert all(v.dtype == np.float64 and np.isfinite(v).all() for v in (x, test))
    assert all(v.dtype == np.int64 and v.ndim == 1 for v in (y, yt, tr, val, groups))
    assert all(np.unique(v).tolist() == [0, 1] for v in (y[tr], y[val], yt))
    assert np.all(np.diff(tr) > 0) and np.all(np.diff(val) > 0)
    assert 0.199 < len(val) / len(x) < 0.201
    np.testing.assert_array_equal(np.sort(np.r_[tr, val]), np.arange(n))
    np.testing.assert_array_equal(np.unique(groups), np.arange(k))
    seen = set()
    for part in (x[tr], x[val], test):
        current = {row.tobytes() for row in part + 0.0}
        assert seen.isdisjoint(current)
        seen.update(current)

    # Read all split rows independently, including blocks after the first.
    split_file = (s.CACHE / f"{source.task}_split.arff").read_bytes()
    ids = sorted(map(int, re.findall(rb"(?m)^TEST,(\d+),0,0\r?$", split_file)))
    assert len(ids) == len(set(ids)) == m
    data_file = (s.CACHE / f"{source.task}_data.arff").read_bytes()
    lines = re.split(rb"(?im)^@data\s*\n", data_file, maxsplit=1)[1].splitlines()
    labels = [line.rsplit(b",", 1)[1].strip() == source.positive.encode() for line in lines]
    np.testing.assert_array_equal(yt, np.asarray(labels)[ids])
    assert source.rows == len(lines) == n + m + (3587 if name == "2dplanes" else 0)
    if name == "electricity":
        assert "nswprice" not in s._read(name)[0]
    elif name == "shipping":
        assert not {"Gender", "Customer_care_calls", "Customer_rating"}.intersection(s._read(name)[0])
