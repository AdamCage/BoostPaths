"""Replay and leakage checks for the two UCI archives. No network or fitting."""
from datetime import date
import gzip
from hashlib import sha256
from io import BytesIO
import json
import os
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from research.angle245 import data


AUDIT = pytest.mark.skipif(os.environ.get("BOOSTPATHS_245_AUDIT") != "1",
                           reason="Requires the two local UCI archives")


@pytest.mark.parametrize("task,seed", [("nino", 245011.), ("video", 245012),
                                       ("nino", True), ("other", 245011)])
def test_wrong_request_is_rejected_before_io(task, seed):
    with pytest.raises(ValueError, match="Unknown"):
        data.load(task, seed)


def test_integrity_guard(monkeypatch):
    class Source:
        def open(self, mode):
            assert mode == "rb"
            return BytesIO(b"contents")

        def exists(self):
            return True

        def __truediv__(self, _name):
            return self

    monkeypatch.setattr(data, "CACHE", Source())
    monkeypatch.setattr(data, "urlopen", lambda *a, **k: pytest.fail("unexpected network call"))
    with pytest.raises(ValueError, match="SHA-256"):
        data.fetch("video")
    with pytest.raises(ValueError, match="SHA-256"):
        data.load("nino", 245011)


def test_exact_date_boundaries():
    d = ["1994-11-30", "1994-12-01", "1994-12-31", "1995-01-01",
         "1996-11-30", "1996-12-01", "1996-12-31", "1997-01-01", "1998-06-23"]
    assert data._era(d).tolist() == [0, -1, -1, 1, 1, -1, -1, 2, 2]
    with pytest.raises(ValueError, match="date"):
        data._era(["NaT"])


def test_transitive_closure_and_isolated_ids():
    ids = ["A", "B", "B", "C", "D", "E", "D"]
    profiles = np.array([3, 3, 8, 8, 9, 4, 5])
    expected = np.array([0, 0, 0, 0, 1, 2, 1])
    for ix in [np.arange(7), np.array([4, 1, 2, 0, 3, 6, 5])]:
        blocks = data._components(np.array(ids)[ix], profiles[ix])
        assert np.array_equal(blocks[:, None] == blocks, expected[ix, None] == expected[ix])
    with pytest.raises(ValueError, match="ID"):
        data._components(np.array(["A", None]), np.arange(2))


def test_exact_profiles_and_invalid_inputs(monkeypatch):
    x = np.array([[0., 4.], [-0., 4.], [1., 5.]])
    h = data._profiles(x)
    assert h[0] == h[1] and h[1] != h[2]
    with pytest.raises(ValueError, match="Nonfinite"):
        data._profiles(np.array([[np.inf]]))
    monkeypatch.setattr(pd.util, "hash_pandas_object", lambda *a, **k: pd.Series([1, 1, 1]))
    with pytest.raises(ValueError, match="collision"):
        data._profiles(x)


def test_nested_group_split():
    blocks = np.repeat(np.arange(25), np.arange(1, 26))
    parts = data._group_parts(blocks, 245011)
    assert [len(np.unique(blocks[parts == k])) for k in range(3)] == [16, 4, 5]
    assert np.array_equal(parts, data._group_parts(blocks, 245011))
    data._assert_disjoint(blocks, parts)
    parts[-1] = (parts[-1]+1) % 3
    with pytest.raises(ValueError, match="Overlapping"):
        data._assert_disjoint(blocks, parts)
    with pytest.raises(ValueError, match="Too few"):
        data._held(np.zeros(3), 245011)


@AUDIT
def test_complete_metadata_and_order():
    summaries = []
    for task in ("nino", "video"):
        arrays, meta = data.load(task, 245011)
        summaries.append(meta)
        x, y, test, yt, tr, va, groups = arrays
        assert all(a.flags.c_contiguous for a in arrays)
        assert x.dtype == test.dtype == np.float64 and x.shape[1] == test.shape[1]
        assert all(a.ndim == 1 and a.dtype == np.int64 for a in (y, yt, tr, va, groups))
        assert np.array_equal(groups, np.arange(x.shape[1]))
        assert np.isfinite(x).all() and np.isfinite(test).all()
        assert all(set(np.unique(u)) == {0, 1} for u in (y[tr], y[va], yt))
        assert np.all(np.diff(tr) > 0) and np.all(np.diff(va) > 0)
        assert np.array_equal(np.sort(np.r_[tr, va]), np.arange(len(y)))
        assert meta["data_hash"] == data.digest(x, y, test, yt)
        assert meta["test_order_hash"] == data.digest(np.random.default_rng(245000).permutation(len(yt)))
        # Count distinct rows without using the loader's hash algorithm.
        sizes = [len(pd.DataFrame(u).drop_duplicates()) for u in (x[tr], x[va], test)]
        assert sum(sizes) == len(pd.DataFrame(np.vstack([x, test])).drop_duplicates())
    encoded = json.dumps(summaries, sort_keys=True, separators=(",", ":")).encode()
    assert sha256(encoded).hexdigest() == "70a4c324fa7283d37035e1f24958e618b1fbd217346fa63d0c67036f6b4c8f3e"


@AUDIT
def test_nino_sign_and_gap_against_original_ascii():
    (x, y, test, yt, tr, va, _), _ = data.load("nino", 245011)
    observed = {}
    for part, (rows, labels) in enumerate(((x[tr], y[tr]), (x[va], y[va]), (test, yt))):
        for row, label in zip(rows, labels, strict=True):
            key = tuple(row[:4])
            assert key not in observed
            observed[key] = (part, label)
    hits = 0
    with ZipFile(data.CACHE / "nino.zip") as archive, archive.open("tao-all2.dat.gz") as stream:
        with gzip.GzipFile(fileobj=stream) as raw:
            for line in raw:
                _, yy, month, day, _, lat, lng, zon, *_ = line.split()
                when = date(1900+int(yy), int(month), int(day))
                if zon == b"." or (when.month == 12 and when.year in (1994, 1996)):
                    continue
                key = (when.year, when.timetuple().tm_yday, float(lat), float(lng) % 360.)
                part = 0 if when.year <= 1994 else 1 if when.year <= 1996 else 2
                assert observed.pop(key) == (part, int(float(zon) > 0))
                hits += 1
    assert hits == 149451 and not observed


@AUDIT
def test_video_representations_and_group_membership():
    (x, y, test, yt, tr, va, _), _ = data.load("video", 245011)
    assert len(x) + len(test) == 131780 and len(data.VIDEO) == 7
    assert "id" not in data.VIDEO and "category" not in data.VIDEO
    rows = np.vstack([x, test])
    assert np.all(rows > 0) and np.all(rows[:, 2] <= rows[:, 1])
    # Join the delivered profiles to the original metadata independently.
    train_part = np.zeros(len(x), dtype=int)
    train_part[va] = 1
    lookup = pd.DataFrame(rows, columns=data.VIDEO)
    lookup["part"] = np.r_[train_part, np.full(len(test), 2)]
    lookup["label"] = np.r_[y, yt]
    with ZipFile(data.CACHE / "video.zip") as archive, archive.open("youtube_videos.tsv") as src:
        raw = pd.read_csv(src, sep="\t", usecols=range(10), keep_default_na=False)
    raw = raw.loc[(raw[list(data.VIDEO)] > 0).all(axis=1)
                  & (raw["bitrate(video)"] <= raw.bitrate) & raw.codec.ne("none")]
    raw = raw.drop_duplicates(["id", *data.VIDEO]).astype({k: float for k in data.VIDEO})
    raw["label"] = raw.category.eq("Music").astype(int)
    cols = list(data.VIDEO)
    mapping = lookup.drop(columns="label").drop_duplicates()
    joined = raw.merge(mapping, on=cols, how="left", validate="many_to_one")
    assert len(joined) == len(rows) and joined.part.notna().all()
    assert joined.groupby("id").part.nunique().eq(1).all()
    assert joined.groupby("part").id.nunique().tolist() == [16003, 4183, 5220]
    pd.testing.assert_series_equal(lookup.groupby(cols+["label", "part"]).size(),
                                   joined.groupby(cols+["label", "part"]).size())
