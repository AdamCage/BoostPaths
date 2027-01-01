"""Audit CARTE grouping and coding without fitting a classifier."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest

from research.carte258 import prepare as p


def test_failure_before_writing_bad_download_or_overwriting_input(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "RAW", tmp_path)
    monkeypatch.setattr(p, "urlopen", lambda *a, **k: BytesIO(b"corrupt"))
    with pytest.raises(ValueError, match="SHA-256"):
        p._raw("whisky", fetch=True)
    assert not list(tmp_path.iterdir())
    old = tmp_path / "whisky.parquet"
    old.write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA-256"):
        p._raw("whisky", fetch=True)
    assert old.read_bytes() == b"bad"


def test_transitive_identity_and_profile_closure():
    x = pd.DataFrame({"n": [2., 2.+1.e-10, 4., 5., 6., 7., 8.]}).astype(np.float32)
    key = pd.DataFrame({"entity": ["a", "b", "b", "b", "", "", "c"],
                        "city": ["1", "2", "2", "3", "4", "4", "5"]})
    street = pd.DataFrame({"address": ["z", None, "y", "y", "x", None, "w"]})
    g = p.components(x, [key, street])
    assert len(set(g[:4])) == 1 and len(set(g)) == 4
    assert g[4] != g[5] and g[5] != g[1]


def test_median_and_frequency_are_fitted_on_train_only():
    x = pd.DataFrame({"amount": [1., 5., np.nan, 3., 9., 7., np.nan, 900.],
                      "cat": ["b", "a", "b", "a", "c", "", "?", "x"]})
    tr = np.arange(6)
    z = p.transform(x, tr, ["cat"])
    np.testing.assert_array_equal(z[:, 1], [2, 1, 2, 1, 4, 3, 0, 0])
    assert z[2, 0] == z[6, 0] == 5.
    x.loc[6:, "amount"] = -100.
    x.loc[6:, "cat"] = "b"
    u = p.transform(x, tr, ["cat"])
    np.testing.assert_array_equal(u[tr], z[tr])
    assert np.all(u[6:, 1] == 2.)


def test_collisions_after_encoding_are_counted_without_removing_rows():
    x = np.array([[0.], [1.], [1. + 2.**-30], [1.], [-0.], [7.]])
    saved = x.copy()
    parts = np.array([0, 1]), np.array([2, 3]), np.array([4, 5])
    assert p.overlap(x, parts) == dict(train_valid=[1, 2], train_test=[1, 1], valid_test=[0, 0])
    np.testing.assert_array_equal(x, saved)


def test_inner_fifth_cannot_consist_of_one_large_group():
    g = np.r_[np.zeros(120, dtype=int), np.arange(1, 241)]
    y = np.arange(len(g)) % 2
    held = p.validation(g, y, np.random.default_rng(42))
    assert not held[:120].any() and len(set(g[held])) >= 2
    assert set(y[held]) == {0, 1} and not set(g[held]).intersection(g[~held])


def test_report_coverage():
    doc = json.loads(p.SOURCES.read_bytes())
    assert doc["seed"] == 258011 and doc["revision"] == p.REVISION
    assert tuple(doc["meta"]) == tuple(p.TABLES) == (
        "michelin", "roger_ebert", "us_accidents_severity", "whisky", "zomato")
    assert sum(v["n"] for v in doc["sources"].values()) == 94428
    for t, folds in doc["meta"].items():
        src = doc["sources"][t]
        assert len(folds) == 3 and sum(r["n"][2] for r in folds) == src["n"]
        assert sum(r["positive"][2] for r in folds) == src["positive"]
        for r in folds:
            assert 2 <= r["width"] <= 10 and src["target"] not in r["fields"]
            assert sum(r["n"]) == src["n"] and sum(r["groups"]) == src["groups"]
            assert min(r["groups"]) >= 2 and r["groups_x"] == list(range(r["width"]))
            assert [r["fields"][i] for i in r["cats"]] == src["categorical"]
            assert not set(r["fields"]).intersection(src["excluded"])


@pytest.mark.skipif(not p.ARRAYS.is_dir(), reason="Run python -m research.carte258.prepare --fetch")
def test_full_snapshot_and_independent_role_encoding():
    pytest.importorskip("pyarrow")
    doc = json.loads(p.SOURCES.read_bytes())
    for i, t in enumerate(p.TABLES):
        x, y, g, src = p._source(t)
        outer = p.stratify(g, y, 3, np.random.default_rng([258011, i, 0]))
        for j, r in enumerate(doc["meta"][t]):
            rng = np.random.default_rng([258011, i, 1+j])
            pool = np.flatnonzero(outer != j)
            held = p.validation(g[pool], y[pool], rng)
            roles = [rng.permutation(u) for u in
                     (pool[~held], pool[held], np.flatnonzero(outer == j))]
            assert all(not set(g[a]).intersection(g[b]) for a, b in
                       ((roles[0], roles[1]), (roles[0], roles[2]), (roles[1], roles[2])))
            assert len(np.unique(np.concatenate(roles))) == len(y) == sum(map(len, roles))
            design = np.empty(x.shape)
            for col, field in enumerate(x):
                values = x[field].to_numpy()
                train = values[roles[0]]
                if field in src["categorical"]:
                    counts = Counter(train)
                    vocab = sorted(counts, key=lambda a: (-counts[a], a))
                    lookup = {name: rank+1 for rank, name in enumerate(vocab)}
                    design[:, col] = [lookup.get(v, 0) for v in values]
                else:
                    med = np.median(train[np.isfinite(train)])
                    design[:, col] = np.where(np.isnan(values), med, values)
            for z, rows in enumerate(roles):
                blob = (p.ARRAYS / f"{t}-{j}-{z}.npz").read_bytes()
                assert sha256(blob).hexdigest() == r["sha256"][z]
                assert sha256(rows.astype("<i8").tobytes()).hexdigest() == r["row_hash"][z]
                with np.load(BytesIO(blob), allow_pickle=False) as arrays:
                    u, v = arrays["x"], arrays["y"]
                assert u.flags.c_contiguous and v.flags.c_contiguous
                assert u.dtype == np.float64 and v.dtype == np.int64
                np.testing.assert_array_equal(u, design[rows])
                np.testing.assert_array_equal(v, y[rows])
            assert r["overlap32"] == p.overlap(design, roles)
