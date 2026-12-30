"""Paired loss checks on artificial values. Real source alignment is opt-in."""
import csv
from io import StringIO
from math import fsum, sqrt
import os

import numpy as np
import pytest
from scipy.stats import t as student

from research.angle245 import paired


def _read(blob):
    assert isinstance(blob, bytes) and blob.endswith(b"\n") and b"\r" not in blob
    return list(csv.DictReader(StringIO(blob.decode())))


def _artificial(n, v):
    def vector(size, j):
        return .25 + ((np.arange(size)*7 + j*13) % 31)/64
    return {(t, m): vector(size, j) for t, size in (("nino", n), ("video", v))
            for j, m in enumerate(paired.decisions.MODELS)}


def _direct(x, ids):
    """Recompute every deletion on the raw rows for small examples."""
    groups = [x[ids == k] for k in sorted(set(ids))]
    n, j = len(x), len(groups)
    d = fsum(x)/n
    se = sqrt(j/(j-1)*fsum((fsum(g)-d*len(g))**2 for g in groups))/n
    loo = [fsum(x[ids != k])/sum(ids != k) for k in sorted(set(ids))]
    wins = sum(fsum(g)/len(g) < -1e-12 for g in groups)
    losses = sum(fsum(g)/len(g) > 1e-12 for g in groups)
    half, adj = (student.isf(.05/(2*tests), j-1)*se for tests in (1, 18))
    return dict(n=n, clusters=j, delta=d, se=se, low=d-half, high=d+half,
                adjlow=d-adj, adjhigh=d+adj, loo_low=min(loo), loo_high=max(loo),
                wins=wins, ties=j-wins-losses, losses=losses)


def test_unequal_cluster_sizes_keep_the_row_mean_and_delete_whole_clusters():
    ids = np.array([3, 0, 1, 1, 2, 1, 3, 1, 1, 1])
    diff = np.array([0., .3, -.25, -.25, .6, -.25, 0., -.25, -.25, -.25])
    row = paired._contrast("video", "component", "jump", diff, ids)
    assert row["delta"] < 0 and row["loo_high"] > 0
    assert row["wins"] == 1 and row["ties"] == 1 and row["losses"] == 2
    for k, v in _direct(diff, ids).items():
        assert row[k] == pytest.approx(v, abs=1.e-10, rel=1.e-10)
    order = np.arange(len(ids))[::-1]
    moved = paired._contrast("video", "component", "jump", diff[order], ids[order])
    assert moved["se"] == pytest.approx(row["se"], abs=1e-15)


def test_zero_variance_and_tolerance_for_cluster_votes():
    ids = np.repeat(np.arange(4), [2, 1, 3, 1])
    row = paired._contrast("nino", "month", "flat", np.full(len(ids), .1), ids)
    assert row["se"] == 0 and row["low"] == row["adjhigh"] == row["loo_low"] == .1
    diff = np.array([1.e-12, -1.e-12, 1.01e-12, -1.01e-12])
    row = paired._contrast("nino", "month", "flat", diff, np.arange(4))
    assert (row["wins"], row["ties"], row["losses"]) == (1, 2, 1)


@pytest.mark.parametrize("ids", [[0, 0, 0], [1, 2, 2], [-1, 0, 1], [0, 1, 4], [0, 1]])
def test_invalid_blocks(ids):
    with pytest.raises(ValueError):
        paired._contrast("nino", "month", "flat", np.zeros(3), np.array(ids))


def test_calendar_boundaries_across_sites_years_and_incomplete_last_quarter():
    test = np.array([[1997, 1, -3], [1997, 31, 5], [1997, 32, -3], [1997, 90, 8],
                     [1997, 91, 4], [1997, 365, 4], [1998, 1, 4], [1998, 174, 4]])
    months = paired._months(test)
    np.testing.assert_array_equal(months, [0, 0, 1, 2, 3, 11, 12, 17])
    np.testing.assert_array_equal(months//3, [0, 0, 0, 0, 1, 3, 4, 5])
    for bad in ([1997, 0], [1997, 366], [1998, 175], [1996, 365], [1997, 21.5]):
        with pytest.raises(ValueError):
            paired._months(np.array([bad]))


@pytest.mark.parametrize("task", ["nino", "video"])
def test_raw_alignment_checks_both_features_and_labels(monkeypatch, task):
    data = paired.data
    days = np.array([1, 2, 3, 32, 58, 95, 160, 174])
    x = np.column_stack((np.full(8, 1998), days))
    y = np.arange(8) % 2
    part = np.array([0, 1, 2, 2, 0, 2, 1, 2])
    components = np.array([0, 1, 21, 33, 0, 21, 1, 21])
    monkeypatch.setattr(data, "_nino", lambda path: (x, y, part))
    monkeypatch.setattr(data, "_video", lambda path: (x, y, None, components))
    monkeypatch.setattr(data, "_group_parts", lambda blocks, seed: part)
    p = np.random.default_rng(245000).permutation(4).astype(np.int64)
    test = np.array([2, 3, 5, 7])[p]
    X, Y, digest = x[test], y[test], data.digest(p)
    groups = paired._ordered(task, 245011, X, Y, digest)
    if task == "video":
        np.testing.assert_array_equal(groups["component"], np.array([0, 1, 0, 0])[p])
    else:
        np.testing.assert_array_equal(groups["month"], np.array([12, 13, 15, 17])[p])
    for u, v, h in ((X[::-1], Y, digest), (X, 1-Y, digest), (X, Y, "0"*64)):
        with pytest.raises(ValueError, match="order"):
            paired._ordered(task, 245011, u, v, h)


@pytest.fixture
def inputs(monkeypatch):
    months = np.repeat(np.arange(6), [1, 4, 2, 1, 1, 2])
    labels = np.array([0, 2, 3, 0, 1, 1, 0])
    designs = {("nino", "month"): months, ("nino", "quarter"): months//3,
               ("video", "component"): labels}
    monkeypatch.setattr(paired, "_blocks", lambda: designs)
    return _artificial(len(months), len(labels)), designs


def test_all_18_rows_against_direct_sums_and_deletions(inputs):
    losses, groups = inputs
    blob = paired.render(losses)
    assert paired.render(dict(reversed(list(losses.items())))) == blob
    rows = _read(blob)
    assert len(rows) == 18
    rivals = ("jump", "flat", "canopy", "catboost", "lightgbm", "xgboost")
    assert [(r["task"], r["block"], r["rival"]) for r in rows] == [
        (t, b, m) for t, b in groups for m in rivals]
    for row in rows:
        assert row["model"] == "angle"
        task = row["task"]
        diff = losses[task, "angle"] - losses[task, row["rival"]]
        for k, v in _direct(diff, groups[task, row["block"]]).items():
            assert float(row[k]) == pytest.approx(v, abs=2e-10, rel=2e-10)
    assert [r["delta"] for r in rows[:6]] == [r["delta"] for r in rows[6:12]]


def test_missing_or_unpaired_inputs_even_outside_the_six_comparisons(inputs):
    losses, _ = inputs
    key = ("video", "open")
    for bad in (np.zeros(1), np.ones((7, 1)), np.full(7, np.inf),
                np.full(7, np.nan), np.full(7, -.1), np.full(7, "0.5")):
        with pytest.raises(ValueError):
            paired.render({**losses, key: bad})
    for bad in ({k: x for k, x in losses.items() if k != key}, {**losses, "other": []}):
        with pytest.raises(ValueError):
            paired.render(bad)


@pytest.mark.skipif(os.environ.get("BOOSTPATHS_245_AUDIT") != "1",
                    reason="Needs the original UCI archives and transfer registration")
def test_registered_blocks_with_artificial_losses():
    rows = _read(paired.render(_artificial(27417, 27158)))
    assert [(int(r["n"]), int(r["clusters"])) for r in rows] == (
        [(27417, 18)]*6 + [(27417, 6)]*6 + [(27158, 3634)]*6)
    assert all(int(r["wins"])+int(r["losses"])+int(r["ties"]) == int(r["clusters"])
               for r in rows)
