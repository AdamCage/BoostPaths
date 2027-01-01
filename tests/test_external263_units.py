"""Independent checks for study 263 with synthetic inputs only."""
from hashlib import sha256
import json
from math import exp, log

import numpy as np
import pytest

from research.external263.units import queries, summarize


def oracle(y, f, u):
    p = [1/(1+exp(-v)) for v in f]
    loss = [-log(q if t else 1-q) for t, q in zip(y, p, strict=True)]
    w = [1/u.count(k) for k in u]
    pairs = [(w[i]*w[j], (f[i] > f[j])+.5*(f[i] == f[j]))
             for i, t in enumerate(y) if t for j, s in enumerate(y) if not s]
    return dict(loss=sum(a*b for a, b in zip(w, loss, strict=True))/sum(w),
                brier=sum(a*(t-q)**2 for a, t, q in zip(w, y, p, strict=True))/sum(w),
                auc=sum(a*b for a, b in pairs)/sum(a for a, _ in pairs))


@pytest.mark.parametrize("task", ["musk", "parkinson", "mice", "circor"])
def test_weighted_scores_and_probability_pooling(task):
    u = ["a", "a", "b", "c", "b", "a"]
    y = [0, 0, 1, 1, 1, int(task == "circor")]
    f = [-1., .4, .4, 2., -.5, .2]
    item = summarize(task, y, f, u)
    assert json.loads(json.dumps(item, allow_nan=False)) == item
    assert (item["rows"], item["units"]) == (6, 3)
    values = np.asarray(f, dtype=float)
    payload = str((values.shape, values.dtype.str)).encode("ascii")+values.tobytes()
    assert item["digest"] == sha256(payload).hexdigest()
    for prefix, grouping in [("", u), ("row_", list(range(len(y))))]:
        for key, value in oracle(y, f, grouping).items():
            assert item[prefix+key] == pytest.approx(value, abs=1.e-14)
    assert "equal_block_loss" not in item and "series_loss" not in item
    if task == "circor":
        assert "pooled_loss" not in item
    else:
        p = [1/(1+exp(-v)) for v in f]
        pooled = [1-(p[0]+p[1]+p[5])/3, (p[2]+p[4])/2, p[3]]
        assert item["pooled_loss"] == pytest.approx(-sum(map(log, pooled))/3)
        assert item["pooled_loss"] < item["loss"]


def test_saturation_and_subject_replication():
    item = summarize("musk", [0, 0, 1], [2000., -2000., -2000.], [1, 1, 2])
    assert item["pooled_loss"] == pytest.approx((log(2)+2000)/2)
    assert item["loss"] == pytest.approx(1500)
    copy = summarize("musk", [0, 0, 0, 0, 1], [2000., -2000.]*2+[-2000.], [1]*4+[2])
    assert copy["row_loss"] != item["row_loss"]
    for field in ("loss", "brier", "auc", "pooled_loss"):
        assert item[field] == pytest.approx(copy[field])


@pytest.mark.parametrize("task", ["gas", "ttc", "shelter", "trans", "icu"])
def test_row_metrics_and_block_sensitivity(task):
    u = [10, 9, 10, 10] if task in ("gas", "ttc", "shelter") else [10, 9, 11, 12]
    y, f = [0, 1, 1, 0], [-.3, -1.5, .75, .3]
    item = summarize(task, y, f, u)
    assert item["units"] == item["rows"] == len(y)
    for field, value in oracle(y, f, list(range(len(y)))).items():
        assert item[field] == item["row_"+field] == pytest.approx(value, abs=1.e-14)
    assert "pooled_loss" not in item
    assert ("series_loss" in item) == (task == "gas")
    if task in ("icu", "trans"):
        assert "equal_block_loss" not in item
    else:
        a = log(1+exp(1.5))
        b = sum(log(1+exp(v)) for v in (-.3, -.75, .3))/3
        assert item["loss"] == pytest.approx((a+3*b)/4)
        assert item["equal_block_loss"] == pytest.approx((a+b)/2)
        if task == "gas":
            assert item["series_loss"] == pytest.approx({"9": a, "10": b})


def test_frozen_query_order_and_subject_coverage():
    u = np.repeat(np.arange(24), 15)
    q = queries("mice", 2, u)
    np.testing.assert_array_equal(q, [255, 158, 346, 282, 83, 40, 229, 0, 94, 66, 292, 252,
                                     323, 198, 113, 145, 219, 184, 25, 179, 309, 50, 134, 338,
                                     316, 302, 1, 246, 200, 348, 331, 273])
    assert len(set(q)) == 32 and len(set(u[q[:24]])) == 24 and len(set(u[q[24:]])) == 8
    u = np.r_[np.zeros(1_044), np.arange(1, 41)]
    for task in ("musk", "circor", "parkinson"):
        q = queries(task, 1, u)
        assert len(q) == len(set(u[q])) == 32
        np.testing.assert_array_equal(q, queries(task, 1, u+10))
    np.testing.assert_array_equal(queries("icu", 0, np.arange(60)),
                                  [58, 14, 3, 51, 17, 50, 7, 30, 1, 32, 12, 13, 24, 8, 48, 45,
                                   54, 59, 4, 44, 5, 11, 15, 42, 57, 10, 53, 23, 49, 31, 2, 47])


@pytest.mark.parametrize("task,y,f,u", [
    ("unknown", [0, 1], [0, 1], [0, 1]),
    ("icu", [0, 1], [0, 1], [3, 3]),
    ("trans", [0, 1], [0, 1], [1, 1]),
    ("mice", [0, 1], [0, 1], [7, 7]),
    ("musk", [0, 1], [0, 1], ["ok", " "]),
    ("parkinson", [0, 1], [0, 1], [None, None]),
    ("gas", [0, 1], [0, 1], [9, 9]),
    ("gas", [0, 1], [0, 1], [8, 10]),
    ("ttc", [0, 1], [0, 1], [1, np.nan]),
    ("ttc", [0, 1], [0, 1], [1, 1.5]),
    ("ttc", [0, 1], [0, np.inf], [1, 2]),
    ("ttc", [0, 1], [np.nan, 0], [1, 2]),
    ("ttc", [1, 1], [0, 1], [1, 2]),
    ("ttc", [1, 2], [0, 1], [1, 2]),
    ("ttc", [1, 0], [0, 1], [1]),
    ("ttc", [1, 0], [[0], [1]], [1, 2]),
])
def test_bad_scores(task, y, f, u):
    with pytest.raises(ValueError):
        summarize(task, y, f, u)


@pytest.mark.parametrize("j,u", [(0, np.arange(31)), (0, np.ones((32, 1))),
                                  (-1, np.arange(32)), (1.5, np.arange(32))])
def test_bad_queries(j, u):
    with pytest.raises(ValueError):
        queries("circor", j, u)
