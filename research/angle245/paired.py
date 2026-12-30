"""Paired sensitivity to held-out blocks in the two transfer tasks of study 245.

Loss vectors are supplied by the refit runner. No training or row export.
"""
import json
from math import sqrt

import numpy as np
from scipy.stats import t as student

from research.angle245 import data, decisions
from research.horizon244.tables import encode


RIVALS = ("jump", "flat", "canopy", "catboost", "lightgbm", "xgboost")
SCHEMES = (("nino", "month"), ("nino", "quarter"), ("video", "component"))
FAMILY = len(SCHEMES)*len(RIVALS)
TOL = 1.e-12
# Counts and digests of the int64 cluster indices in test order, before scoring.
BLOCKS = {
    "month": (18, "6539308cf545f6ff941fc7aab037e849f6d2148f4e3a70eb347975084b96b6da"),
    "quarter": (6, "c96467c15bafafc0bee49225d9c3433dd5f2860a9909015d2a1df7c8eda69f35"),
    "component": (3634, "b9c1d04e5cadcde11c6effa87861ec1b05e88091ae61a57a9d641a6210784f86"),
}


def _months(test):
    """Zero-based calendar month since January 1997, all buoys together."""
    year, day = test[:, 0], test[:, 1]
    if not (np.isin(year, (1997, 1998)).all() and np.isfinite(day).all()
            and ((day >= 1) & (day <= 365) & (day == np.floor(day))).all()):
        raise ValueError("Invalid El Nino test date")
    start = (year.astype(np.int64)-1970).astype("datetime64[Y]").astype("datetime64[D]")
    dates = start + (day.astype(np.int64)-1).astype("timedelta64[D]")
    if (dates > np.datetime64("1998-06-23")).any():
        raise ValueError("El Nino test period changed")
    return (dates.astype("datetime64[M]") - np.datetime64("1997-01")).astype(np.int64)


def _ordered(task, seed, test, yt, order_hash):
    """Replay selection and align the raw block labels to the loader's X and y."""
    path = data.CACHE / data.SOURCES[task][0]
    if task == "nino":
        x, y, parts = data._nino(path)
    elif task == "video":
        # Components are computed before filtering, including indirect links.
        x, y, _, components = data._video(path)
        parts = data._group_parts(components, seed)
        data._assert_disjoint(components, parts)
    else:
        raise ValueError("Unknown task")
    held = np.flatnonzero(parts == 2)
    perm = np.random.default_rng(data.TEST_SEED).permutation(len(held)).astype(np.int64)
    selected = held[perm]
    if (data.digest(perm) != order_hash or not np.array_equal(test, x[selected])
            or not np.array_equal(yt, y[selected])):
        raise ValueError((task, "Test order changed"))
    if task == "nino":
        month = _months(test)
        return {"month": month, "quarter": month//3}
    _, codes = np.unique(components[selected], return_inverse=True)
    return {"component": codes.reshape(-1).astype(np.int64)}


def _blocks():
    registered = json.loads((decisions.OUT / "transfer.json").read_bytes())["meta"]
    result = {}
    for (task, seed), expected in zip(decisions.NEW, registered, strict=True):
        pack, actual = data.load(task, seed)
        if actual != expected:
            raise ValueError((task, "Different registered data"))
        groups = _ordered(task, seed, pack[2], pack[3], actual["test_order_hash"])
        for block, codes in groups.items():
            count, digest = BLOCKS[block]
            if (data.digest(codes) != digest or
                    not np.array_equal(np.unique(codes), np.arange(count))):
                raise ValueError((task, block, "Cluster mapping changed"))
            result[task, block] = codes
    if tuple(result) != SCHEMES:
        raise ValueError("Incomplete block designs")
    return result


def _contrast(task, block, rival, differences, codes):
    n = len(differences)
    if (differences.shape != (n,) or not np.isfinite(differences).all()
            or codes.shape != (n,) or codes.dtype.kind not in "iu" or not n
            or codes.min() < 0 or codes.max() >= n):
        raise ValueError("Invalid paired differences or cluster labels")
    codes = codes.astype(np.int64, copy=False)
    counts = np.bincount(codes)
    j = len(counts)
    if j < 2 or not counts.all():
        raise ValueError("Need at least two nonempty clusters")
    delta = float(differences[0] if np.all(differences == differences[0]) else differences.mean())
    centered = np.bincount(codes, weights=differences-delta)
    se = sqrt(j/(j-1)*float(np.sum(centered**2))) / n
    half, adj = (float(student.ppf(1.-.025/tests, j-1))*se for tests in (1, FAMILY))
    leave = delta - centered/(n-counts)
    means = np.bincount(codes, weights=differences)/counts
    wins, losses = int(np.sum(means < -TOL)), int(np.sum(means > TOL))
    return dict(task=task, block=block, model="angle", rival=rival, n=n, clusters=j,
                delta=delta, se=se, low=delta-half, high=delta+half,
                adjlow=delta-adj, adjhigh=delta+adj, loo_low=float(leave.min()),
                loo_high=float(leave.max()), wins=wins, ties=j-wins-losses, losses=losses)


def render(losses):
    """Encode the 18 prespecified rows from the 22 aligned test-loss vectors."""
    expected = {(t, m) for t, _ in decisions.NEW for m in decisions.MODELS}
    if set(losses) != expected:
        raise ValueError("Expected one loss vector per new task and model")
    designs = _blocks()
    values = {}
    for key in expected:
        raw = np.asarray(losses[key])
        if (raw.ndim != 1 or raw.dtype.kind not in "fiu" or not np.isfinite(raw).all()
                or (raw < 0).any()):
            raise ValueError((key, "Invalid individual losses"))
        values[key] = raw.astype(np.float64, copy=False)
    rows = []
    for task, block in SCHEMES:
        labels = designs[task, block]
        if any(values[task, m].shape != labels.shape for m in decisions.MODELS):
            raise ValueError((task, "Unpaired rows"))
        for rival in RIVALS:
            diff = values[task, "angle"] - values[task, rival]
            rows.append(_contrast(task, block, rival, diff, labels))
    return encode(rows)
