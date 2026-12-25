"""Reconstruct the 038 held-out predictions from train and validation aggregates."""
import csv
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path("results/038")
WORLDS = ("consumer", "business", "proxy")
PROFILES = ("free", "bounded", "conservative")
KEYS = list(product(WORLDS, range(24), PROFILES, range(8)))
HORIZONS = ("h0", "x15", "joint")


def _read(filename, label):
    table = {}
    with (gzip.open if filename.endswith(".gz") else open)(
            FOLDER/filename, "rt", encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            key = r["world"], int(r["rep"]), r["method"], int(r["start"]), r[label]
            assert key not in table
            table[key] = r
    return table


def _arrays():
    rows = _read("metrics.csv.gz", "period")
    assert len(rows) == 1728 * 6

    def field(period, name):
        return np.array([float(rows[(*key, period)][name]) for key in KEYS])

    world = np.array([WORLDS.index(k[0]) for k in KEYS])
    profile = np.array([PROFILES.index(k[2]) for k in KEYS])
    folds = np.array([k[1] % 6 for k in KEYS])
    base = np.column_stack([np.eye(3)[world], np.eye(3)[profile], field("train", "leaves"),
                            field("train", "energy"), field("train", "loss"),
                            field("validation", "loss"), field("train", "auc"),
                            field("validation", "auc")])
    extra = {name: field("train", name) for name in ("A", "C", "relative", "Cpi")}
    targets = np.column_stack([abs(field(h, "loss") - field("test", "loss")) for h in HORIZONS])
    return folds, base, extra, targets


def _independent_predictions(X, y, folds):
    """Solve augmented least squares with an unpenalised intercept, all outcomes at once."""
    out = np.empty_like(y)
    for k in range(6):
        valid = folds == k
        assert valid.sum() == 288
        mean = X[~valid].mean(axis=0)
        std = X[~valid].std(axis=0)
        A = (X-mean) / np.where(std < 1e-12, 1., std)
        A[:, std < 1e-12] = 0.
        A = np.column_stack([np.ones(len(A)), A])
        ridge = np.eye(A.shape[1])[1:]
        lhs = np.vstack([A[~valid], ridge])
        rhs = np.vstack([y[~valid], np.zeros((len(ridge), y.shape[1]))])
        coef = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
        out[valid] = np.maximum(0., A[valid] @ coef)
    return out


def test_temporal_meta_archive():
    if not (FOLDER/"manifest.json").exists() and not Path("research/038.md").exists():
        pytest.skip("038 has not been released yet")
    summary = json.loads((FOLDER/"summary.json").read_bytes())
    predictions = _read("predictions.csv.gz", "horizon")
    assert len(predictions) == 1728 * 3
    folds, base, extra, y = _arrays()
    specs = {"base": (), "C": ("C",), "A": ("A",), "both": ("C", "A"),
             "relative": ("relative",), "Cpi": ("Cpi",)}
    for j, horizon in enumerate(HORIZONS):
        stored = [predictions[(*key, horizon)] for key in KEYS]
        np.testing.assert_array_equal([int(row["fold"]) for row in stored], folds)
        np.testing.assert_allclose([float(row["target"]) for row in stored], y[:, j],
                                   atol=1e-15, rtol=0.)
    errors = {}
    for model, names in specs.items():
        X = np.column_stack([base, *(extra[n] for n in names)])
        out = _independent_predictions(X, y, folds)
        errors[model] = (out-y)**2
        for j, horizon in enumerate(HORIZONS):
            stored = [float(predictions[(*key, horizon)][model]) for key in KEYS]
            np.testing.assert_allclose(out[:, j], stored, atol=1e-11, rtol=0.)
            mse = errors[model][:, j].mean()
            mae = abs(out[:, j]-y[:, j]).mean()
            stats = summary["contrasts"][horizon][model]
            np.testing.assert_allclose([mse, np.sqrt(mse), mae],
                                       [stats[k] for k in ("mse", "rmse", "mae")],
                                       atol=1e-12, rtol=0.)
    # Average 24 starts within each world and repetition before resampling.
    d = (errors["A"][:, 1] - errors["C"][:, 1]).reshape(3, 24, 24).mean(axis=-1)
    rng = np.random.default_rng(38_001)
    sample = np.mean([rng.choice(v, size=(20000, 24)).mean(axis=1) for v in d], axis=0)
    primary = summary["primary"]
    assert primary["n"] == 72
    np.testing.assert_allclose([d.mean(), *np.quantile(sample, [.025, .975])],
                               [primary[k] for k in ("mean", "low", "high")],
                               atol=1e-13, rtol=0.)
    np.testing.assert_allclose(d.mean(axis=1), [primary["worlds"][w] for w in WORLDS],
                               atol=1e-13, rtol=0.)
