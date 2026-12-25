"""Reproduce the 048 forecasts, targets and six primary contrasts independently."""
import csv
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
import pytest


ROOT = Path("results/048")
SEAL = "d4d6a0a3306c7a3708835a982bd60868a74750ed6bf773b5e82ecd9e0fae3104"
WORLDS = ("consumer", "business", "proxy")
HISTORIES = tuple(product(WORLDS, range(96)))
CELLS = tuple(product((500, 5000), (150, 1500), (150, 1500), (150, 1500)))
HORIZONS = ("h0", "far", "joint")


def _rows(name):
    with gzip.open(ROOT / name, "rt", encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def _model(r):
    return r["world"], int(r["rep"]), int(r["train_n"]), int(r["tune_n"]), int(r["cal_n"])


def _strong_ridge(features, target, shifts):
    """Augmented least squares for penalty 0.5, independent of the forecast solver."""
    n, d = features.shape
    scale = features.std(axis=0)
    scale[scale <= 1e-12] = 1.
    z = (features - features.mean(axis=0)) / scale
    design = np.vstack((z, np.sqrt(.5 * n) * np.eye(d)))
    rhs = np.r_[target - target.mean(), np.zeros(d)]
    return (shifts / scale) @ np.linalg.lstsq(design, rhs, rcond=None)[0]


def test_original_045_forecast_without_future_outcomes(monkeypatch):
    pytest.importorskip("lightgbm")
    from threadpoolctl import threadpool_limits
    from boostpaths import early_core as ec, early_diagnostics as diag
    from boostpaths import factorial_core as fc, temporal_core as c

    def forbidden(*args, **kwargs):
        pytest.fail("Forecast reconstruction must not see future probabilities or outcomes")

    monkeypatch.setattr(ec, "futures", forbidden)
    monkeypatch.setattr(ec, "probability", forbidden)
    monkeypatch.setattr(fc, "evaluate", forbidden)
    key, seed = ("consumer", 0), 148000000
    with threadpool_limits(limits=1):
        grid = {(*_model(r)[2:], int(r["diag_n"]), r["horizon"]): r
                for r in _rows("forecasts.csv.gz") if _model(r)[:2] == key}
        assert len(grid) == 48
        data = {role: c.draw(key[0], size, seed + j)
                for role, size, j in (("train", 5000, 1), ("tune", 1500, 3),
                                      ("cal", 1500, 4), ("validation", 1500, 5))}
        new = ec.new_x(seed, blind=True)
        view = [new[name] for name in ("test", *HORIZONS)]

        def prefix(role, n):
            return c.Cohort(data[role].X[:n].copy(), data[role].y[:n].copy())

        ridge = diag.ridge_delta
        strong = []

        def capture(x, d, shifts):
            # The first two calls are the baseline and ordered regressions in 045.
            if len(strong) < 2:
                strong.append(_strong_ridge(x, d, shifts))
            return ridge(x, d, shifts)

        monkeypatch.setattr(diag, "ridge_delta", capture)
        for train, tune, cal in dict.fromkeys(cell[:3] for cell in CELLS):
            fits = ec.fit(dict(train=prefix("train", train), tune=prefix("tune", tune),
                               cal=prefix("cal", cal)), seed)
            models = {p: m.fingerprint() for p, m in ec.chosen(fits).items()}
            for n in (150, 1500):
                strong.clear()
                ref = diag.forecast([fits["free"], fits["conservative"]], prefix("validation", n),
                                    view, (seed + 40, seed + 41))
                for j, (h, pred) in enumerate(zip(HORIZONS, ref, strict=True)):
                    row = grid[train, tune, cal, n, h]
                    assert all(row[field] == digest for field, digest in models.items())
                    assert all(row[field] == pred[field] for field in ("test_x", "target_x"))
                    for field in ("zero", "plugin", "base", "order", *(f"shuffle{i}" for i in range(8))):
                        assert float(row[field]) == pytest.approx(pred[field], abs=1e-10)
                    for index, field in enumerate(("base_strong", "order_strong")):
                        assert float(row[field]) == pytest.approx(strong[index][j], abs=1e-10)


def test_sealed_factorial_grid_and_twins():
    frozen = json.loads((ROOT / "freeze.json").read_bytes())
    digest = sha256((ROOT / "forecasts.csv.gz").read_bytes()).hexdigest()
    assert frozen["files"]["forecasts.csv.gz"] == digest == SEAL
    assert frozen["histories"] == 288 and frozen["predictions"] == 13824
    rows = list(_rows("forecasts.csv.gz"))
    assert [(*_model(r), int(r["diag_n"]), r["horizon"]) for r in rows] == [
        (*k, *cell, h) for k, cell, h in product(HISTORIES, CELLS, HORIZONS)]
    features, models = {}, {}
    for r in rows:
        model = _model(r)
        x = r["test_x"], r["target_x"]
        pair = r["free"], r["conservative"]
        assert features.setdefault((*model[:2], r["horizon"]), x) == x
        assert models.setdefault(model, pair) == pair
    for far, joint in zip(rows[1::3], rows[2::3], strict=True):
        assert {**far, "horizon": "joint"} == joint


def _errors_from_periods():
    with (ROOT / "models.csv").open("r", encoding="utf-8", newline="") as stream:
        models = {(*_model(r), r["profile"]): r for r in csv.DictReader(stream)}
    assert len(models) == 288 * 8 * 2
    assert all(int(r["direct_check"]) == int(r["rep"] == "0") for r in models.values())
    metrics = {(*_model(r), r["profile"], r["period"]): (float(r["risk"]), float(r["loss"]))
               for r in _rows("metrics.csv.gz")}
    assert len(metrics) == 288 * 8 * 2 * 7
    expected = {}
    targets = {}
    for r in _rows("targets.csv.gz"):
        model, horizon = _model(r), r["horizon"]
        assert "diag_n" not in r and (*model, horizon) not in targets
        assert all(models[*model, p]["fingerprint"] == r[p] for p in ("free", "conservative"))
        targets[*model, horizon] = r
        for j, name in enumerate(("expected", "observed")):
            components = []
            for profile in ("free", "conservative"):
                value = metrics[*model, profile, horizon][j] - metrics[*model, profile, "test"][j]
                assert float(r[name + "_" + profile]) == pytest.approx(value, abs=1e-14)
                components.append(value)
            delta = components[0] - components[1]
            assert float(r[name]) == pytest.approx(delta, abs=1e-14)
            if name == "expected" and horizon == "far":
                expected[model] = delta
    assert len(targets) == 288 * 8 * 3 and len(expected) == 288 * 8
    errors = {}
    for r in _rows("forecasts.csv.gz"):
        model = _model(r)
        target = targets[*model, r["horizon"]]
        assert all(r[k] == target[k] for k in ("free", "conservative", "test_x", "target_x"))
        if r["horizon"] == "far":
            errors[*model, int(r["diag_n"])] = [float(r[m]) - expected[model] for m in ("base", "order")]
    return np.square([errors[*k, *cell] for k in HISTORIES for cell in CELLS]).reshape(288, 16, 2)


def test_six_simultaneous_comparisons_from_period_scores():
    errors = _errors_from_periods()
    weights = np.zeros((6, 16))
    weights[0, 0] = weights[1, 0] = 1.
    weights[1, -1] = -1.
    for j in range(4):
        weights[j + 2] = [1 / 8 if c[j] == CELLS[0][j] else -1 / 8 for c in CELLS]

    def contrasts(mse):
        gains = np.sqrt(mse[..., 0]) - np.sqrt(mse[..., 1])
        return gains @ weights.T

    delta = contrasts(errors.mean(axis=0))
    rng = np.random.default_rng(48001)
    boot = np.empty((20000, 6))
    # Resample entire rows directly in batches, without a matrix of bootstrap weights.
    for start in range(0, len(boot), 250):
        idx = rng.integers(96, size=(250, 3, 96)) + np.arange(3)[None, :, None] * 96
        mse = errors[idx].mean(axis=(1, 2))
        boot[start:start + 250] = contrasts(mse)
    bounds = np.quantile(boot, [.025, .975, .025 / 6, 1 - .025 / 6], axis=0)
    primary = json.loads((ROOT / "summary.json").read_bytes())["primary"]
    assert [r["contrast"] for r in primary] == [
        "small", "small_minus_large", "train_n", "tune_n", "cal_n", "diag_n"]
    for i, record in enumerate(primary):
        actual = [record[k] for k in ("delta", "low", "high", "lower", "upper")]
        np.testing.assert_allclose(actual, [delta[i], *bounds[:, i]], atol=1e-14, rtol=0.)
        assert record["sign"] == int(bounds[2, i] > 0) - int(bounds[3, i] < 0)
