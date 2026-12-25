"""050. Check the sealed X-only forecasts and reconstruct both targets independently."""
import csv
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
import pytest


ROOT = Path("results/050")
# Published in e77356f, before unblinding future outcomes.
FORECAST_SHA256 = "fdfd792c477c3b6fd1b3868bfb699c828397a3cde9e696ab40b571f306204c26"
WORLDS = ("consumer", "business", "proxy")
HISTORIES = tuple(product(WORLDS, range(64)))
HORIZONS = ("h0", "near", "far", "joint", "concept")
TWINS = (("far", "joint"), ("h0", "concept"))
PROFILES = ("free", "conservative")
CONTROLS = ("compact", "shuffle", "dispersion", "plugin", "zero", "half", "ensemble")
METHODS = {"M": ("path", *CONTROLS), "R": ("path", *CONTROLS, "ridge", "strong")}
SHUFFLES = tuple(f"shuffle{i}" for i in range(8))
SIZES = ("train_n", "tune_n", "cal_n")


def _read(name):
    with (gzip.open if name.endswith(".gz") else open)(
            ROOT / name, "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _index(name, *fields):
    table = {}
    for r in _read(name):
        assert tuple(int(r[k]) for k in SIZES) == (500, 150, 150)
        key = (r["world"], int(r["rep"]), *(r[k] for k in fields))
        assert key not in table
        table[key] = r
    return table


@pytest.fixture(scope="module")
def forecasts():
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    frozen = json.loads((ROOT / "freeze.json").read_bytes())
    assert manifest["stage"] == 50 and frozen["histories"] == 192 and frozen["predictions"] == 960
    assert frozen["files"]["forecasts.csv.gz"] == manifest["files"]["forecasts.csv.gz"] == FORECAST_SHA256
    assert frozen["inputs"].items() <= manifest["inputs"].items()
    for filename, digest in manifest["files"].items():
        assert sha256((ROOT / filename).read_bytes()).hexdigest() == digest
    table = _index("forecasts.csv.gz", "horizon")
    assert list(table) == [(*k, h) for k, h in product(HISTORIES, HORIZONS)]
    return table


def test_frozen_design_and_exact_twins(forecasts):
    common = {"world", "rep", *SIZES, "diag_n", *PROFILES, "horizon", "test_x", "target_x",
              "diag_events", "g_coef"}
    fields = {f"{t}_{m}" for t, methods in METHODS.items() for m in (*methods, *SHUFFLES)
              if m != "shuffle"}
    for k in HISTORIES:
        rows = [forecasts[*k, h] for h in HORIZONS]
        assert all(r.keys() == common | fields and int(r["diag_n"]) == 150 for r in rows)
        for field in ("test_x", *PROFILES, "g_coef", "diag_events"):
            assert len({r[field] for r in rows}) == 1
        assert len({r["target_x"] for r in rows}) == 3
        for a, b in TWINS:
            assert dict(forecasts[*k, a], horizon=b) == forecasts[*k, b]
        for row in rows:
            assert np.isfinite([float(row[f]) for f in (*fields, "g_coef")]).all()
            for target in ("R_", "M_"):
                base = float(row[target+"compact"])
                assert float(row[target+"zero"]) == 0.
                assert float(row[target+"half"]) == .5 * base
                assert float(row[target+"ensemble"]) == .5 * (base + float(row[target+"plugin"]))


def test_one_history_without_access_to_future_outcomes(forecasts, monkeypatch):
    pytest.importorskip("lightgbm")
    from threadpoolctl import threadpool_limits
    from boostpaths import early_core as ec, factorial_core as fc, temporal_core as c
    from boostpaths import factorial_alert as alert, factorial_warning as warning

    def forbidden(*args, **kwargs):
        pytest.fail("Forecast construction requested future labels, probabilities or evaluation")

    for module, name in ((ec, "futures"), (ec, "probability"), (fc, "evaluate"),
                         (ec, "evaluate"), (c, "score")):
        monkeypatch.setattr(module, name, forbidden)
    seed = 150_000_000
    draw, forecast = c.draw, warning.forecast
    historical = {}

    def mature_only(world, n, s):
        assert world == "consumer" and seed + 1 <= s <= seed + 5
        block = draw(world, n, s)
        historical[s] = c.Cohort(block.X, block.y)
        return historical[s]

    def inspect(fits, validation, arrays, seeds):
        assert len(fits) == 2 and all(len(group) == 8 for group in fits)
        assert validation.p is None and seeds == (seed+40, seed+41)
        np.testing.assert_array_equal(validation.X, historical[seed+5].X[:150])
        np.testing.assert_array_equal(validation.y, historical[seed+5].y[:150])
        assert len(arrays) == 6
        for i, X in enumerate(arrays):
            assert type(X) is np.ndarray and X.shape == (2400 if i else 2000, 12)
            X.flags.writeable = False
            row = forecasts["consumer", 0, HORIZONS[i-1]]
            assert row["target_x" if i else "test_x"] == sha256(X.astype("<f8").tobytes()).hexdigest()
        return forecast(fits, validation, arrays, seeds)

    monkeypatch.setattr(c, "draw", mature_only)
    monkeypatch.setattr(warning, "forecast", inspect)
    with threadpool_limits(limits=1):
        rows = alert.job(("consumer", 0))
    for h, row in zip(HORIZONS, rows, strict=True):
        frozen = forecasts["consumer", 0, h]
        assert row.keys() == frozen.keys()
        assert int(frozen["diag_events"]) == historical[seed+5].y[:150].sum()
        for k, value in row.items():
            if k.startswith(("R_", "M_")) or k == "g_coef":
                assert value == pytest.approx(float(frozen[k]), rel=0., abs=1e-10)
            else:
                assert str(value) == frozen[k]


@pytest.fixture(scope="module")
def targets(forecasts):
    models = _index("models.csv", "profile")
    periods = _index("metrics.csv.gz", "profile", "period")
    recorded = _index("targets.csv.gz", "horizon")
    assert recorded.keys() == forecasts.keys()
    assert set(models) == {(*k, p) for k, p in product(HISTORIES, PROFILES)}
    assert set(periods) == {(*k, p) for k, p in product(models, ("train", "within", "validation",
                                                               "test", *HORIZONS))}
    result = {}
    for h, source, field in ((h, s, f) for h in HORIZONS
                             for s, f in (("expected", "risk"), ("observed", "loss"))):
        values = []
        for k in HISTORIES:
            row, pred = recorded[*k, h], forecasts[*k, h]
            assert all(row[name] == pred[name] for name in (*PROFILES, "test_x", "target_x"))
            for p in PROFILES:
                assert models[*k, p]["fingerprint"] == row[p]
                assert int(models[*k, p]["direct_check"]) == int(k[1] == 0)
            u, v = [[float(periods[*k, p, a][field]) for a in ("test", h)] for p in PROFILES]
            dm, dk = u[1]-u[0], v[1]-v[0]
            relative = (u[1]-v[1]) - (u[0]-v[0])
            np.testing.assert_allclose([float(row[source+s]) for s in ("_free", "_conservative", "")],
                                       [dm, dk, relative], atol=1e-14, rtol=0.)
            values.append((dm, dm-dk))
        result[h, source, "M"], result[h, source, "R"] = np.asarray(values).T
    return result


def test_twin_sign_changes_against_reconstructed_losses(targets):
    summary = json.loads((ROOT / "summary.json").read_bytes())
    for a, b in TWINS:
        for label, target in (("expected", "R"), ("expected_free", "M")):
            x, y = (targets[h, "expected", target] for h in (a, b))
            stored = summary["twins"][a+"_"+b][label]
            assert stored["sign_changes"] == np.count_nonzero(np.sign(x) != np.sign(y))
            np.testing.assert_allclose([stored["first"], stored["second"]], [x.mean(), y.mean()],
                                       atol=1e-14, rtol=0.)


def _predict(forecasts, h, target, method):
    names = SHUFFLES if method == "shuffle" else (method,)
    return np.array([[float(forecasts[*k, h][target+"_"+name]) for name in names] for k in HISTORIES])


def test_errors_against_both_reconstructed_targets(forecasts, targets):
    records = _read("errors.csv")
    table = {(r["horizon"], r["source"], r["target"], r["world"], r["method"]): r
             for r in records}
    assert len(records) == len(table) == 5 * 2 * 4 * (10+8)
    for (h, source, target), values in targets.items():
        for method in METHODS[target]:
            pred = _predict(forecasts, h, target, method)
            for i, world in enumerate(("all", *WORLDS)):
                row = table[h, source, target, world, method]
                block = slice(None) if i == 0 else slice(64*(i-1), 64*i)
                assert int(row["histories"]) == len(values[block])
                actual = np.repeat(values[block], pred.shape[1])
                forecast = pred[block].ravel()
                error = forecast - actual
                hit = (actual > 0) & (forecast > 0)
                false = (actual <= 0) & (forecast > 0)
                expected = dict(mean_target=actual.mean(), mean_prediction=forecast.mean(),
                    rmse=np.linalg.norm(error) / np.sqrt(len(error)), mae=abs(error).mean(),
                    bias=forecast.mean()-actual.mean(), sign=np.mean(np.sign(forecast)==np.sign(actual)),
                    positive_target=np.mean(actual > 0), positive_prediction=np.mean(forecast > 0),
                    mean_abs_target=abs(actual).mean(), mean_abs_prediction=abs(forecast).mean(),
                    mean_harm=actual[actual > 0].sum()/len(actual),
                    predicted_harm=forecast[forecast > 0].sum()/len(forecast),
                    true_positive=hit.mean(), false_positive=false.mean())
                np.testing.assert_allclose([float(row[k]) for k in expected], list(expected.values()),
                                           atol=1e-14, rtol=0.)


def test_three_and_fourteen_bounds_by_paired_resampling(forecasts, targets):
    y = targets["far", "expected", "R"][:, None]
    errors = np.column_stack([np.square(_predict(forecasts, "far", "R", name)-y).mean(axis=1)
                              for name in ("path", *CONTROLS)])
    # Draw entire histories in each world directly, without the estimator's count matrix.
    rng = np.random.default_rng(50001)
    mse = np.empty((20001, 8))
    mse[0] = errors.mean(axis=0)
    for start in range(1, len(mse), 250):
        indices = rng.integers(64, size=(250, 3, 64)) + np.arange(3)[None, :, None]*64
        mse[start:start+250] = errors[indices].mean(axis=(1, 2))
    path = mse[:, 0]
    values = {}
    for j, control in enumerate(CONTROLS, start=1):
        baseline = mse[:, j]
        if j <= 3:
            values[control, "specific"] = path - baseline
        values[control, "relative"] = path - .95**2 * baseline
        values[control, "absolute"] = np.sqrt(path) - np.sqrt(baseline) + .0001
    summary = json.loads((ROOT / "summary.json").read_bytes())
    results = _read("criteria.csv")
    assert len(results) == len(summary["criteria"]) == 17
    passed = []
    for rows in (results, summary["criteria"]):
        table = {(r["control"], r["criterion"]): r for r in rows}
        assert table.keys() == values.keys()
        for key, arr in values.items():
            tail = .05 / (3 if key[1] == "specific" else 14)
            bounds = np.quantile(arr[1:], [tail, .025, .975, 1-tail])
            r = table[key]
            np.testing.assert_allclose([float(r[k]) for k in ("delta", "lower", "low", "high", "upper")],
                                       [arr[0], *bounds], atol=1e-14, rtol=0.)
            assert int(r["passed"]) == (bounds[-1] < 0)
            assert int(r["excluded"]) == (bounds[0] >= 0)
            if rows is results and bounds[-1] < 0:
                passed.append(key[1])
    n = passed.count("specific")
    assert n == summary["contribution_passed"] and len(passed) - n == summary["practical_passed"]
    assert summary["specific"] == (n == 3)
    assert summary["practical"] == (len(passed) == 17)
