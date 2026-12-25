"""Verify 049 using only the archived tables, without fitting or simulating labels."""
import csv
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
import pytest


ROOT = Path("results/049")
WORLDS = ("consumer", "business", "proxy")
HISTORIES = tuple(product(WORLDS, range(96)))
CELLS = tuple(product((500, 5000), (150, 1500), (150, 1500), (150, 1500)))
HORIZONS = ("h0", "far", "joint")
METHODS = ("base", "order", "base_strong", "order_strong", *(f"shuffle{j}" for j in range(8)))
FIELDS = ("variance", "squared_bias", "expected_mse", "observed_mse", "weight_norm")


def _read(name, stage=49):
    path = ROOT.parent / f"{stage:03}" / name
    with (gzip.open if name.endswith(".gz") else open)(path, "rt", encoding="utf-8", newline="") as src:
        yield from csv.DictReader(src)


def _history(r):
    return r["world"], int(r["rep"])


def _sizes(r):
    return int(r["train_n"]), int(r["tune_n"]), int(r["cal_n"])


@pytest.fixture(scope="module")
def summary():
    return json.loads((ROOT / "summary.json").read_bytes())


@pytest.fixture(scope="module")
def components(summary):
    """Resolve keys explicitly, so the comparison is independent of CSV row order."""
    for stage, names in ((47, ("forecasts.csv", "targets.csv", "gains.csv")),
                         (48, ("forecasts.csv.gz", "targets.csv.gz")),
                         (49, ("original.csv", "redraws.csv.gz", "conditional.csv.gz", "summary.json"))):
        root = ROOT.parent / f"{stage:03}"
        manifest = json.loads((root / "manifest.json").read_bytes())
        assert manifest["stage"] == stage
        for name in names:
            assert sha256((root / name).read_bytes()).hexdigest() == manifest["files"][name]

    histories = {h: i for i, h in enumerate(HISTORIES)}
    cells = {c: j for j, c in enumerate(CELLS)}

    def index(r):
        return (histories[_history(r)], cells[*_sizes(r), int(r["diag_n"])],
                HORIZONS.index(r["horizon"]))

    target_rows = {(_history(r), _sizes(r), r["horizon"]): r for r in _read("targets.csv.gz", 48)}
    assert len(target_rows) == 288 * 8 * 3
    targets = np.full((288, 16, 3, 1), np.nan)
    forecast = np.full((288, 16, 3, 12), np.nan)
    for r in _read("forecasts.csv.gz", 48):
        row = target_rows[_history(r), _sizes(r), r["horizon"]]
        assert all(r[k] == row[k] for k in ("free", "conservative", "test_x", "target_x"))
        idx = index(r)
        assert np.isnan(targets[idx][0])
        targets[idx] = float(row["expected_free"]) - float(row["expected_conservative"])
        assert targets[idx][0] == float(row["expected"])
        forecast[idx] = [float(r[m]) for m in METHODS]
    raw = np.full((*forecast.shape, 7), np.nan)
    names = ("prediction", "oracle", *FIELDS)
    for r in _read("conditional.csv.gz"):
        idx = (*index(r), METHODS.index(r["method"]))
        assert np.isnan(raw[idx][0])
        raw[idx] = [float(r[k]) for k in names]
    assert summary["histories"] == 288 and summary["predictions"] == forecast.size == 165888
    assert np.isfinite(raw).all() and np.isfinite(targets).all() and np.isfinite(forecast).all()
    prediction, oracle, variance, bias, risk, actual, norm = np.moveaxis(raw, -1, 0)
    assert np.abs(prediction - forecast).max() == summary["max_replay_error"] <= 1e-10
    assert np.all(raw[..., 2:] >= 0)
    # Far and joint differ in R but share all inputs to the diagnostic predictor.
    for a in (prediction, oracle, variance, norm):
        np.testing.assert_array_equal(a[:, :, 1], a[:, :, 2])
    squared_bias = np.square(oracle - targets)
    realized = np.square(prediction - targets)
    np.testing.assert_allclose(bias, squared_bias, rtol=0., atol=1e-14)
    np.testing.assert_allclose(actual, realized, rtol=0., atol=1e-14)
    np.testing.assert_allclose(risk, variance + squared_bias, rtol=0., atol=1e-14)
    return np.stack((variance, squared_bias, variance + squared_bias, realized, norm), axis=-1)


def test_conditional_summaries_and_shuffle_averaging(components):
    # Average the errors of the eight permutations, never the predictions.
    data = {method: components[:, :, :, i] for i, method in enumerate(METHODS[:4])}
    data["shuffle"] = components[:, :, :, 4:].mean(axis=3)
    cells = list(_read("cells.csv"))
    levels = list(_read("levels.csv"))
    assert len(cells) == 240 and len(levels) == 30
    for row in cells:
        j = CELLS.index((*_sizes(row), int(row["diag_n"])))
        v = data[row["method"]][:, j, HORIZONS.index(row["horizon"])].mean(axis=0)
        np.testing.assert_allclose([float(row[k]) for k in FIELDS], v, atol=1e-14, rtol=1e-13)
    for row in levels:
        selected = [j for j, sizes in enumerate(CELLS) if sizes[-1] == int(row["diag_n"])]
        v = data[row["method"]][:, selected, HORIZONS.index(row["horizon"])].mean(axis=(0, 1))
        actual = [float(row[k]) for k in (*FIELDS, "expected_rmse", "observed_rmse")]
        np.testing.assert_allclose(actual, [*v, *np.sqrt(v[2:4])], atol=1e-14, rtol=1e-13)


def test_five_whole_history_comparisons(components, summary):
    # Compute each contrast inside each history, then resample those five numbers together.
    far = components[:, :, HORIZONS.index("far")]
    diff = far[:, :, 0, :2] - far[:, :, 1, :2]
    small, large = (diff[:, [i for i, c in enumerate(CELLS) if c[-1] == n]].mean(axis=1)
                    for n in (150, 1500))
    change = small - large
    values = np.column_stack((small, change, change.sum(axis=1)))
    assert values.shape == (288, 5)
    rng = np.random.default_rng(49001)
    boot = np.empty((20000, 5))
    for start in range(0, len(boot), 500):
        idx = rng.integers(96, size=(500, 3, 96)) + np.arange(3)[None, :, None] * 96
        boot[start:start + 500] = values[idx].mean(axis=(1, 2))
    bounds = np.quantile(boot, [.025, .975, .005, .995], axis=0)
    primary = summary["primary"]
    assert [r["contrast"] for r in primary] == [
        "variance_150", "squared_bias_150", "variance_change", "squared_bias_change", "total_change"]
    for i, row in enumerate(primary):
        actual = [row[k] for k in ("delta", "low", "high", "lower", "upper")]
        np.testing.assert_allclose(actual, [values[:, i].mean(), *bounds[:, i]], atol=1e-15, rtol=0.)
        assert row["sign"] == int(bounds[2, i] > 0) - int(bounds[3, i] < 0)


def test_conditional_replay_of_047_and_paired_redraws(summary):
    def selected(name):
        return {_history(r): r for r in _read(name, 47)
                if (r["mode"], r["n"], r["horizon"]) == ("budget", "1000", "far")}

    forecasts, targets = selected("forecasts.csv"), selected("targets.csv")
    rows = list(_read("original.csv"))
    assert [_history(r) for r in rows] == list(product(WORLDS, range(32)))
    assert set(forecasts) == set(targets) == {_history(r) for r in rows}
    info = summary["supplement047"]
    loss = []
    for r in rows:
        pred, truth = forecasts[_history(r)], targets[_history(r)]
        assert all(pred[k] == truth[k] for k in ("free", "conservative", "test_x", "target_x"))
        assert pred["train_n"] == "500" and pred["diagnostic_n"] == "150"
        target = float(truth["expected_holdout"]) - float(truth["expected_test"])
        assert target == float(truth["expected"])
        loss.append([(float(pred[k]) - target)**2 for k in ("base", "order")])
    for j, method in enumerate(("base", "order")):
        fields = [method + "_" + f for f in FIELDS[:4]]
        a = np.array([[float(r[k]) for k in fields] for r in rows])
        assert np.isfinite(a).all() and np.all(a >= 0)
        np.testing.assert_allclose(a[:, 3], np.asarray(loss)[:, j], rtol=0., atol=1e-14)
        np.testing.assert_allclose(a[:, 2], a[:, 0] + a[:, 1], rtol=0., atol=1e-14)
        np.testing.assert_allclose(a.mean(axis=0), [info[k] for k in fields], rtol=0., atol=1e-14)
    base, order = np.sqrt(np.mean(loss, axis=0))
    gain = base - order
    published, = [float(r["gain"]) for r in _read("gains.csv", 47)
                  if (r["mode"], r["n"], r["horizon"], r["source"]) ==
                  ("budget", "1000", "far", "expected")]
    assert gain == pytest.approx(published, abs=1e-14)
    assert info["observed_gain"] == pytest.approx(gain, abs=1e-14)
    integrated = np.sqrt(info["base_expected_mse"]) - np.sqrt(info["order_expected_mse"])
    assert info["integrated_gain"] == pytest.approx(integrated, abs=1e-14)
    redraws = list(_read("redraws.csv.gz"))
    assert info["redraws"] == len(redraws) == 10000
    assert [int(r["draw"]) for r in redraws] == list(range(10000))
    pairs = np.array([[float(r["base"]), float(r["order"])] for r in redraws])
    assert np.isfinite(pairs).all() and np.all(pairs >= 0)
    gains = pairs[:, 0] - pairs[:, 1]
    np.testing.assert_array_equal(gains, [float(r["gain"]) for r in redraws])
    assert info["positive"] / len(gains) == np.mean(gains > 0)
    assert info["at_least_original"] / len(gains) == np.mean(gains >= gain)
    quantiles = np.percentile(gains, [2.5, 50., 97.5])
    np.testing.assert_allclose([info[k] for k in ("low", "median", "high", "mean")],
                               [*quantiles, gains.mean()], atol=1e-14, rtol=0.)
