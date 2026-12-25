"""Reconstruct 047 from archived period scores without generating future outcomes."""
import csv
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import pstdev

import numpy as np
import pytest

ROOT = Path("results/047")
SEALED = "6831ad8e51d4ad861e9f5202d09eb08b4fb627062f1facbaafebd302cb26b33d"  # 68bc062
HISTORIES = list(product(("consumer", "business", "proxy"), range(32)))
DESIGNS = list(product(("budget", "train"), (1000, 3000, 5000, 10000)))
MODELS = ("free", "conservative")
HORIZONS = ("h0", "far", "joint")
PERIODS = ("train", "within", "validation", "audit", "test", *HORIZONS)
SOURCES = {"expected": "risk", "observed": "loss"}


def _read(name, *fields):
    with (gzip.open if name.endswith(".gz") else open)(
            ROOT / name, "rt", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    data = {tuple(int(row[k]) if k in ("rep", "n") else row[k] for k in fields): row
            for row in rows}
    assert len(data) == len(rows), f"Duplicate key in {name}"
    return data


@pytest.fixture(scope="module")
def forecasts():
    if not (ROOT / "freeze.json").exists() and not Path("research/047.md").exists():
        pytest.skip("047 forecasts have not been sealed")
    seal = json.loads((ROOT / "freeze.json").read_bytes())
    assert SEALED == seal["files"]["forecasts.csv"] == sha256((ROOT / "forecasts.csv").read_bytes()).hexdigest()
    rows = _read("forecasts.csv", "world", "rep", "mode", "n", "horizon")
    assert rows.keys() == {(*k, *d, h) for k, d, h in product(HISTORIES, DESIGNS, HORIZONS)}
    for k in HISTORIES:
        for d in DESIGNS:
            far = rows[*k, *d, "far"]
            assert dict(far, horizon="joint") == rows[*k, *d, "joint"]
        for h in HORIZONS:
            assert len({(rows[*k, *d, h]["test_x"], rows[*k, *d, h]["target_x"])
                        for d in DESIGNS}) == 1
    return rows


def test_047_one_small_history_without_future_or_audit_outcomes(forecasts, monkeypatch):
    pytest.importorskip("lightgbm")
    from boostpaths import early_small as sm

    draw = sm.c.draw
    seen = []

    def historical(world, n, seed):
        assert 147_000_001 <= seed <= 147_000_005
        seen.append((n, seed - 147_000_000))
        return draw(world, n, seed)

    def forbidden(*args, **kwargs):
        pytest.fail("Outcome generation or assessment before the forecast")

    monkeypatch.setattr(sm.c, "draw", historical)
    for fn in ("futures", "probability", "evaluate"):
        monkeypatch.setattr(sm.ec, fn, forbidden)
    key = ("consumer", 0, "budget", 1000)
    rows, = sm.predict(key)
    assert seen == [(10000, 1), (800, 2), (1500, 3), (1500, 4), (1500, 5)]
    for h, row in zip(HORIZONS, rows, strict=True):
        sealed = forecasts[*key, h]
        assert row.keys() == sealed.keys()
        for col, value in row.items():
            if isinstance(value, float):
                assert value == pytest.approx(float(sealed[col]), rel=0., abs=1e-10)
            else:
                assert str(value) == sealed[col]


@pytest.fixture(scope="module")
def panel(forecasts):
    if not (ROOT / "manifest.json").exists() and not Path("research/047.md").exists():
        pytest.skip("047 outcomes have not been archived")
    identity = ("world", "rep", "mode", "n")
    metrics = _read("metrics.csv.gz", *identity, "profile", "period")
    targets = _read("targets.csv", *identity, "horizon")
    gaps = _read("gaps.csv.gz", *identity, "profile", "horizon")
    assert targets.keys() == forecasts.keys()
    assert metrics.keys() == {(*k, *d, p, r) for k, d, p, r in
                              product(HISTORIES, DESIGNS, MODELS, PERIODS)}
    assert gaps.keys() == {(*k, *d, p, h) for k, d, p, h in
                           product(HISTORIES, DESIGNS, MODELS, HORIZONS)}
    for k, period in product(HISTORIES, ("audit", "test", *HORIZONS)):
        common = [metrics[*k, *d, p, period] for d, p in product(DESIGNS, MODELS)]
        assert {int(r["rows"]) for r in common} == {2000 if period == "test" else 2400}
        assert len({(r["events"], r["ideal"]) for r in common}) == 1
    for key, target in targets.items():
        assert all(target[k] == forecasts[key][k] for k in ("test_x", "target_x", *MODELS))
    return metrics, targets, gaps


def _spreads(metrics, d, p, h, validation):
    return np.array([pstdev(float(metrics[*k, *d, p, r]["loss"])
                            for r in ("train", validation, "test", h)) for k in HISTORIES])


def _errors(metrics, forecasts, d, h, field):
    # Difference of each model's temporal changes, independent of targets.csv.
    def change(k, p):
        return (float(metrics[*k, *d, p, h][field]) - float(metrics[*k, *d, p, "test"][field]))

    target = np.array([change(k, "free") - change(k, "conservative") for k in HISTORIES])
    predictions = np.array([[float(forecasts[*k, *d, h][method]) for method in ("base", "order")]
                            for k in HISTORIES])
    return target, np.square(predictions - target[:, None])


@pytest.fixture(scope="module")
def weights():
    # One row of multiplicities for all sizes, models and scenarios of a history.
    rng = np.random.default_rng(47001)
    indices = rng.choice(32, size=(20000, 3, 32))
    counts = np.zeros((20000, 96), dtype=np.int16)
    for j in range(3):
        np.add.at(counts, (np.arange(20000)[:, None], 32*j + indices[:, j]), 1)
    assert np.all(counts.reshape(20000, 3, 32).sum(axis=2) == 32)
    return np.vstack((np.ones(96), counts)) / 96


def test_047_period_means_and_all_order_gains(panel, forecasts, weights):
    metrics, targets, gaps = panel
    means = _read("means.csv", "mode", "n", "horizon", "profile")
    gains = _read("gains.csv", "mode", "n", "horizon", "source")
    assert len(means) == len(gains) == 48
    for d, h in product(DESIGNS, HORIZONS):
        for p in MODELS:
            def column(r, field="loss"):
                return np.array([float(metrics[*k, *d, p, r][field]) for k in HISTORIES])

            T, V, E, H = map(column, ("train", "validation", "test", h))
            summary = means[*d, h, p]
            assert int(summary["within_auc_available"]) == np.isfinite(column("within", "auc")).sum()
            values = dict(train=T, validation=V, test=E, holdout=H, absolute=np.abs(H - E),
                          auc_gap=column("train", "auc") - column(h, "auc"),
                          spread=_spreads(metrics, d, p, h, "validation"),
                          spread_fixed=_spreads(metrics, d, p, h, "audit"))
            for name, a in values.items():
                if name != "spread_fixed":
                    rebuilt = [float(gaps[*k, *d, p, h][name]) for k in HISTORIES]
                    np.testing.assert_allclose(a, rebuilt, atol=1e-13, rtol=0.)
                assert float(summary[name]) == pytest.approx(a.mean(), rel=0., abs=1e-13)
        for source, field in SOURCES.items():
            target, errors = _errors(metrics, forecasts, d, h, field)
            observed = [float(targets[*k, *d, h][source]) for k in HISTORIES]
            np.testing.assert_allclose(target, observed, atol=1e-13, rtol=0.)
            base, order = np.sqrt(weights @ errors).T
            gain = base - order
            row = gains[*d, h, source]
            np.testing.assert_allclose([gain[0], *np.quantile(gain[1:], [.025, .975])],
                [float(row[k]) for k in ("gain", "low", "high")], atol=1e-13, rtol=0.)


def test_047_three_paired_effects_from_stratified_history_counts(panel, forecasts, weights):
    metrics = panel[0]
    primary = json.loads((ROOT / "summary.json").read_bytes())["primary"]

    def quantities(n):
        d = ("budget", n)
        free, conservative = (weights @ _spreads(metrics, d, p, "far", "audit") for p in MODELS)
        _, squared = _errors(metrics, forecasts, d, "far", "risk")
        base, order = np.sqrt(weights @ squared).T
        return np.stack((free, free-conservative, base-order))

    for small, large, row in zip(quantities(1000), quantities(10000), primary, strict=True):
        values = small - large
        lower, low, high = np.quantile(values[1:], [.05/3, .025, .975])
        fields = ("small", "large", "delta", "lower", "low", "high")
        np.testing.assert_allclose([small[0], large[0], values[0], lower, low, high],
                                  [row[k] for k in fields], atol=1e-13, rtol=0.)
        assert row["passed"] == int(lower > 0.)


def test_047_exploratory_sensitivity_and_mse_components(panel, forecasts):
    results = _read("exploratory.csv", "mode", "n", "horizon", "source")
    assert len(results) == 48
    for d, h, source in product(DESIGNS, HORIZONS, SOURCES):
        y, squared = _errors(panel[0], forecasts, d, h, SOURCES[source])
        row = results[*d, h, source]
        assert int(row["order_wins"]) == np.sum(squared[:, 0] > squared[:, 1])
        # Delete rows explicitly rather than subtracting an observation from the sum.
        omit = np.array([np.sqrt(np.delete(squared, i, 0).mean(axis=0))
                         for i in range(len(y))])
        gains = omit[:, 0] - omit[:, 1]
        assert [float(row[t + "_leave_one_out"]) for t in ("min", "max")] == pytest.approx(
            [min(gains), max(gains)], abs=1e-13)
        a, b = [np.array([float(forecasts[*k, *d, h][m]) for k in HISTORIES])
                for m in ("base", "order")]
        cov = np.cov([a, b, y], ddof=0)
        np.testing.assert_allclose([float(row[k]) for k in (
            "variance_term", "covariance_term", "squared_bias_term", "mse_gain")],
            [cov[0, 0] - cov[1, 1], 2 * (cov[1, 2] - cov[0, 2]),
             (a.mean()-y.mean())**2 - (b.mean()-y.mean())**2,
             (squared[:, 0] - squared[:, 1]).mean()], rtol=0., atol=1e-13)


def test_047_practical_criteria_at_smallest_budget_only(panel, forecasts, weights):
    summary = json.loads((ROOT / "summary.json").read_bytes())
    d = ("budget", 1000)
    target, pair = _errors(panel[0], forecasts, d, "far", "risk")
    order = weights @ pair[:, 1]
    tests = {(r["control"], r["criterion"]): r for r in summary["criteria"]}
    assert len(tests) == len(summary["criteria"]) == 10
    for method in ("zero", "base", "shuffle", "weighted", "plugin"):
        names = [f"shuffle{j}" for j in range(8)] if method == "shuffle" else [method]
        predictions = np.array([[float(forecasts[*k, *d, "far"][name]) for name in names]
                                for k in HISTORIES])
        control = weights @ np.mean((predictions - target[:, None])**2, axis=1)
        for label, delta in (("relative", order - .95**2 * control),
                             ("absolute", np.sqrt(order) - np.sqrt(control) + .0001)):
            row = tests[method, label]
            lower, upper = np.quantile(delta[1:], [.005, .995])
            np.testing.assert_allclose([delta[0], lower, upper],
                [row["delta"], row["lower"], row["upper"]], atol=1e-13, rtol=0.)
            assert row["passed"] == int(upper < 0.)
            assert row["excluded"] == int(lower >= 0.)
    assert summary["practical_1000"] == all(r["passed"] for r in tests.values())
    assert summary["excluded"] == any(r["excluded"] for r in tests.values())
