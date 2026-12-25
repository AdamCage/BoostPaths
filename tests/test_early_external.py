"""046 control flow on synthetic data and independent checks of archived aggregates."""
import json
from math import log, log1p
from pathlib import Path
from statistics import pstdev

import numpy as np
import pytest

pytest.importorskip("lightgbm")
from boostpaths import early_external as ex


def _decision(stage, fields):
    root = Path(f"results/{stage:03}")
    root.mkdir(parents=True, exist_ok=True)
    report = root / "summary.json"
    report.write_bytes(ex.c.encode(fields))
    digest = ex.c.digest(report, True)
    (root / "manifest.json").write_bytes(ex.c.encode(
        dict(stage=stage, files={report.name: digest})))
    return report


@pytest.fixture
def decisions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _decision(44, {"useful": False})
    _decision(45, {"transfer": False})
    monkeypatch.setattr(ex.portfolio, "load", lambda: pytest.fail("No real panel in toy tests"))
    monkeypatch.setattr(ex.portfolio, "indices", lambda: pytest.fail("No real calendar in toy tests"))
    return tmp_path / "out"


@pytest.mark.parametrize("stage,fields", [
    (44, {"useful": True}), (44, {}), (45, {"transfer": True}),
    (45, {"transfer": 0}), (45, {"transfer": "false"}), (45, {}),
])
def test_positive_or_unknown_transfer_stops_before_access(decisions, stage, fields):
    _decision(stage, fields)
    with pytest.raises(ValueError, match="baselines alone"):
        ex.run(decisions, "run", 1)
    with pytest.raises(ValueError, match="baselines alone"):
        ex.job(ex.KEYS[0])


def test_no_unsealed_or_modified_summary(decisions):
    report = _decision(45, {"transfer": True})
    report.write_bytes(ex.c.encode({"transfer": False}))
    with pytest.raises(ValueError, match="manifest"):
        ex.job(ex.KEYS[1])
    report.unlink()
    with pytest.raises(ValueError, match="no completed decision"):
        ex.run(decisions, "run", 2)


def _toy(monkeypatch):
    # Unequal cohort sizes distinguish series weighting from pooling.
    rng = np.random.default_rng(814)
    split = {"A": {}, "B": {}}
    n = 0
    for series, size in (("A", 144), ("B", 208)):
        for role in ex.ROLES:
            split[series][role] = np.arange(n, n + size, dtype="<i8")
            n += size
    X = rng.normal(size=(n, 4))
    y = (X[:, 0] + 1.7 * rng.normal(size=n) > 0).astype(np.int8)
    for role in ex.HORIZONS:
        idx = split["B"][role]
        y[idx] = 0
        y[idx[:16]] = 1
    arrays = [rows for window in split.values() for rows in window.values()]
    monkeypatch.setattr(ex, "SPLIT_SHA256", ex.portfolio.sba._digest(arrays))
    monkeypatch.setattr(ex.portfolio, "indices", lambda: split)
    monkeypatch.setattr(ex.portfolio, "load", lambda: (X, y, None, None))
    return split, X, y


def test_reject_changed_indices_before_fitting(decisions, monkeypatch):
    split, _, _ = _toy(monkeypatch)
    split["B"]["train"][0] = split["B"]["test"][0]
    monkeypatch.setattr(ex.ec, "fit", lambda *args: pytest.fail("Unexpected fit"))
    with pytest.raises(ValueError, match="calendar"):
        ex.job(ex.KEYS[0])


def test_toy_archive_fixed_seeds_and_observed_changes(decisions, monkeypatch):
    split, X, y = _toy(monkeypatch)
    seeds = []
    fit = ex.ec.fit

    def checked_fit(blocks, seed):
        series = ("A", "B")[len(seeds)]
        seeds.append(seed)
        assert set(blocks) == {"train", "tune", "cal"}
        for role, block in blocks.items():
            idx = split[series][role]
            np.testing.assert_array_equal(block.X, X[idx])
            np.testing.assert_array_equal(block.y, y[idx])
            assert block.p is None
        return fit(blocks, seed)

    monkeypatch.setattr(ex.ec, "fit", checked_fit)
    monkeypatch.setattr(ex.arc, "parallel", lambda f, keys, jobs: [f(k) for k in keys])
    monkeypatch.setattr(ex.arc, "inputs", lambda stage, modules, extras: {})
    ex.run(decisions, "run", 1)
    assert seeds == [146000000, 146000100]
    monkeypatch.setattr(ex.portfolio, "load", lambda: pytest.fail("Verify must use aggregates only"))
    ex.run(decisions, "verify", 1)
    manifest = json.loads((decisions / "manifest.json").read_bytes())
    assert manifest["stage"] == 46
    assert set(manifest["files"]) == {*ex.ev.FILES, "means.csv", "summary.json"}
    report = json.loads((decisions / "summary.json").read_bytes())
    assert report["exploratory"] and report["primary"] == "far"
    assert report["below_minimum"] == [
        dict(series="B", period=h, events=16, minimum=20) for h in ex.HORIZONS]
    assert report["series"] == {"A": {"rep": 0, "seed": seeds[0]}, "B": {"rep": 1, "seed": seeds[1]}}
    means = {(r["series"], r["horizon"], r["method"]): r
             for r in ex.c.table(decisions / "means.csv")}
    assert len(means) == 3 * 2 * 7
    for h in ex.HORIZONS:
        for m in ex.ev.METHODS:
            a, b, avg = [means[s, h, m] for s in ("A", "B", "mean")]
            for name in avg:
                if name not in ("series", "method", "horizon"):
                    assert float(avg[name]) == pytest.approx((float(a[name]) + float(b[name])) / 2)
            for row in (a, b):
                future = float(row["H_loss"]) - float(row["E_loss"])
                assert float(row["harm"]) == max(0., future)
                assert float(row["absolute"]) == abs(future)
                assert float(row["worst"]) == max(float(row[f"{code}_loss"]) for code in "TVEH")
                if m == "constant":
                    assert float(row["collapsed"]) == 1 and float(row["H_auc"]) == .5
        for s in ("A", "B", "mean"):
            for scale in ex.ec.SCALES:
                free, careful = (means[s, h, f"{p}_{scale}"] for p in ex.ec.PROFILES)
                relative = report["R"][s][h][scale]
                test = float(free["E_loss"]) - float(careful["E_loss"])
                holdout = float(free["H_loss"]) - float(careful["H_loss"])
                assert relative["test"] == pytest.approx(test)
                assert relative["holdout"] == pytest.approx(holdout)
                assert relative["R"] == pytest.approx(holdout - test)
                assert relative["R"] == pytest.approx(relative["free_change"] -
                                                       relative["conservative_change"])
            contrasts = report["comparisons"][s][h]
            assert len(contrasts) == 5
            assert contrasts["conservative_slope_minus_free_slope"]["holdout"] == pytest.approx(
                -report["R"][s][h]["slope"]["holdout"])
    assert report["drift"]["mean"]["test"]["n"] == 176


ROOT = Path("results/046")


def test_archived_grid_and_required_inputs(monkeypatch):
    monkeypatch.setattr(ex.portfolio, "load", lambda: pytest.fail("Raw data requested"))
    monkeypatch.setattr(ex.ec, "fit", lambda *args: pytest.fail("Unexpected training"))
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    assert manifest["stage"] == 46 and manifest["inputs"] == ex.inputs()
    assert set(manifest["files"]) == {*ex.ev.FILES, "means.csv", "summary.json"}
    for path, digest in manifest["files"].items():
        assert ex.c.digest(ROOT / path, True) == digest
    models = ex.c.table(ROOT / "models.csv")
    grid = ex.c.table(ROOT / "validation.csv.gz")
    assert len(models) == 4 and len(grid) == 128
    assert {(r["world"], r["rep"], r["profile"]) for r in models} == {
        ("sba504", rep, p) for rep in ("0", "1") for p in ("free", "conservative")}
    for model in models:
        rows = [r for r in grid if all(r[k] == model[k] for k in ("world", "rep", "profile"))]
        assert [(int(r["start"]), int(r["length"])) for r in rows] == [
            (j, t) for j in range(8) for t in (20, 40, 60, 80)]
        best = min(rows, key=lambda r: float(r["loss"]))
        assert best["start"] == model["start"] and best["actual"] == model["length"]
        assert best["loss"] == model["loss"] and best["chosen_start"] == best["chosen_length"] == "1"
        assert .05 <= float(model["b"]) <= 10
    for name, data in ex.analyze(ROOT).items():
        assert data == (ROOT / name).read_bytes()


def test_archived_effects_rebuilt_from_period_scores():
    summary = json.loads((ROOT / "summary.json").read_bytes())
    assert summary["series"] == {"A": {"rep": 0, "seed": 146000000},
                                 "B": {"rep": 1, "seed": 146000100}}
    assert summary["primary"] == "far" and summary["exploratory"]
    assert summary["below_minimum"] == [
        dict(series="B", period=h, events=16, minimum=20) for h in ("near", "far")]
    assert summary["panel_sha256"] == ex.portfolio.PANEL_SHA256
    assert summary["split_sha256"] == ex.SPLIT_SHA256
    drift = {(r["rep"], r["period"]): r for r in ex.c.table(ROOT / "drift.csv")}
    assert len(drift) == 16
    assert sum(int(r["n"]) for r in drift.values()) == 111661
    assert sum(int(r["events"]) for r in drift.values()) == 3873
    periods = {(r["rep"], r["method"], r["period"]): r
               for r in ex.c.table(ROOT / "metrics.csv.gz")}
    means = {(r["series"], r["method"], r["horizon"]): r for r in ex.c.table(ROOT / "means.csv")}
    assert len(periods) == 84 and len(means) == 42
    for rep, series in (("0", "A"), ("1", "B")):
        cal = drift[rep, "cal"]
        constant = int(cal["events"]) / int(cal["n"])
        for horizon in ("near", "far"):
            for method in ex.ev.METHODS:
                row = means[series, method, horizon]
                loss = []
                auc = []
                for period in ("train", "validation", "test", horizon):
                    d = drift[rep, period]
                    rate = int(d["events"]) / int(d["n"])
                    score = periods[rep, method, period]
                    assert float(score["rate"]) == rate
                    assert float(score["calibration"]) == float(score["predicted"]) - rate
                    loss.append(float(score["loss"]))
                    auc.append(float(score["auc"]))
                    assert float(score["gini"]) == 2 * auc[-1] - 1
                    if method == "constant":
                        expected = -rate * log(constant) - (1 - rate) * log1p(-constant)
                        assert loss[-1] == pytest.approx(expected, abs=1e-14)
                        assert auc[-1] == .5 and float(score["slope"]) == 0
                    else:
                        raw = method.split("_")[0] + "_raw"
                        assert auc[-1] == float(periods[rep, raw, period]["auc"])
                delta = loss[-1] - loss[-2]
                assert int(float(row["collapsed"])) == int(method == "constant")
                assert float(row["future"]) == delta
                assert float(row["absolute"]) == abs(delta)
                assert float(row["harm"]) == max(0., delta)
                assert float(row["auc_loss"]) == max(0., auc[-2] - auc[-1])
                assert float(row["spread"]) == pytest.approx(pstdev(loss), abs=1e-14)
                assert float(row["auc_spread"]) == pytest.approx(pstdev(auc), abs=1e-14)
                assert float(row["worst"]) == max(loss)
            for scale in ("raw", "offset", "slope"):
                free, careful = "free_" + scale, "conservative_" + scale
                test, holdout = [float(periods[rep, free, p]["loss"]) -
                                 float(periods[rep, careful, p]["loss"])
                                 for p in ("test", horizon)]
                relative = summary["R"][series][horizon][scale]
                assert (relative["test"], relative["holdout"], relative["R"]) == (
                    test, holdout, holdout - test)
    for horizon in ("near", "far"):
        for scale in ("raw", "offset", "slope"):
            r = [summary["R"][s][horizon][scale]["R"] for s in ("A", "B", "mean")]
            assert r[2] == (r[0] + r[1]) / 2
        for method in ex.ev.METHODS:
            a, b, avg = [means[s, method, horizon] for s in ("A", "B", "mean")]
            for field in set(avg) - {"series", "method", "horizon"}:
                assert float(avg[field]) == (float(a[field]) + float(b[field])) / 2
