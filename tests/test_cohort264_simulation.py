"""Independent checks for the registered synthetic design of study 264."""
import csv
from math import exp, log, sqrt
from statistics import mean, stdev

import numpy as np
import pytest

from research.cohort264 import simulation as sim


def test_fixed_cut_population_variance_and_score():
    rows = list(sim.fixed_cuts())
    assert len(rows) == len({(r["scenario"], r["adjustment"], r["k"]) for r in rows}) == 18
    for r in rows:
        k = r["k"]
        # A fair label on b rows of the same side contributes variance (b/4)^2.
        proxy = 8*((8-2*k)/4)**2
        if r["scenario"] == "shared":
            assert r["assignments"] == 256
            variance = proxy
        else:
            assert r["scenario"] == "two_blocks" and k == 4 and r["assignments"] == 65536
            variance = 16*(4/4)**2
        alpha = {"local": [1/8, 2/9, 1/2, 1., 1.][k], "global": .125, "none": 1.}[r["adjustment"]]
        assert r["proxy"] == proxy and r["raw_variance"] == variance
        assert r["alpha"] == pytest.approx(alpha)
        assert r["variance"] == pytest.approx(alpha**2*variance)
        assert r["curvature"] == pytest.approx(4*alpha)
        assert r["ratio"] == pytest.approx(alpha*variance/4)
        assert r["mean_score"] == pytest.approx(alpha**2*variance/(6+4*alpha))


def test_loss_is_expected_cross_entropy_per_unit():
    f = np.array([-.3, 1., .3, -1.])
    p = np.array([.95, .7, .4, .2])
    units = np.array([1, 0, 1, 1])
    q = [1/(1+exp(-v)) for v in f]
    loss = [-a*log(b)-(1-a)*log(1-b) for a, b in zip(p, q)]
    expected = (loss[1]+mean([loss[0], loss[2], loss[3]]))/2
    assert sim._loss(f, p, units) == pytest.approx(expected)
    assert expected != pytest.approx(mean(loss))
    assert sim._loss(0., p, units) == pytest.approx(log(2.))


def test_paired_design_and_shared_uniform(monkeypatch):
    rng = np.random.default_rng([264041, 4])
    units = np.repeat(np.arange(96), [4, 12]*48)
    stable = rng.normal(size=(96, 4))[units]
    visits = rng.normal(size=(len(units), 4))
    fresh = rng.normal(size=(384, 4))[np.repeat(np.arange(384), [4, 12]*192)]
    fresh_visits = rng.normal(size=(len(fresh), 4))
    u = rng.uniform(size=96)[units]
    threshold = np.log(u/(1-u))
    labels = [u < .5, 1.5*stable[:, 0]-stable[:, 1] > threshold,
              1.5*visits[:, 0]-visits[:, 1] > threshold]
    seen = []

    class Probe:
        levels_ = np.ones((1, 1, 15))
        intercept_ = 0.

        def __init__(self, **options):
            assert options["balance"] and options["n_estimators"] == 24
            self.adjustment = options["adjustment"]

        def fit(self, x, y, **kwargs):
            np.testing.assert_array_equal(kwargs["units"], units)
            np.testing.assert_array_equal(x, np.column_stack((stable, visits)))
            np.testing.assert_array_equal(y, labels[len(seen)//3])
            seen.append(self.adjustment)
            return self

        def decision_function(self, x):
            np.testing.assert_array_equal(x, np.column_stack((fresh, fresh_visits)))
            return np.zeros(len(x))

    monkeypatch.setattr(sim, "CohortPath", Probe)
    rows = dict(sim.trial(4))
    assert len(rows) == 9 and seen == ["local", "global", "none"]*3
    for (scenario, _), (risk, bayes, intercept, _, _) in rows.items():
        assert risk == pytest.approx(log(2.)) and risk == intercept
        if scenario == "null":
            assert bayes == risk
        else:
            assert bayes < risk


def test_short_real_run_paired_standard_errors_and_artifacts(monkeypatch):
    monkeypatch.setattr(sim, "REPEATS", 3)
    tables = sim.run()
    assert set(tables) == {"simulation.csv", "simulation_cut.csv"}
    for name, blob in tables.items():
        rows = list(csv.DictReader(blob.decode("ascii").splitlines()))
        assert len(rows) == (9 if name == "simulation.csv" else 18)
        assert {r["plan_sha256"] for r in rows} == {sim.PLAN_SHA}
    actual = [dict(sim.trial(i)) for i in range(3)]
    for row in csv.DictReader(tables["simulation.csv"].decode("ascii").splitlines()):
        key = row["scenario"], row["adjustment"]
        loss = [r[key][0] for r in actual]
        assert float(row["loss"]) == pytest.approx(mean(loss), abs=1.e-12)
        for comparator in ("global", "none"):
            delta = [r[key][0]-r[key[0], comparator][0] for r in actual]
            assert float(row["delta_"+comparator]) == pytest.approx(mean(delta), abs=1.e-12)
            assert float(row["se_delta_"+comparator]) == pytest.approx(stdev(delta)/sqrt(3), abs=1.e-12)
            assert int(row["wins_"+comparator]) == sum(d < 0 for d in delta)


def test_plan_guard_runs_before_prediction(monkeypatch):
    monkeypatch.setattr(sim, "PLAN_SHA", "invalid")
    monkeypatch.setattr(sim, "fixed_cuts", lambda: pytest.fail("Started before checking the plan"))
    with pytest.raises(ValueError, match="Changed simulation plan"):
        sim.run()
