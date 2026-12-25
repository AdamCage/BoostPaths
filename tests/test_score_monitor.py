"""Check the two-booster interface against the immutable 050 ledger."""
import gzip
import csv

import numpy as np
import pytest

pytest.importorskip("lightgbm")
from threadpoolctl import threadpool_limits

from boostpaths import early_core as ec, factorial_core as fc
from boostpaths.score_monitor import Score, forecast_change


@pytest.fixture(scope="module")
def demo():
    key = ("consumer", 0)
    with threadpool_limits(limits=1):
        history = fc.past(50, key)
        _, _, _, fits = next(fc.variants(50, key, history))
        scores = [Score(c.model, c.trees, *c.params["slope"]) for c in ec.chosen(fits).values()]
        cohort = fc.prefix(history["validation"], 150)
        new = ec.new_x(fc.seed(50, key), blind=True)
    return scores, cohort.X, cohort.y, new["test"], new["far"]


def test_two_frozen_boosters_match_full_design(demo, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Forecast requested future outcomes or training")
    for f in ("futures", "probability", "fit", "calibrate"):
        monkeypatch.setattr(ec, f, forbidden)
    scores, x, y, e, h = demo
    with threadpool_limits(limits=1):
        result = forecast_change(*scores, x, y, e, h, include_quadratic=True)
    with gzip.open("results/050/forecasts.csv.gz", "rt") as f:
        r = next(r for r in csv.DictReader(f) if r["world"] == "consumer" and
                 r["rep"] == "0" and r["horizon"] == "far")
    assert set(result) == {"compact", "path", "plugin", "ensemble"}
    for m, z in result.items():
        assert z["delta_main"] == pytest.approx(float(r["M_"+m]), abs=1.e-10, rel=0.)
        assert z["delta_relative"] == pytest.approx(float(r["R_"+m]), abs=1.e-10, rel=0.)


def test_same_predictions_for_the_same_cohort(demo):
    scores, x, y, e, _ = demo
    result = forecast_change(*scores, x, np.zeros_like(y), e, e.copy())
    assert set(result) == {"compact", "path"}
    assert all(v == 0 for row in result.values() for v in row.values())


def test_bad_inputs(demo):
    scores, x, y, e, h = demo
    with pytest.raises(ValueError):
        forecast_change(*scores, x, y, e, h[:, :-1])
    with pytest.raises(ValueError):
        forecast_change(*scores, x, y + 2, e, h)
    for bad in (0, -1, 2000):
        with pytest.raises(ValueError):
            Score(scores[0].model, bad)
    with pytest.raises(ValueError):
        Score(scores[0].model, 1, slope=-1)
