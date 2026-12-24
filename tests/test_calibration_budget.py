import copy
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.special import expit

pytest.importorskip("numba")
pytest.importorskip("xgboost")
from boostpaths import calibration_budget as study


def cfg():
    return json.loads(Path("experiments/013.json").read_text(encoding="utf-8"))


def test_noise_mechanisms_and_count_preservation():
    c = cfg()
    for world in c["worlds"]:
        train, valid, cal, test, seed, _ = study.panel(c, world, 0)
        rows = np.vstack([s.X for s in (train, valid, cal, test)])
        assert len(np.unique(rows, axis=0)) == len(rows)
        high = train.X[:, 0] > np.quantile(train.X[:, 0], c["quantile"])
        plan = study.plans(c, train.y, high, seed)
        for k, v in plan.items():
            n = 0 if k == "clean" else 110
            assert len(v) == len(set(v)) == n
        assert train.y[plan["localized"]].sum() == train.y[plan["symmetric"]].sum()
        assert high[plan["localized"]].sum() >= high[plan["symmetric"]].sum()
        assert train.y[plan["asymmetric"]].sum() > train.y[plan["symmetric"]].sum()
        uniform = study.plans(dict(c, local_weight=1), train.y, high, seed)
        np.testing.assert_array_equal(uniform["localized"], plan["symmetric"])


@pytest.mark.parametrize("kind", ["offset", "platt"])
def test_calibration_and_fallback(kind):
    x = np.arange(-3, 5, dtype=float)
    y = np.array([0, 0, 0, 0, 1, 0, 0, 1])
    a, b, fallback = study.adjustment(kind, x, y, 1)
    assert not fallback
    assert expit(a+b*x).mean() == pytest.approx(y.mean(), abs=1e-6)
    if kind == "offset":
        assert b == 1
    for v in (0, 1):
        assert study.adjustment(kind, x, np.full(len(y), v), 1.) == (0., 1., 1)
    assert study.adjustment("raw", x[:0], y[:0], 1.) == (0., 1., 0)


def test_conditions_and_reproducibility():
    c = cfg()
    c.update(seed=38740192, worlds=["interaction"], replicates=2, queries=150,
             train=200, validation=100, flips=40, budgets=[0, 9, 50], resamples=100)
    s = json.loads(Path("experiments/010.json").read_text())
    for p in s["profiles"]:
        p["rounds"] = 4
    first = study.task((c, s, "interaction", 0))
    second = study.task((c, s, "interaction", 1))
    noise, tuning, fixed, metrics = [a+b for a, b in zip(first, second, strict=True)]
    assert len(noise) == 8 and len(tuning) == 96 and len(fixed) == 16 and len(metrics) == 80
    for r in metrics:
        trials = [t for t in tuning if all(t[key] == r[key] for key in ("replicate","mechanism","method"))]
        assert min(trials, key=lambda x:x["val_loss"])["trial"] == r["trial"]
        share = next(v for v in noise if v["replicate"]==r["replicate"]
                     and v["mechanism"]==r["mechanism"])["test_area"]/c["queries"]
        assert r["expected"] == pytest.approx(share*r["inside"]+(1-share)*r["outside"])
    doc = study.summarize(c, metrics, fixed)
    target = [r for r in metrics if r["mechanism"]=="localized" and r["budget"]==50 and r["calibrator"]=="platt"]
    assert doc["primary"]["mean"] == pytest.approx(sum(
        (1 if r["method"]=="length" else -1)*r["expected"] for r in target)/2)
    with pytest.raises(ValueError, match="Duplicate"):
        study.summarize(c, metrics+[copy.copy(metrics[0])], fixed)
    with pytest.raises(ValueError, match="Incomplete"):
        study.summarize(c, metrics[:-1], fixed)
