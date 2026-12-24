import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("numba")
pytest.importorskip("xgboost")
from boostpaths import cycle3, intervention as iv, trial_metrics as tm


def config(name):
    return json.loads(Path("experiments", name+".json").read_text(encoding="utf-8"))


def test_nested_and_all_rare_rows_kept_out_of_validation():
    c = config("011")
    panels = [iv.load_panel(c, k) for k in iv.design(c)[:3]]
    for n, data in zip(c["n_high"], panels, strict=True):
        assert data.high.sum() == n == data.high[data.learn].sum()
        assert len(data.valid) == 600
        assert set(data.valid).isdisjoint(data.learn)
        np.testing.assert_array_equal(data.valid, panels[0].valid)
        np.testing.assert_array_equal(data.X[data.valid], panels[0].X[data.valid])
        np.testing.assert_array_equal(data.test, panels[0].test)
        np.testing.assert_array_equal(data.copies, panels[0].copies)
        np.testing.assert_array_equal(data.X[:, 2:], panels[0].X[:, 2:])
        assert np.all(np.diff(np.stack([s.p for s in data.grid]), axis=0)>0)
    assert np.all(panels[1].high <= panels[2].high)


def test_noise_only_on_learning_labels():
    c = config("010")
    a, b = [iv.load_panel(c, k) for k in iv.design(c)[:2]]
    np.testing.assert_array_equal(a.X, b.X)
    np.testing.assert_array_equal(a.test, b.test)
    np.testing.assert_array_equal(a.labels, b.labels)
    assert np.sum(a.y != b.y) == .2*len(a.learn)
    np.testing.assert_array_equal(a.y[a.valid], b.y[b.valid])


def test_no_public_duplicate_queries():
    c = config("010")
    for d in c["datasets"]:
        panel = iv.load_panel(c, (d, 0, 0))
        assert set(map(tuple, panel.X)).isdisjoint(map(tuple, panel.test))


def test_external_dropout_active():
    c = config("010")
    data = iv.load_panel(c, ("linear", 0, 0))
    outputs = []
    for method in ("xgb", "dart"):
        model = iv.fit(c, method, 2, data.X, data.y, data.high, data.seed)
        first = iv.predict(model, data.test)
        np.testing.assert_array_equal(first, iv.predict(model, data.test))
        outputs.append(first)
    assert not np.array_equal(*outputs)


@pytest.mark.parametrize("name", ["010", "011"])
def test_scoring_recovers_trials(name):
    c = config(name)
    c.update(seed=48042, train=180, validation=40, queries=32, synthetic_queries=32, refits=3)
    for p in c["profiles"]:
        p["rounds"] = 5
    k = iv.design(c)[1]
    result = iv.compute(c, k)
    tuning, scores = tm.evaluate(c, k, result)
    assert len(tuning) == 6*len(scores) == 6*len(c["methods"])
    for row in scores:
        assert row["trial"] == min((t["val_loss"], t["trial"]) for t in tuning
                                   if t["method"] == row["method"])[1]
    result["validation"][1, 0, 0] = np.nan
    with pytest.raises(ValueError):
        tm.evaluate(c, k, result)


def test_metrics_constant_logit():
    y = np.array([0, 0, 0, 1])
    raw = np.zeros(4)
    assert iv.loss(y, raw) == pytest.approx(np.log(2))
    assert iv.calibration(y, raw) == pytest.approx(.25)
