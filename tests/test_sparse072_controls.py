"""072. Check both fitted paths against independently evaluated native outputs."""
import json

import numpy as np
import pytest
from scipy.special import expit, logit

pytest.importorskip("lightgbm")
xgb = pytest.importorskip("xgboost")

from boostpaths.pathcontrast import path_weights
from research.hybrid071.baselines import _configs, _train
from research.sparse072 import controls


NAMES = ("catboost", "lightgbm", "xgboost")


def _data():
    rng = np.random.default_rng(72044)
    X = rng.normal(size=(192, 7))
    y = (X[:, 0] + X[:, 1] * X[:, 2] + rng.normal(size=len(X)) > 0).astype(int)
    train, val = np.split(rng.permutation(len(X)), [144])
    return X, y, train, val, rng.normal(size=(51, X.shape[1]))


def _raw(name, model, query):
    if name == "catboost":
        return logit(model.predict_proba(query, thread_count=1)[:, 1])
    if name == "lightgbm":
        return logit(model.predict(query, num_threads=1))
    return model.predict(xgb.DMatrix(query, nthread=1), output_margin=True).astype(float)


@pytest.mark.parametrize("name", NAMES)
def test_common_selection_and_full_refit(name, monkeypatch):
    X, y, train, val, query = _data()
    monkeypatch.setattr(controls, "MAX_ROUNDS", 12)
    model, details = controls.fit_control(name, X, y, train, val, 73)
    assert json.loads(json.dumps(details, allow_nan=False)) == details
    configs = _configs(name, len(train), 73)
    curves = [
        np.array(_train(name, params, X[train], y[train], 12, (X[val], y[val]))[1])
        for params in configs
    ]
    rounds, weights = path_weights(curves, len(val))
    assert details["evaluated"] == [12, 12]
    np.testing.assert_array_equal(details["rounds"], rounds)
    np.testing.assert_allclose(details["weights"], weights)
    np.testing.assert_allclose(details["min_loss"], [c.min() for c in curves])
    np.testing.assert_array_equal(details["best_rounds"], [c.argmin() + 1 for c in curves])
    parts = [
        _raw(name, _train(name, params, X, y, int(n))[0], query)
        for params, n in zip(configs, rounds, strict=True)
    ]
    expected = weights @ np.asarray(parts)
    np.testing.assert_allclose(model.decision_function(query), expected, atol=1e-13, rtol=0)
    actual = model.predict_proba(query)
    assert actual.shape == (len(query), 2)
    np.testing.assert_allclose(actual[:, 1], expit(expected), atol=1e-13, rtol=0)
    np.testing.assert_allclose(actual.sum(axis=1), 1.0, atol=1e-15, rtol=0)


@pytest.mark.parametrize("name", NAMES)
def test_blend_logits_before_sigmoid(name, monkeypatch):
    X, y, train, val, query = _data()
    monkeypatch.setattr(controls, "MAX_ROUNDS", 16)

    def forced(curves, size):
        assert size == len(val) and [len(c) for c in curves] == [16, 16]
        return np.array([3, 16]), np.array([0.3, 0.7])

    monkeypatch.setattr(controls, "path_weights", forced)
    model, details = controls.fit_control(name, X, y, train, val, 73)
    assert details["rounds"] == [3, 16]
    assert details["weights"] == [0.3, 0.7]
    a, b = [_raw(name, native, query) for native in model.models]
    p = model.predict_proba(query)[:, 1]
    np.testing.assert_allclose(p, expit(0.3 * a + 0.7 * b), rtol=0, atol=1e-13)
    assert np.max(np.abs(p - (0.3 * expit(a) + 0.7 * expit(b)))) > 1e-6


def test_reject_split_overlap():
    X, y, train, val, _ = _data()
    val[0] = train[0]
    with pytest.raises(ValueError, match="disjoint"):
        controls.fit_control("catboost", X, y, train, val, 73)
