"""Check training order, data isolation and OOF calibration in the 065 control."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
from catboost import CatBoostClassifier
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold


@pytest.fixture
def study(monkeypatch):
    folder = Path(__file__).resolve().parents[1] / "research" / "decision065"
    monkeypatch.syspath_prepend(str(folder))
    names = ("catwide65", "cat64", "gate64")
    old = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    try:
        yield importlib.import_module("catwide65")
    finally:
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(old)


def predict_prefixes(model, x):
    return np.column_stack(
        [
            model.predict(
                x, ntree_end=n, thread_count=1, prediction_type="RawFormulaVal"
            )
            for n in (24, 48, 96)
        ]
    )


def check_optimum(z, y, coef):
    w, b = coef[:3], coef[-1]
    prior = np.array([0.25, 0.25, 0.5])
    delta = w - w.sum() * prior
    err = expit(z @ w + b) - y
    # Penalty: 4 * (||delta||^2 + (sum(w)-1)^2 + b^2).
    grad = z.T @ err + 8 * (delta - prior @ delta + w.sum() - 1)
    assert np.min(w) >= 0
    assert np.abs(np.where(w == 0, np.minimum(grad, 0), grad)).max() < 1.0e-5
    assert abs(err.sum() + 8 * b) < 1.0e-5


@pytest.mark.parametrize("p,binary", [(90, False), (224, True)])
def test_exact_four_fits_crossfitted_weights_and_predictions(
    study, monkeypatch, p, binary
):
    seed = 322
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(64, p))
    if binary:
        x = (x > 0).astype(float)
    y = (x[:, 0] + rng.normal(size=64) > 0).astype(float)
    cv = list(StratifiedKFold(3, shuffle=True, random_state=47).split(x, y))
    fitted = []
    original = CatBoostClassifier.fit

    def trace(model, pool, *args, **kwargs):
        fitted.append((model, pool.get_features(), np.asarray(pool.get_label())))
        return original(model, pool, *args, **kwargs)

    monkeypatch.setattr(CatBoostClassifier, "fit", trace)
    m = study.fit(x, y, iter(cv), seed)
    assert not m.fallback_
    assert m.fit_count_ == len(fitted) == 4
    oof = np.full((64, 3), np.nan)
    for k, (model, xx, yy) in enumerate(fitted):
        a = cv[k][0] if k < 3 else np.arange(len(y))
        np.testing.assert_array_equal(xx, x[a].astype("f4"))
        np.testing.assert_array_equal(yy, y[a])
        cfg = model.get_params()
        assert cfg["random_seed"] == seed + 8192 * k
        assert cfg["iterations"] == model.tree_count_ == 96
        assert cfg["depth"] == 3 and cfg["border_count"] == 16
        assert cfg["thread_count"] == 1 and cfg["task_type"] == "CPU"
        assert cfg["rsm"] == min(0.5, 96 / p) and cfg["learning_rate"] == 0.13
        if k < 3:
            v = cv[k][1]
            oof[v] = predict_prefixes(model, x[v])
        else:
            assert m.fitted is model
    check_optimum(oof, y, m.weights)
    fresh = rng.normal(size=(9, p))
    expected = predict_prefixes(m.fitted, fresh) @ m.weights[:3] + m.weights[3]
    np.testing.assert_allclose(
        m.decision_function(fresh), expected, rtol=0, atol=1.0e-12
    )
    with pytest.raises(ValueError):
        m.decision_function(fresh[:, :-1])


def test_constant_matrix_and_rare_class(study):
    x = np.ones((36, 128))
    rare = study.fit(x, np.arange(36) < 2, [], 48)
    assert rare.fit_count_ == 0 and rare.fallback_
    np.testing.assert_allclose(expit(rare.decision_function(x)), 2.5 / 37)
    m = study.fit(x, np.arange(36) % 2, None, 48)
    assert not m.fallback_ and m.fit_count_ == 0
    np.testing.assert_allclose(m.decision_function(x), 0, atol=1.0e-12)


def test_input_validation_before_training(study):
    x = np.zeros((36, 15))
    y = np.arange(36) // 12 == 0
    with pytest.raises(ValueError, match="seed"):
        study.fit(x, y, None, -1)
    with pytest.raises(ValueError, match="both classes"):
        study.fit(
            x,
            y,
            [
                (
                    np.flatnonzero(np.arange(36) // 12 != k),
                    np.arange(k * 12, k * 12 + 12),
                )
                for k in range(3)
            ],
            11,
        )
    with pytest.raises(ValueError, match="Three folds"):
        study.fit(x, y, [], 11)
    with pytest.raises(ValueError, match="finite"):
        study.fit(x * np.nan, y, None, 11)
