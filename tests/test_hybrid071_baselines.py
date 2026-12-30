"""071. Check validation prefixes and full refits against native predictions."""

import json

import numpy as np
import pytest

pytest.importorskip("lightgbm")
xgb = pytest.importorskip("xgboost")

from research.hybrid071 import baselines as b


def _prob(name, model, X, rounds):
    if name == "catboost":
        return model.predict_proba(X, ntree_end=rounds, thread_count=1)[:, 1]
    if name == "lightgbm":
        return model.predict(X, num_iteration=rounds, num_threads=1)
    return model.predict(xgb.DMatrix(X, nthread=1), iteration_range=(0, rounds))


@pytest.mark.parametrize("name", ["catboost", "lightgbm", "xgboost"])
def test_tuning_and_full_refit(name, monkeypatch):
    # Fit a full path without early stopping and replay each prefix independently.
    monkeypatch.setattr(b, "MAX_ROUNDS", 12)
    rng = np.random.default_rng(7107)
    X = rng.normal(size=(192, 5))
    y = (X[:, 0] + rng.normal(size=len(X)) > 0).astype(int)
    train, val = np.split(rng.permutation(len(X)), [144])
    model, diag = b.fit_baseline(name, X, y, train, val, 73)
    assert json.loads(json.dumps(diag, allow_nan=False)) == diag
    assert len(diag["trials"]) == 2
    for trial in diag["trials"]:
        native, _ = b._train(name, trial["params"], X[train], y[train], b.MAX_ROUNDS)
        losses = []
        for t in range(1, b.MAX_ROUNDS + 1):
            p = _prob(name, native, X[val], t)
            losses.append(-np.log(np.where(y[val], p, 1 - p)).mean())
        assert trial["evaluated"] == b.MAX_ROUNDS
        assert trial["rounds"] == 1 + np.argmin(losses)
        assert trial["val_loss"] == pytest.approx(min(losses), abs=3e-7)
    best = min(diag["trials"], key=lambda row: row["val_loss"])
    assert diag["config"] == best["config"]
    assert diag["rounds"] == best["rounds"]
    assert diag["val_loss"] == best["val_loss"]

    native, _ = b._train(name, best["params"], X, y, diag["rounds"])
    expected = _prob(name, native, X, diag["rounds"])
    actual = model.predict_proba(X)
    assert actual.shape == (len(y), 2)
    np.testing.assert_allclose(actual[:, 1], expected, atol=1e-7)
    np.testing.assert_allclose(actual.sum(axis=1), 1.0, atol=1e-7)


@pytest.mark.parametrize("name", ["catboost", "lightgbm", "xgboost"])
def test_fast_mode_early_stop(name, monkeypatch):
    # Reversed validation signal makes the first round optimal.
    monkeypatch.setattr(b, "PATIENCE", 5)
    X = np.tile([[0.0], [1.0]], (48, 1))
    y = X[:, 0].astype(int)
    y[64:] = 1 - y[64:]
    _, diag = b.fit_baseline(name, X, y, np.arange(64), np.arange(64, 96), 3, fast=True)
    assert len(diag["trials"]) == 1
    assert diag["trials"][0]["evaluated"] == 1 + b.PATIENCE
    assert diag["config"] == 0
    assert diag["rounds"] == 1


@pytest.mark.parametrize("val", [[1, 3], [3], [2, 2], [-1, 2], [2.0, 3.0]])
def test_bad_partition(val):
    with pytest.raises(ValueError, match="disjoint"):
        b.fit_baseline("catboost", np.arange(4)[:, None], [0, 1, 1, 0], [0, 1], val, 1)
