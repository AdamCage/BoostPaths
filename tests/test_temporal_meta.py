import numpy as np
import pytest

pytest.importorskip("lightgbm")
from boostpaths.temporal_meta import predict_fold


def test_holdout_labels_and_neighbours_do_not_enter_single_prediction():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(64,5))
    X[:30,2] = 4.
    y = rng.uniform(size=64)
    mask = np.arange(64) >= 30
    score = predict_fold(X,y,mask)
    y[mask] += 300
    X[31:] = 2.e6
    X[30,2] += 15.
    assert predict_fold(X,y,mask)[0] == score[0]


def test_constant_predictors_and_nonnegative_output():
    y = np.linspace(.1,2.,18)
    mask = np.arange(18)>9
    s = predict_fold(np.ones((18,2)),y,mask)
    np.testing.assert_allclose(s, y[~mask].mean())
    x = y[:,None].copy()
    x[mask] *= -1.e3
    assert (predict_fold(x,y,mask) == 0.).all()
