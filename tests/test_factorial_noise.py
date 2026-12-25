"""049. Exact enumeration of a small conditional experiment. No panel or model fits."""
from itertools import product

import numpy as np
import pytest

pytest.importorskip("lightgbm")
from boostpaths import early_diagnostics as diag
from boostpaths.factorial_noise import decompose


@pytest.fixture
def case():
    # One constant feature and two linearly dependent features.
    x = np.array([-2., 0., 1., -1., 4.])
    X = np.column_stack((x, np.ones_like(x), x**2, 2*x + 1))
    z = np.array([[-5., 1.], [2., .8], [.4, -.1], [-1., -2.], [1., -3.]])
    return dict(features=X, shift=np.array([.8, 0., -1., 1.6]), logits=z,
                y=np.array([0, 1, 0, 0, 1]), p=np.array([.07, .82, .39, .21, .58]),
                target=-.137)


def _direct_weights(X, shift, penalty):
    """Fit each unit response by augmented least squares with a free intercept."""
    n, k = X.shape
    scale = X.std(axis=0)
    scale[scale <= 1e-12] = 1.
    design = np.column_stack((np.ones(n), (X - X.mean(axis=0)) / scale))
    augmented = np.vstack((design, np.sqrt(penalty*n) * np.eye(k+1)[1:]))
    responses = np.vstack((np.eye(n), np.zeros((k, n))))
    coefficients = np.linalg.lstsq(augmented, responses, rcond=None)[0]
    return np.r_[0., shift / scale] @ coefficients


@pytest.mark.parametrize("penalty", [.05, .5])
def test_all_binary_diagnostic_outcomes(case, penalty):
    X, shift, z, p, R = (case[k] for k in ("features", "shift", "logits", "p", "target"))
    weights = _direct_weights(X, shift, penalty)
    labels = np.array(list(product((0, 1), repeat=len(p))))
    masses = np.prod(np.where(labels, p, 1-p), axis=1)
    assert masses.sum() == pytest.approx(1.)
    # Compute losses separately to avoid using the conditional difference identity.
    losses = np.logaddexp(0., (1 - 2*labels[:, :, None]) * z)
    predictions = (losses[:, :, 0] - losses[:, :, 1]) @ weights
    oracle = masses @ predictions
    variance = masses @ (predictions - oracle)**2
    mse = masses @ (predictions - R)**2
    assert variance > 0. and (oracle - R)**2 > 0.
    for y, pred in zip(labels, predictions, strict=True):
        actual = decompose(**dict(case, y=y), penalty=penalty)
        expected = dict(prediction=pred, oracle=oracle, variance=variance, squared_bias=(oracle-R)**2,
                        expected_mse=mse, observed_mse=(pred-R)**2, weight_norm=np.linalg.norm(weights))
        assert actual == pytest.approx(expected, rel=0., abs=1e-13)
        assert actual["expected_mse"] == actual["variance"] + actual["squared_bias"]


def test_default_matches_original_ridge_including_near_constant_columns(case):
    X, shift, z = (case[k] for k in ("features", "shift", "logits"))
    X = np.column_stack((X, X[:, 0]*1e-14, X[:, 0]**3))
    shift = np.r_[shift, 1e-13, -.3]
    actual = decompose(**dict(case, features=X, shift=shift))
    for field, response in (("prediction", case["y"]), ("oracle", case["p"])):
        expected, = diag.ridge_delta(X, diag.conditional(z, response), shift[None, :])
        assert actual[field] == pytest.approx(expected, rel=0., abs=1e-13)


def test_shift_sign_zero_shift_and_fixed_target(case):
    a = decompose(**case)
    b = decompose(**dict(case, shift=-case["shift"], target=-case["target"]))
    assert b == pytest.approx(dict(a, prediction=-a["prediction"], oracle=-a["oracle"]))
    fixed = decompose(**dict(case, p=case["y"], target=.3))
    assert fixed["prediction"] == a["prediction"] == fixed["oracle"]
    assert fixed["variance"] == 0.
    assert fixed["expected_mse"] == fixed["observed_mse"] == fixed["squared_bias"]
    zero = decompose(**dict(case, shift=np.zeros(4)))
    assert zero["prediction"] == zero["oracle"] == zero["variance"] == zero["weight_norm"] == 0.
    assert zero["expected_mse"] == zero["observed_mse"] == case["target"]**2


def test_identical_models_have_no_label_noise_even_with_nonzero_weights(case):
    same = np.repeat(case["logits"][:, :1], 2, axis=1)
    result = decompose(**dict(case, logits=same, target=0.))
    assert result.pop("weight_norm") > 0.
    assert set(result.values()) == {0.}


@pytest.mark.parametrize("change", [
    dict(shift=np.zeros((1, 4))), dict(features=np.empty((0, 4))),
    dict(logits=np.zeros((2, 5))), dict(p=np.zeros((5, 1))), dict(y=np.zeros(4)),
    dict(p=[.5, 0., 1., .2, 1.01]), dict(y=[0, 0, .5, 1, 1]),
    dict(target=np.nan), dict(target=[0.]), dict(penalty=0.), dict(penalty=-.5),
])
def test_invalid_inputs_do_not_broadcast(case, change):
    with pytest.raises(ValueError):
        decompose(**dict(case, **change))
