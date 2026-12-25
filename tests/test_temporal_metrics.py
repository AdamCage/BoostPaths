"""Numerical checks for temporal metrics. No predictive estimator is trained."""
import numpy as np
import pytest
from scipy.optimize import brentq, minimize
from scipy.special import expit
from scipy.stats import ks_2samp
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from boostpaths.temporal_metrics import _cuts, drift, gaps, metrics


@pytest.mark.parametrize("rate", [.1, .5, .8])
@pytest.mark.parametrize("ties", [False, True])
def test_sklearn_reference_and_independent_calibration_objective(rate, ties):
    rng = np.random.default_rng(746)
    z = rng.normal(size=543)
    if ties:
        z = np.round(z, 1)
    y = (rng.random(len(z)) < expit(np.log(rate/(1-rate)) + .7*z)).astype(int)
    result = metrics(y, z)
    p = expit(z)
    assert set(result) == {"loss", "auc", "gini", "brier", "calibration", "slope",
                           "rate", "predicted"}
    assert all(type(v) is float and np.isfinite(v) for v in result.values())
    assert result["loss"] == pytest.approx(log_loss(y, p), abs=1e-14)
    assert result["auc"] == pytest.approx(roc_auc_score(y, z), abs=1e-14)
    assert result["gini"] == pytest.approx(2*roc_auc_score(y, z)-1, abs=1e-14)
    assert result["brier"] == pytest.approx(brier_score_loss(y, p), abs=1e-14)
    assert result["predicted"] == pytest.approx(p.mean())
    assert result["rate"] == pytest.approx(y.mean())
    assert result["calibration"] == pytest.approx((p-y).mean(), abs=1e-14)

    def objective(params):
        a, b = params
        return log_loss(y, expit(a+b*z)) + 1e-6 * b*b/2

    # Independent optimisation of the same diagnostic with sklearn's loss.
    reference = minimize(objective, [0., 0.], method="Nelder-Mead",
                         options=dict(xatol=1e-9, fatol=1e-12))
    assert reference.success
    assert result["slope"] == pytest.approx(reference.x[1], abs=2e-7)
    assert metrics(y, z+9.)["slope"] == pytest.approx(result["slope"], abs=1e-11)
    assert metrics(np.tile(y, 3), np.tile(z, 3))["slope"] == pytest.approx(
        result["slope"], abs=1e-11)


def test_ties_and_constant_predictions():
    # A positive tied with a negative receives half a concordant pair.
    result = metrics([1, 0, 0, 1], [1., 1., 0., 2.])
    assert result["auc"] == .875
    result = metrics([0, 0, 1], [2., 2., 2.])
    assert result["auc"] == .5 and result["gini"] == result["slope"] == 0.
    assert result["calibration"] > 0.


@pytest.mark.parametrize("size", [.01, 1., 1000.])
def test_separated_logits_and_stability(size):
    # Symmetric pairs give intercept zero and one scalar stationarity equation.
    target = brentq(lambda b: size*expit(-size*b) - 1e-6*b, 0., 10000.)
    y = [0, 1]
    correct = metrics(y, [-size, size])
    reversed_scores = metrics(y, [size, -size])
    assert correct["slope"] == pytest.approx(target, abs=1e-9)
    assert reversed_scores["slope"] == pytest.approx(-target, abs=1e-9)
    assert correct["auc"] == 1. and reversed_scores["auc"] == 0.
    assert reversed_scores["loss"] == pytest.approx(size+correct["loss"])
    assert all(np.isfinite(list(correct.values())))


def test_rare_event_and_extreme_outlier():
    z = np.linspace(-1., 1., 500)
    y = np.zeros(500)
    y[-1] = 1.
    z[-1] = 1000.
    b = metrics(y, z)["slope"]
    a = brentq(lambda x: expit(x+b*z).sum()-1., -1000., 1000.)
    assert abs(np.mean((expit(a+b*z)-y)*z)+1e-6*b) < 1e-12


@pytest.mark.parametrize("y,z", [
    ([], []), ([0], [1.]), ([1, 1], [1., 1.]), ([1, 0], [1.]),
    ([0, 1, 2], [1., 2., 3.]), ([0, 1], [np.nan, 0.]), ([1, 0], [np.inf, 0.]),
    ([0, np.nan], [1., 0.]), ([[0], [1]], [[0.], [1.]]),
])
def test_invalid_scores(y, z):
    with pytest.raises(ValueError):
        metrics(y, z)


def test_four_periods_and_signed_gaps():
    losses = [.52, .45, .73, .63]
    result = gaps(losses)
    assert all(type(v) is float for v in result.values())
    assert result == pytest.approx(dict(fit=-.07, future=-.10, total=.11, spread=np.std(losses),
                                        span=.28, worst=.73))
    assert gaps([1.]*4) == dict(fit=0., future=0., total=0., spread=0., span=0., worst=1.)
    for bad in ([1., 2., 3.], [0., 1., np.nan, 1.], [[1., 2.], [3., 4.]]):
        with pytest.raises(ValueError):
            gaps(bad)


def test_drift_ks_matches_two_sample_statistic_with_ties():
    rng = np.random.default_rng(1098)
    A = np.column_stack((rng.normal(size=257), rng.integers(5, size=257), np.ones(257)))
    B = np.column_stack((rng.normal(.3, size=153), rng.integers(6, size=153), np.ones(153)))
    ks = [ks_2samp(u, v).statistic for u, v in zip(A.T, B.T, strict=True)]
    result = drift(A, B)
    assert all(type(v) is float and np.isfinite(v) for v in result.values())
    assert result["ks_mean"] == pytest.approx(np.mean(ks))
    assert result["ks_max"] == pytest.approx(max(ks))
    assert result["psi_max"] >= result["psi_mean"] > 0.
    assert drift(A, np.tile(A[::-1], (3, 1))) == dict(psi_mean=0., psi_max=0.,
                                                      ks_mean=0., ks_max=0.)


def test_psi_training_bins_do_not_merge_rare_binary_values():
    A = np.array([0]*99 + [1])[:, None]
    B = np.array([0, 1])[:, None]
    # Both samples have empty lower and upper overflow bins.
    expected = (.49*np.log(.99/.5) + .49*np.log(.5/.01)) / (1. + 2e-6)
    result = drift(A, B)
    assert result["psi_mean"] == result["psi_max"] == pytest.approx(expected)
    assert result["ks_mean"] == result["ks_max"] == .49


def test_constant_training_column_has_two_outside_bins():
    A = np.ones((8, 1))
    B = np.array([[0.], [1.], [2.]])
    p = np.array([1e-6, 1., 1e-6]) / (1.+2e-6)
    q = np.full(3, 1/3)
    result = drift(A, B)
    assert result["psi_max"] == pytest.approx(np.sum((p-q)*np.log(p/q)))
    assert result["ks_max"] == pytest.approx(1/3)
    assert drift(A, np.zeros_like(A))["ks_max"] == 1.


def test_deciles_respect_ties_and_training_counts():
    np.testing.assert_array_equal(_cuts(np.arange(100.)), np.arange(9, 90, 10))
    # At the first decile n/10 = 1.5, the lower attainable split wins.
    assert _cuts(np.arange(15.))[0] == 0.
    train = np.array([0.]*90 + list(range(1, 11)))
    assert len(_cuts(train)) == 1
    assert _cuts(train)[0] == 0.


@pytest.mark.parametrize("train,period", [([], []), ([1], [2]), ([[0]], [[]]),
                                         ([[1, 2]], [[3]]), ([[0.]], [[np.inf]])])
def test_bad_drift_input(train, period):
    with pytest.raises(ValueError):
        drift(train, period)
