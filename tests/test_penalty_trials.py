import numpy as np
import pytest
from scipy.special import expit
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss

pytest.importorskip("lightgbm")
from boostpaths import penalty_trials as trials
from boostpaths.penalty_analysis import gates


def test_nested_train_and_shared_future():
    large = trials.simulation("consumer", 12, 10000)
    for n in trials.SIZES:
        small = trials.simulation("consumer", 12, n)
        for k in large:
            stop = n if k == "train" else None
            np.testing.assert_array_equal(small[k].X, large[k].X[:stop])
            np.testing.assert_array_equal(small[k].y, large[k].y[:stop])
    np.testing.assert_array_equal(large["joint"].X, large["shift"].X)
    assert np.any(large["joint"].y != large["shift"].y)
    assert np.any(large["stationary"].X != large["shift"].X)


@pytest.mark.parametrize("constant", [False, True])
def test_statistics(constant):
    rng = np.random.default_rng(515253)
    steps = rng.normal(size=(81, 10)) * .13
    if constant:
        steps[:] = steps[0]
    raw = steps.cumsum(axis=1) - 2
    y = (rng.random(81) < .07).astype(float)
    z = expit(raw[:, -1])
    reported = trials.metrics(y, raw, True)
    np.testing.assert_allclose(
        [reported[k] for k in ("loss", "brier", "auc", "C", "Cpi")],
        [log_loss(y, z), brier_score_loss(y, z), roc_auc_score(y, z),
         np.square(np.diff(steps[:, 1:], axis=1)).sum(axis=1).mean(),
         np.mean([np.square(s[:, None] - s[None, :]).sum()/len(s) for s in steps[:, 1:]])],
        atol=1e-12)


def test_using_future_outcomes_cannot_change_training_or_selection(monkeypatch):
    data = trials.simulation("proxy", 2, 1000)
    def fit(engine, X_train, y_train, X_all, **kw):
        assert len(y_train) == 1000
        np.testing.assert_array_equal(X_train, data["train"].X)
        return X_all[:, :1] * np.arange(80)[None, :]/35. - 2.
    monkeypatch.setattr(trials, "fit_paths", fit)
    monkeypatch.setattr(trials, "METHODS", {"lightgbm": {}})
    first = trials.fit_cell(data, 14)
    for k in ("test", *trials.HORIZONS):
        data[k] = trials.c.Cohort(data[k].X, 1-data[k].y)
    second = trials.fit_cell(data, 14)
    for x, y in zip(first, second, strict=True):
        assert all(x[k] == y[k] for k in x if k.startswith(("train_", "validation_", "rounds")))
        assert x["holdout_loss"] != y["holdout_loss"]
    assert trials.validation_choice(data["validation"].y, np.zeros((1500, 80))) == 10


def test_gate_requires_future_guardrails():
    ok = dict(S=-1e-7, D=0., holdout_loss=.001, holdout_auc=-.005,
              S_vs_zero=-1e-6, S_vs_shuffle=-1e-6)
    assert gates(ok)["specific"]
    for k, v in (("S", 0), ("D", 1e-8), ("holdout_loss", .0011), ("holdout_auc", -.0051)):
        assert not gates(dict(ok, **{k: v}))["stable"]
    control = gates(dict(ok, S_vs_zero=0))
    assert control["stable"] and not control["specific"]
