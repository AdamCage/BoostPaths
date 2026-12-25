"""Independent checks for 050. Toy scorers and feature arrays, no future outcomes."""
from hashlib import sha256
from itertools import combinations_with_replacement
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import root
from scipy.special import expit

pytest.importorskip("lightgbm")
from boostpaths import early_core, early_paths, factorial_warning as warning, temporal_core as c


SEEDS = (13, 17)
SHUFFLES = tuple(f"shuffle{i}" for i in range(8))
METHODS = ("path", "compact", *SHUFFLES, "dispersion", "plugin", "zero", "half", "ensemble")


class ToyCandidate:
    def __init__(self, profile, start):
        self.start = start
        self.model = (profile, start)
        self.trees = 3 + start
        self.val = abs(start - (2.5 if profile == 0 else 5.5))

    def z(self, X, scale="slope"):
        k, j = self.model
        a = X[:, k] + .1 * self.trees * X[:, 2] + .12 * j * X[:, k]**2
        return a if scale == "raw" else (1 + .2*j)*a - 1.3 + .4*k


def _toy_path(model, X, trees, seed):
    profile, start = model
    assert start == (2 if profile == 0 else 5)
    assert trees == 3 + start and seed == SEEDS[profile]
    v = X[:, profile]
    base = np.column_stack((v**2, np.ones(len(X)), v * X[:, 2]))
    order = np.tanh(v + X[:, 2])[:, None]
    random = np.column_stack([np.sin(j * X[:, 2] + seed * v) for j in range(1, 9)])
    return base, order, random


@pytest.fixture
def toy(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("No cohort generation, evaluation or scorer training during forecasting")

    for module, methods in ((early_core, ("fit", "futures", "probability", "evaluate", "new_x")),
                            (c, ("score", "draw"))):
        for name in methods:
            monkeypatch.setattr(module, name, forbidden)
    monkeypatch.setattr(early_paths, "describe", _toy_path)
    fits = [[ToyCandidate(i, j) for j in range(8)] for i in range(2)]
    rng = np.random.default_rng(128)
    X, test, near, far = [rng.normal(size=(n, 3)) for n in (71, 22, 19, 19)]
    near[:, 0] += .25
    far[:, 0] += .75
    for data in (X, test, near, far):
        data.flags.writeable = False
    labels = ((np.arange(len(X)) % 5 == 0) | (X[:, 0] * X[:, 2] < -1.)).astype(np.int8)
    return fits, SimpleNamespace(X=X, y=labels), [test, near, far]


def _design(fits, X):
    winners = (fits[0][2], fits[1][5])
    u, v = (a.z(X) for a in winners)
    logits = np.column_stack((u, v))
    spread = [np.std([a.z(X, "raw") for a in group], axis=0) for group in fits]
    paths = [_toy_path(a.model, X, a.trees, seed) for a, seed in zip(winners, SEEDS, strict=True)]
    extra = [np.column_stack((order, shuffle)) for _, order, shuffle in paths]
    compact = np.column_stack((X, u, v))
    quadratic = [X[:, i]*X[:, j] for i, j in combinations_with_replacement(range(X.shape[1]), 2)]
    designs = dict(compact=compact, plugin=np.column_stack((X, *quadratic, u, v)))
    for j, key in enumerate(("path", *SHUFFLES)):
        g = .5 * (v - u) * (extra[0][:, j] - extra[1][:, j])
        designs[key] = np.column_stack((compact, g))
    designs["dispersion"] = np.column_stack((compact, .5*(v-u)*(spread[0]-spread[1])))
    ridge = np.column_stack((compact, *spread, paths[0][0], paths[1][0], paths[0][1], paths[1][1]))
    return logits, designs, ridge


def _standardize(train, *queries):
    mean, sd = train.mean(axis=0), train.std(axis=0)
    sd[sd < 1e-12] = 1.
    return [np.column_stack((np.ones(len(A)), (A - mean) / sd)) for A in (train, *queries)]


def _stationary_point(Z, y):
    # Independent score-equation solve. The first coefficient is the free intercept.
    def gradient(b):
        return Z.T @ (expit(Z @ b) - y) / len(y) + .01 * np.r_[0., b[1:]]

    solution = root(gradient, np.zeros(Z.shape[1]), tol=1e-11)
    assert np.max(np.abs(gradient(solution.x))) < 1e-10
    return solution.x


def _loss(z, p):
    return (p * np.logaddexp(0., -z) + (1.-p) * np.logaddexp(0., z)).mean(axis=0)


def test_probabilities_coefficient_and_every_target(toy):
    fits, history, arrays = toy
    rows = warning.forecast(fits, history, arrays, SEEDS)
    assert len(rows) == 2 and warning.METHODS == METHODS
    for row in rows:
        assert set(row) == {"test_x", "target_x", "R_ridge", "R_strong", "g_coef", "diag_events",
                            *(prefix + m for prefix in ("R_", "M_") for m in METHODS)}
        assert row["diag_events"] == int(history.y.sum())
        for prefix in ("R_", "M_"):
            assert row[prefix + "zero"] == 0.
            assert row[prefix + "half"] == .5 * row[prefix + "compact"]
            assert row[prefix + "ensemble"] == .5 * (row[prefix + "compact"] + row[prefix + "plugin"])
    _, designs, _ = _design(fits, history.X)
    cohorts = [_design(fits, A) for A in arrays]
    for name in designs:
        Z, *future = _standardize(designs[name], *(d[name] for _, d, _ in cohorts))
        beta = _stationary_point(Z, history.y)
        if name == "path":
            np.testing.assert_allclose([r["g_coef"] for r in rows], beta[-1], rtol=0., atol=3e-6)
        loss = [_loss(z, expit(A @ beta)[:, None])
                for A, (z, _, _) in zip(future, cohorts, strict=True)]
        for row, h in zip(rows, loss[1:], strict=True):
            change_m, change_k = h - loss[0]
            np.testing.assert_allclose([row["M_" + name], row["R_" + name]],
                                       [change_m, change_m-change_k], rtol=0., atol=3e-6)


def test_two_order_ridges_by_augmented_least_squares(toy):
    fits, history, arrays = toy
    rows = warning.forecast(fits, history, arrays, SEEDS)
    logits, _, features = _design(fits, history.X)
    Z, *future = _standardize(features, *(_design(fits, A)[2] for A in arrays))
    loss = np.logaddexp(0., (1. - 2*history.y[:, None]) * logits)
    for field, penalty in (("R_ridge", .05), ("R_strong", .5)):
        regularizer = np.sqrt(penalty * len(Z)) * np.eye(Z.shape[1])[1:]
        rhs = np.r_[loss[:, 0]-loss[:, 1], np.zeros(len(regularizer))]
        coef = np.linalg.lstsq(np.vstack((Z, regularizer)), rhs, rcond=None)[0]
        predicted = np.array([(A @ coef).mean() for A in future])
        np.testing.assert_allclose([r[field] for r in rows], predicted[1:] - predicted[0],
                                   atol=1e-11, rtol=0.)


def test_only_X_determines_each_forecast_and_digest(toy):
    fits, history, (test, near, far) = toy
    arrays = [test, near, far, np.asfortranarray(far), near.copy(), test.copy()]
    rows = warning.forecast(fits, history, arrays, SEEDS)
    assert c.csv_bytes(rows[:2]) == c.csv_bytes([rows[3], rows[2]])
    single = warning.forecast(fits, history, [test, far], SEEDS)
    assert c.csv_bytes(single) == c.csv_bytes(rows[1:2])
    for A, row in zip(arrays[1:], rows, strict=True):
        assert row["test_x"] == sha256(test.astype("<f8").tobytes()).hexdigest()
        assert row["target_x"] == sha256(A.astype("<f8").tobytes()).hexdigest()
    assert all(v == 0 for k, v in rows[-1].items() if k.startswith(("R_", "M_")))
    for invalid in (history, history.y, np.full_like(far, np.nan)):
        with pytest.raises(TypeError):
            warning.forecast(fits, history, [test, invalid], SEEDS)


@pytest.mark.parametrize("event", [0, 1])
def test_single_class_diagnostic_limit(toy, event):
    fits, history, arrays = toy
    history.y.fill(event)
    rows = warning.forecast(fits, history, arrays, SEEDS)
    losses = [_loss(_design(fits, X)[0], event) for X in arrays]
    for row, h in zip(rows, losses[1:], strict=True):
        assert row["g_coef"] == 0.
        m, k = h - losses[0]
        np.testing.assert_allclose([row["R_path"], row["M_path"]], [m-k, m], atol=1e-14)
