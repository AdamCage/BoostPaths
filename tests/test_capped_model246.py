"""Independent synthetic checks for RelayBoost, including the actual route game."""

from itertools import permutations, product
from math import factorial
import pickle

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError

from boostpaths.angle_paths import AnglePath
from boostpaths.capped_paths import RelayBoost
from boostpaths.capped_paths import model as relay


def _forest():
    """Depth four. A route can have zero, one or several two-field decisions."""
    m = AnglePath(n_estimators=4, max_depth=4, mode="flat")
    m.n_features_in_, m.n_estimators_, m.intercept_ = 4, 4, -.31
    m.classes_ = np.array([0, 1])
    m.thresholds_ = tuple(np.array([-1., 0., 1.]) for _ in range(4))
    rules = np.full((4, 15, 5), -1, np.int32)
    rules[0, 0] = 0, 1, 0, 1, 12
    rules[0, 1] = 1, 0, 2, 1, 6
    rules[0, 3] = 1, 1, 1, 1, 12
    rules[0, 4] = 1, 1, 3, 1, 8
    rules[0, 9] = 3, 0, 3, 0, 12
    rules[0, 2] = 0, 2, 0, 2, 12
    rules[0, 5] = 1, 1, 1, 1, 12
    rules[0, 6] = 2, 1, 3, 1, 1
    rules[1, 0] = 0, 1, 3, 1, 2
    rules[1, 1] = 3, 0, 0, 2, 4
    rules[1, 2] = 0, 0, 0, 0, 12
    rules[1, 4] = 1, 2, 2, 0, 6
    # An entirely axial tree and a root-only tree follow the paired trees.
    rules[2, 0] = 1, 0, 1, 0, 12
    rules[2, 2] = 1, 2, 1, 2, 12
    m.rules_ = rules
    m.values_ = np.zeros((4, 31))
    rng = np.random.default_rng(42)
    for t, tree in enumerate(rules):
        m.values_[t, 0] = rng.normal()
        for node in np.flatnonzero(tree[:, 4] >= 0):
            m.values_[t, 2*node+1:2*node+3] = rng.normal(size=2)
    return m


def _walk(m, rows, visited=None):
    """Use physical cuts. Read three node values directly, without accumulating jumps."""
    out = np.zeros((len(rows), 3))
    for i, row in enumerate(rows):
        for t, (rules, vals) in enumerate(zip(m.rules_, m.values_, strict=True)):
            node, crossing = 0, None
            while node < len(rules) and rules[node, 0] >= 0:
                j, u, k, v, code = rules[node]
                a = row[j] > m.thresholds_[j][u]
                b = row[k] > m.thresholds_[k][v]
                flag = {12: a, 1: not a and not b, 2: not a and b,
                        4: a and not b, 8: a and b, 6: a != b}[code]
                child = 2*node + 1 + int(flag)
                if crossing is None and code != 12:
                    crossing = node, child
                node = child
            if visited is not None:
                visited.add((t, node))
            if crossing is None:
                out[i, 0] += vals[node]
            else:
                a, b = crossing
                out[i] += (vals[a], vals[b] - vals[a], vals[node] - vals[b])
    return out


def _permutation_game(predict, rows, ref, groups):
    g = np.asarray(groups)
    d = int(g.max()) + 1
    samples = np.stack([np.where((mask >> g) & 1, rows, ref) for mask in range(1 << d)])
    game = predict(samples.reshape(-1, rows.shape[1])).reshape(len(samples), -1)
    phi = np.zeros((len(rows), d))
    for order in permutations(range(d)):
        mask = 0
        for j in order:
            nxt = mask + (1 << j)
            phi[:, j] += game[nxt] - game[mask]
            mask = nxt
    return game[0, 0], phi / factorial(d)


@pytest.mark.parametrize("theta", [(0., 0.), (.75, -1.3), (-.2, -.8, -1.1, 1.7)])
def test_nonuniform_repeated_routes_compile_and_game(theta):
    m = _forest()
    before = m.values_.copy()
    x = np.array(list(product([-1., 0., 1., 2.], repeat=4)))
    visited = set()
    truth = _walk(m, x, visited)
    assert visited == {(t, i) for t, tree in enumerate(m.rules_)
                       for i in np.flatnonzero(m.values_[t])
                       if i >= len(tree) or tree[i, 0] < 0}
    tables = relay.components(m.rules_, m.values_)
    for part in tables:
        np.testing.assert_array_equal(part[2:], 0.)
    np.testing.assert_allclose(relay.basis(m, x), truth, atol=4.e-15, rtol=0.)
    np.testing.assert_allclose(relay.basis(m, x, tables), truth, atol=4.e-15, rtol=0.)
    np.testing.assert_allclose(m.decision_function(x), m.intercept_ + truth.sum(1), atol=4.e-15)
    fitted = relay.compile_path(m, theta, tables)
    simple = relay.compile_path(m, theta)
    np.testing.assert_array_equal(simple.values_, fitted.values_)
    np.testing.assert_array_equal(fitted.rules_, m.rules_)
    assert not np.shares_memory(fitted.values_, m.values_)
    np.testing.assert_array_equal(m.values_, before)
    np.testing.assert_array_equal(fitted.correction_, theta)
    coef = np.full(3, 1. + theta[1])
    if len(theta) == 4:
        coef[1:] += theta[2:]

    def oracle(z):
        return m.intercept_ + theta[0] + _walk(m, z) @ coef

    np.testing.assert_allclose(fitted.decision_function(x), oracle(x), atol=6.e-15, rtol=0.)
    ref, sample = x[51], x[::31]
    for groups in ([0, 1, 2, 3], [1, 0, 0, 2], [0, 1, 1, 0], [0]*4):
        base, phi = fitted.explain(sample, reference=ref, groups=groups)
        expected, credit = _permutation_game(oracle, sample, ref, groups)
        assert base == pytest.approx(expected, abs=1.e-13)
        np.testing.assert_allclose(phi, credit, rtol=0., atol=1.e-13)


def _reference_optimum(raw, y, x):
    # BFGS with a signed softplus-free objective and a separate gradient.
    penalty = np.array([16., 16., 64., 64.])[:x.shape[1]]

    def objective(b):
        z = raw + x @ b
        loss = np.logaddexp(0., z) - y*z
        grad = x.T @ (.5 + .5*np.tanh(z/2.) - y) + penalty*b
        return float(loss.sum() + .5*np.sum(penalty*b*b)), grad

    result = minimize(objective, np.zeros(len(penalty)), jac=True, method="BFGS",
                      options={"gtol": 1.e-10})
    assert np.linalg.norm(result.jac, np.inf) < 3.e-6
    return result.x, result.fun, objective


@pytest.mark.parametrize("kind", ["global", "relay", "identical", "no_pairs", "constant", "extreme"])
def test_calibration_dense_reference_and_gap_certificate(kind):
    rng = np.random.default_rng(246)
    parts = rng.normal(size=(207, 3))
    if kind == "identical":
        parts[:, 2] = parts[:, 1]
    elif kind == "no_pairs":
        parts[:, 1:] = 0.
    elif kind == "constant":
        parts[:] = 0.
    elif kind == "extreme":
        parts *= 16.
    raw = -.35 + parts.sum(1)
    y = (rng.random(len(parts)) < expit(parts @ [.4, -.5, .2])).astype(int)
    if kind == "constant":
        y[:] = 1
    x = relay.design(raw, -.35, None if kind == "global" else parts)
    expected = np.column_stack((np.ones(len(parts)), parts.sum(1), parts[:, 1:]))
    np.testing.assert_allclose(x, expected[:, :2 if kind == "global" else 4], atol=1.e-14)
    theta, history = relay.solve(raw, y, x)
    reference, value, objective = _reference_optimum(raw, y, x)
    np.testing.assert_allclose(theta, reference, rtol=0., atol=1.e-7)
    assert history["prior"] == pytest.approx(objective(np.zeros_like(theta))[0], abs=1.e-10)
    cost, grad = objective(theta)
    assert history["cost"] == pytest.approx(cost, abs=1.e-10)
    assert cost <= history["prior"] + 1.e-11
    cert = sum(.5*g*g/r for g, r in zip(grad, (16., 16., 64., 64.)))
    assert history["gap"] == pytest.approx(cert, abs=2.e-18)
    assert 0. <= history["gap"] < 3.e-14
    assert cost - value <= history["gap"] + 2.e-11
    if kind == "identical":
        assert theta[2] == pytest.approx(theta[3], abs=1.e-13)
    if kind in ("constant", "no_pairs"):
        np.testing.assert_array_equal(theta[2:], 0.)


def _data():
    x = np.random.default_rng(246011).integers(0, 6, (640, 4)).astype(float)
    x[512:, 3] += 100.  # Distinct validation range exposes an accidental full refit.
    y = (x[:, 0] >= 3) ^ (x[:, 1] >= 3) ^ (x[:, 2] == 5)
    y[512::4] = ~y[512::4]
    return x, np.where(y, "upper", "lower"), np.arange(512, 640)


@pytest.mark.parametrize("mode", ["raw", "global", "relay"])
def test_public_fit_validation_only_class_labels_and_compilation(mode):
    x, y, va = _data()
    initial = RelayBoost(n_estimators=10, trials=3, calibration=mode, random_state=8)
    model = clone(initial).fit(x, y, validation_indices=va[::-1])
    assert is_classifier(model) and model.get_params() == initial.get_params()
    with pytest.raises(NotFittedError):
        initial.decompose(x)
    best = min((v, i, j+1) for i, curve in enumerate(model.validation_curves_)
               for j, v in enumerate(curve))
    assert best == (model.validation_loss_, model.choice_, model.n_estimators_)
    assert 1 < model.n_estimators_ < 10
    original = AnglePath(**relay.settings(model.choice_, 10)).fit(
        x[:512], y[:512], eval_set=(x[va], y[va]))
    np.testing.assert_array_equal(original.rules_, model.original_.rules_)
    np.testing.assert_array_equal(original.values_, model.original_.values_)
    np.testing.assert_array_equal(original.validation_curve_, model.validation_curves_[model.choice_])
    assert original.thresholds_[3].max() < 6
    np.testing.assert_array_equal(original.thresholds_[3], model.original_.thresholds_[3])
    raw = original.decision_function(x[va])
    labels = (y[va] == "upper").astype(int)
    loss = np.mean(np.logaddexp(0., raw) - labels*raw)
    assert loss == pytest.approx(best[0], abs=1.e-13)
    if mode == "raw":
        np.testing.assert_array_equal(model.correction_, np.zeros(2))
        assert model.diagnostics_ is None
    else:
        design = np.column_stack((np.ones(len(va)), raw - original.intercept_))
        if mode == "relay":
            parts = _walk(original, x[va])
            assert np.all(parts[:, 1:].std(0) > .1)
            design = np.column_stack((design, parts[:, 1:]))
        optimum, _, _ = _reference_optimum(raw, labels, design)
        np.testing.assert_allclose(model.correction_, optimum, rtol=0., atol=1.e-7)
    z = np.random.default_rng(19).integers(-1, 8, size=(31, 4))
    offset, pieces, slopes = model.decompose(z)
    np.testing.assert_allclose(pieces, _walk(original, z), atol=1.e-14)
    scores = model.decision_function(z)
    np.testing.assert_allclose(scores, offset + pieces @ slopes, atol=1.e-14)
    np.testing.assert_allclose(model.predict_proba(z), np.column_stack((expit(-scores), expit(scores))))
    np.testing.assert_array_equal(model.predict(z), np.where(scores > 0., "upper", "lower"))
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(model)).decision_function(z), scores)
    groups = [0, 0, 2, 1]
    b, phi = model.explain(z, reference=z[0], groups=groups)
    want, credit = _permutation_game(model.decision_function, z, z[0], groups)
    assert b == pytest.approx(want, abs=1.e-13)
    np.testing.assert_allclose(phi, credit, rtol=0., atol=1.e-13)


def test_ties_and_reproducible_automatic_split():
    x = np.ones((100, 2))
    y = np.arange(100) % 2
    m = RelayBoost(n_estimators=4, trials=2).fit(x, y)
    assert (m.choice_, m.n_estimators_) == (0, 1)
    np.testing.assert_array_equal(m.correction_, np.zeros(4))
    np.testing.assert_array_equal(m.decompose(x)[1], np.zeros((100, 3)))
    x, y, _ = _data()
    a = RelayBoost(n_estimators=3, trials=1, random_state=12).fit(x, y)
    b = clone(a).fit(x, y)
    np.testing.assert_array_equal(a.correction_, b.correction_)
    np.testing.assert_array_equal(a.decision_function(x), b.decision_function(x))


@pytest.mark.parametrize("changes", [
    dict(trials=0), dict(trials=13), dict(trials=True), dict(trials=1.5),
    dict(calibration="unknown"), dict(n_estimators=0), dict(validation_fraction=1.),
])
def test_invalid_public_options(changes):
    x, y, _ = _data()
    with pytest.raises(ValueError):
        RelayBoost(**changes).fit(x, y)


def test_invalid_data_and_scores():
    x, y, va = _data()
    m = RelayBoost(n_estimators=2, trials=1)
    for idx in ([], [0, 0], [-1], [len(y)], np.arange(len(y)), [1.5]):
        with pytest.raises(ValueError):
            m.fit(x, y, validation_indices=idx)
    with pytest.raises(ValueError):
        m.fit(x, y, validation_indices=np.flatnonzero(y == "lower"))
    with pytest.raises(ValueError):
        m.fit(x, np.where(np.arange(len(y)) >= 512, "other", y), validation_indices=va)
    x[12, 0] = np.nan
    with pytest.raises(ValueError):
        m.fit(x, y)
    with pytest.raises(NotFittedError):
        relay.basis(AnglePath(), x)
    for theta in ([0.], [0., 0., 0.], [np.nan, 1.], [0., 0., 0., np.inf]):
        with pytest.raises(ValueError):
            relay.compile_path(_forest(), theta)
    for parts in (np.ones((2, 3)), np.zeros((2, 2)), np.zeros((1, 3))):
        with pytest.raises(ValueError):
            relay.design([0., 0.], 0., parts)
    for raw, labels, design in [([0., 0.], [2, 1], np.ones((2, 2))),
                                ([1.], [0, 1], np.ones((2, 2))),
                                ([0., np.inf], [0, 1], np.ones((2, 2))),
                                ([0., 1.], [0, 1], np.ones((2, 3)))]:
        with pytest.raises(ValueError):
            relay.solve(raw, labels, design)
