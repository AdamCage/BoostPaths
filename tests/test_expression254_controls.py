"""Prefix, category vocabulary, field access and native control checks."""
import json
import pickle

import numpy as np
import pytest

from boostpaths.geometry import GeometryBoost
from research.expression254 import controls as c


@pytest.mark.parametrize("name, key", [
    ("catboost", "thread_count"), ("lightgbm", "num_threads"), ("xgboost", "nthread")
])
def test_stream(name, key):
    configs = [c.config(name, i) for i in range(256)]
    assert configs == json.loads(json.dumps(configs, allow_nan=False))
    assert all(p[key] == 1 for p in configs)
    assert len({json.dumps(p, sort_keys=True) for p in configs}) == len(configs)
    assert configs[-1] == c.config(name, 255)


@pytest.mark.parametrize("name", c.LIBS + c.HISTORY)
def test_validation_prefix(name):
    rng = np.random.default_rng(888)
    x = rng.normal(size=(240, 4))
    y = (x[:, 0] > 0).astype(float)
    v = rng.normal(size=(100, 4))
    yv = (v[:, 0] <= 0).astype(float)
    fit = c.fit(name, 0, x, y, v, yv, rounds=10, patience=2)
    assert fit.attempted == 3 and fit.best_iteration == 1
    expected = c.fit(name, 0, x, y, v, yv, rounds=1).decision_function(v)
    if name == "geometry":
        one = GeometryBoost(n_estimators=1, random_state=42, **c.config(name, 0))
        np.testing.assert_array_equal(expected, one.fit(x, y).decision_function(v))
    np.testing.assert_allclose(fit.decision_function(v), expected, atol=1e-8)
    stats = fit.stats(v)
    assert stats["bytes"] > 0 and 1 <= stats["depth"]
    assert 0 < stats["reads"] <= 4 * stats["depth"]
    assert fit.stats(v, np.full(x.shape[1], 3.))["reads"] == pytest.approx(3 * stats["reads"])
    clone = pickle.loads(pickle.dumps(fit))
    np.testing.assert_array_equal(clone.decision_function(v), fit.decision_function(v))


@pytest.mark.parametrize("name", c.LIBS)
def test_nominal_vocabulary(name):
    x = np.random.default_rng(1).normal(size=(600, 3))
    x[:, 1] = np.arange(len(x)) % 6 - 3
    y = (x[:, 1] % 2).astype(float)
    x[10, 1] = x[11, 0] = np.nan
    x[-2:, 1] = [80., np.nan]
    original = x.copy()
    m = c.fit(name, 1, x[:500], y[:500], x[500:], y[500:], cats=(1,), rounds=4)
    np.testing.assert_array_equal(x, original)
    np.testing.assert_array_equal(m.inputs.vocabulary[1], np.arange(-3, 3))
    z = m.inputs(x[500:])
    raw = m.decision_function(x[500:])
    assert np.isfinite(raw).all()
    assert m.stats(x[500:])["reads"] > 0
    if name == "catboost":
        assert z[-2, 1] == z[-1, 1] == "-1"
        assert m.model.get_cat_feature_indices() == [1]
    else:
        assert np.isnan(z[-2:, 1]).all()
    if name == "xgboost":
        import xgboost as xgb
        assert m.model.feature_types == ["q", "c", "q"]
        matrix = xgb.DMatrix(z, feature_types=m.model.feature_types, nthread=1)
        np.testing.assert_array_equal(raw, m.model.predict(matrix, output_margin=True))


@pytest.mark.parametrize("name", c.HISTORY)
def test_historical_train_fill(name):
    x = np.random.default_rng(1).normal(size=(180, 3))
    y = (x[:, 1] > 0).astype(int)
    x[10, 0] = np.nan
    x[:130, 2] = np.nan
    x[130:, 0] = np.inf
    m = c.fit(name, 0, x[:130], y[:130], x[130:], y[130:], rounds=2)
    assert m.inputs.fill[0] == np.nanmedian(x[:130, 0])
    assert m.inputs.fill[2] == 0.
    assert np.isfinite(m.decision_function(x[130:])).all()


def _literal(row, x, raw, tol):
    """Reconstruct rule values from the serialized node without a grammar kernel."""
    op, a, b, c_, d = map(int, row[:5])
    if op == 0:
        return x[:, a]
    u, v = raw[:, a], raw[:, b]
    if 2 <= op <= 6:
        return (u + v, u - v, u * v, abs(u - v), u**2 + v**2)[op - 2]
    if op == 1:
        num, den, eps = u, v, tol[b]
    else:
        num = (u - v, u + v, u * v, u - v, u + v)[op - 7]
        den, eps = raw[:, c_], tol[c_]
        if op >= 10:
            den = den + raw[:, d]
            eps += tol[d]
    return np.divide(num, den, out=np.full(len(x), np.nan), where=abs(den) > eps)


@pytest.mark.parametrize("mode", ["axis-local", "local-4", "shared-pool", "global-FE"])
def test_joint_ridge_matches_all_node_coefficients(mode):
    """Independently solve the dense joint normal equations at each round."""
    from boostpaths.expression_paths import ExpressionBoost, Expression
    rng = np.random.default_rng(25496)
    raw = rng.normal(size=(375, 7))
    y = (raw[:, 0] * raw[:, 1] + .3 * raw[:, 2] > .1).astype(float)
    raw[::8, 1] = np.nan
    raw[2::15, 3] = 0.
    x = np.round(raw[:, :5], 1)
    dictionary = None
    if mode == "global-FE":
        dictionary = [Expression("prod", (0, 1)), Expression("diff_sum", (0, 1, 2, 3)),
                      Expression("ratio", (1, 3)), Expression("prod_div", (0, 1, 3))]
    model = ExpressionBoost(mode=mode, seed=111, max_depth=5, n_estimators=3,
                            learning_rate=.17, penalty=.05, l2=3.25)
    model.fit(x, y, raw=raw, dictionary=dictionary)
    base = np.log(y.mean() / (1. - y.mean()))
    f = np.full(len(y), base)
    gamma = .05 / np.sqrt(len(y))
    tol = 1e-12 * np.nanmax(abs(raw), axis=0)
    for t, root in enumerate(model.roots_):
        prob = 1 / (1 + np.exp(-f))
        g = y - prob - gamma * (f - base)
        h = prob * (1 - prob) + gamma
        columns = [np.ones(len(y))]
        coef = [model.trees_[root, 15] / model.learning_rate]
        members = {"": np.ones(len(y), bool)}
        for tree, _, path, node in model.nodes():
            if tree != t:
                continue
            mask = members[path]
            assert mask.sum() == node[11]
            if node[0] < 0:
                continue
            value = _literal(node, x, raw, tol)
            right = np.where(np.isfinite(value), value > node[5], bool(node[6]))
            members[path + "L"] = mask & ~right
            members[path + "R"] = mask & right
            q = np.average(right[mask], weights=h[mask])
            assert q == pytest.approx(node[7], abs=1.e-13)
            columns.append((right - q) * mask)
            coef.append(node[8])
        design = np.array(columns).T
        system = design.T @ (design * h[:, None]) + model.l2 * np.eye(len(coef))
        reference = np.linalg.solve(system, design.T @ g)
        np.testing.assert_allclose(coef, reference, rtol=0., atol=1e-13)
        f += model.learning_rate * (design @ reference)
    np.testing.assert_allclose(f, model.decision_function(x, raw=raw), rtol=0., atol=1e-13)
