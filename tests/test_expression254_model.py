import json
import numpy as np
import pytest
from scipy.special import expit
from boostpaths.expression_paths import ExpressionBoost as Model, Expression, evaluate
from boostpaths.expression_paths.grammar import ARITY
from research.expression254.data import load
from research.expression254.dictionary import select, universe


def fit_small(law, **kw):
    d = load(law, 9055, True)
    m = Model(
        n_estimators=1,
        max_depth=4,
        screen=256,
        finalists=16,
        budget=96,
        seed=315,
        log_candidates=True,
    )
    return m.fit(d.train.X, d.train.y, eligible=d.eligible, **kw), d


@pytest.mark.parametrize("law,order", [("ros", 2), ("triple", 3), ("quad", 4)])
def test_blind_access(law, order):
    m, d = fit_small(law)
    expr = Expression.from_key(m.trees_[0])
    assert len(expr.indices) == order
    assert set(expr.indices) == set(d.truth[0][1])
    keys = m.logs_[0][0][0]
    assert len(keys) == len(set(map(tuple, keys))) == 96
    assert set(ARITY[i] for i in keys[:, 0]) == {2, 3, 4}


def test_different_siblings_and_recursive_routing():
    d = load("segment", 9055, True)
    m, _ = fit_small("segment", force_root=d.segment)
    rules = {path: Expression.from_key(a) for _, _, path, a in m.nodes() if a[0] >= 0}
    assert [rules[i] for i in "LR"] == [Expression(*e) for e in d.truth]
    # Blind tree has an arithmetic root and another arithmetic split below it.
    blind, _ = fit_small("segment")
    assert blind.trees_[0, 0] > 0
    assert any(len(path) > 1 and a[0] > 0 for _, _, path, a in blind.nodes())
    for model in (m, blind):
        X = d.train.X
        routes = {"": np.ones(len(X), bool)}
        raw = np.full(len(X), model.intercept_ + model.trees_[0, 15])
        for _, _, path, a in model.nodes():
            mask = routes[path]
            assert a[11] == mask.sum()
            if a[0] >= 0:
                v = evaluate(Expression.from_key(a), X, model.tol_)
                r = np.where(np.isfinite(v), v > a[5], bool(a[6]))
                routes[path + "L"], routes[path + "R"] = mask & ~r, mask & r
                raw[mask] += model.learning_rate * (r[mask] - a[7]) * a[8]
        np.testing.assert_allclose(raw, model.decision_function(X), atol=1.0e-14)


def test_tiny_binary_axis_and_null_model():
    X = np.repeat([0.0, 1.0], [10, 1990])[:, None]
    y = X.ravel()
    m = Model(n_estimators=1).fit(X, y)
    assert m.trees_[0, 0] == 0
    m.fit(X * 0, y)
    assert m.trees_[0, 0] == -1


@pytest.mark.parametrize(
    "mode",
    [
        "axis-local",
        "ratio-local",
        "local-2",
        "local-3",
        "local-4",
        "shared-pool",
        "scaled-fee",
        "global-FE",
    ],
)
def test_repeat_and_save(tmp_path, mode):
    d = load("stress", 50922, True)

    def train():
        kw = (
            {}
            if mode != "global-FE"
            else dict(dictionary=select(d.train.X, d.train.y, d.eligible, 0)[0])
        )
        return Model(mode=mode, n_estimators=4, max_depth=3, seed=12).fit(
            d.train.X, d.train.y, eval_set=(d.valid.X, d.valid.y), **kw
        )

    first = train()
    path = tmp_path / "model.json"
    first.save(path)
    restored = Model.load(path)
    assert restored.export_rules() == first.export_rules()
    X = d.test.X.copy()
    X[0] = np.inf
    pred = first.predict_proba(X)
    assert np.isfinite(pred).all()
    np.testing.assert_array_equal(pred, restored.predict_proba(X))
    d.test.X[:] = 0.0
    d.test.y[:] = 1 - d.test.y
    assert train().dumps() == first.dumps()
    validation = first.decision_function(d.valid.X)
    loss = np.mean(np.logaddexp(0.0, validation) - d.valid.y * validation)
    assert loss == pytest.approx(min(first.validation_curve_))
    bad = json.loads(first.dumps())
    bad["trees"][0][9] = 0
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        Model.load(path)


def test_disabled_and_masked_operands():
    d = load("ros", 5353)

    def model(**kw):
        return Model(n_estimators=3, **kw).fit(d.train.X, d.train.y)

    m = model(mode="axis-local")
    np.testing.assert_array_equal(m.trees_, model(budget=0).trees_)
    np.testing.assert_array_equal(
        m.trees_, model().fit(d.train.X, d.train.y, eligible=np.zeros(20, bool)).trees_
    )
    raw = d.train.X
    coded = np.ones((len(raw), 2))
    expr = Expression(*d.truth[0])
    eligible = np.zeros(20, bool)
    eligible[list(expr.indices)] = True
    r = Model(n_estimators=2, positive=True, mode="ratio-local").fit(
        coded, d.train.y, raw=raw, eligible=eligible
    )
    # The reciprocal may score higher on a quantile grid with learned
    # missing direction. Neither axis contains information in this example.
    accepted = Expression.from_key(r.trees_[0])
    assert accepted.op == "ratio" and set(accepted.indices) == set(expr.indices)
    assert np.std(r.decision_function(coded, raw=raw)) > 0.01
    with pytest.raises(ValueError):
        r.predict_proba(coded)
    assert np.isfinite(r.predict_proba(coded, raw=raw)).all()
    with pytest.raises(ValueError):
        Model(mode="global-FE").fit(
            raw, d.train.y, eligible=~eligible, dictionary=[expr]
        )
    assert len(universe(eligible, 0, True)) == 8


def test_newton_moments_and_root_shift():
    m, d = fit_small("ros")
    X, y = d.train.X, d.train.y
    n = len(X)
    p = expit(m.intercept_)
    g = y - p
    h = p * (1.0 - p) + 0.05 / np.sqrt(n)
    for _, _, path, a in m.nodes():
        if not path:
            right = evaluate(Expression.from_key(a), X, m.tol_) > a[5]
            q = right.mean()
            z = g @ (right - q)
            den = m.l2 + n * h * q * (1 - q)
            np.testing.assert_allclose(
                [a[7], a[8], a[13], a[15]],
                [q, z / den, z * z / den, m.learning_rate * g.sum() / (n * h + m.l2)],
                atol=1.0e-12,
            )
