"""Numerical fixtures only, independent of the 056 data generators."""
import numpy as np
import pytest
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from boostpaths import risk_controls as rc


STEPS = (5, 20, 40, 80)


def _data(rows=73):
    rng = np.random.default_rng(4118)
    train = rng.normal(size=(145, 22))[:, ::2]
    query = rng.normal(scale=3., size=(rows, 22))[:, ::2]
    y = (train[:, 0] + rng.normal(size=len(train)) > .3).astype(np.int32)
    return train, y, query


@pytest.mark.parametrize("label", [0, 1])
def test_single_class(label):
    x, y, query = _data()
    y.fill(label)
    result = dict(rc.controls(x, y, query, 32, STEPS))
    assert tuple(result) == ("lgb", "lgb_extra", "cat_random", "xgb", "logit", "spline")
    for z in result.values():
        assert z.shape == (len(query), len(STEPS))
        np.testing.assert_allclose(expit(z), (label * len(x) + .5) / (len(x) + 1), atol=1e-15, rtol=0)


@pytest.mark.parametrize("ties", [False, True])
def test_train_only_logistic_and_spline(monkeypatch, ties):
    x, y, query = _data(2105)
    if ties:
        x[:, :3] = np.random.default_rng(924).integers(0, 3, size=(len(x), 3))
        x[:, 3] = 1.
    # Isolate the two train-only procedures from optional native libraries.
    monkeypatch.setattr(rc, "METHODS", ("logit", "spline"))
    result = dict(rc.controls(x, y, query, 32, STEPS))
    spline = SplineTransformer(n_knots=5, degree=3, knots="quantile", include_bias=False)
    with threadpool_limits(limits=1):
        for name, tx, c in (("logit", StandardScaler(), .1), ("spline", spline, 1.)):
            ref = make_pipeline(tx, LogisticRegression(C=c, max_iter=5000, tol=1e-9))
            expected = ref.fit(x, y).decision_function(query)
            np.testing.assert_allclose(result[name][:, 0], expected, atol=1e-12, rtol=0)
            for col in result[name].T[1:]:
                np.testing.assert_array_equal(col, result[name][:, 0])


def test_reject_patched_lightgbm(monkeypatch):
    lgb = pytest.importorskip("lightgbm")
    monkeypatch.setattr(lgb.basic._LIB, "LGBM_BoostPathsABI", lambda: 1, raising=False)
    with pytest.raises(RuntimeError, match="stock LightGBM"):
        next(rc.controls(*_data(), 32, STEPS))


def test_stock_raw_prefixes():
    lgb = pytest.importorskip("lightgbm")
    if hasattr(lgb.basic._LIB, "LGBM_BoostPathsABI"):
        pytest.skip("056 requires stock LightGBM")
    xgb = pytest.importorskip("xgboost")
    cat = pytest.importorskip("catboost")
    x, y, query = _data()
    result = dict(rc.controls(x, y, query, 32, STEPS))
    assert tuple(result) == rc.METHODS
    for z in result.values():
        assert z.shape == (len(query), len(STEPS)) and np.isfinite(z).all()

    # Compare every prefix to models refitted for exactly that many rounds.
    for j, t in enumerate(STEPS):
        for name in ("lgb", "lgb_extra"):
            params = dict(objective="binary", boost_from_average=True, learning_rate=.07,
                          max_depth=3, num_leaves=6, max_bin=16, min_data_in_leaf=10,
                          min_sum_hessian_in_leaf=1., lambda_l2=3., seed=32, num_threads=1,
                          force_col_wise=True, deterministic=True, verbosity=-1,
                          use_missing=False, zero_as_missing=False, is_enable_sparse=False,
                          enable_bundle=False, extra_trees=(name == "lgb_extra"))
            model = lgb.train(params, lgb.Dataset(x, label=y), num_boost_round=t)
            expected = model.predict(query, raw_score=True, num_threads=1)
            np.testing.assert_allclose(result[name][:, j], expected, rtol=0, atol=1e-12)
        model = cat.CatBoostClassifier(
            iterations=t, loss_function="Logloss", boost_from_average=True, learning_rate=.07,
            grow_policy="SymmetricTree", depth=3, border_count=15, boosting_type="Plain",
            bootstrap_type="No", random_strength=1., l2_leaf_reg=3., leaf_estimation_method="Newton",
            leaf_estimation_iterations=1, random_seed=32, thread_count=1,
            verbose=False, allow_writing_files=False,
        ).fit(x, y)
        expected = model.predict(query, prediction_type="RawFormulaVal", thread_count=1)
        np.testing.assert_allclose(result["cat_random"][:, j], expected, rtol=0, atol=1e-12)
        params = dict(objective="binary:logistic", base_score=float(y.mean()), eta=.07,
                      max_depth=3, tree_method="hist", max_bin=16, min_child_weight=1.,
                      reg_lambda=3., seed=32, nthread=1)
        model = xgb.train(params, xgb.DMatrix(x, label=y, nthread=1), num_boost_round=t)
        expected = model.predict(xgb.DMatrix(query, nthread=1), output_margin=True)
        np.testing.assert_allclose(result["xgb"][:, j], expected, rtol=0, atol=2e-7)


@pytest.mark.parametrize("steps", [(), (5, 1.5), (0,), (-3,)])
def test_invalid_prefix(steps):
    with pytest.raises(ValueError, match="prefixes"):
        next(rc.controls(*_data(), 32, steps))
