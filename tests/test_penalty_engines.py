from copy import copy

import numpy as np
import pytest
from scipy.special import logit
from threadpoolctl import threadpool_limits

from boostpaths import penalty_engines as engines


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(719)
    x = rng.normal(size=(500, 7))
    y = (x[:, 0] + .7 * x[:, 1] + x[:, 2] * x[:, 3] > 1.4).astype(np.int32)
    return x, y, rng.normal(size=(33, x.shape[1]))


def _native(engine, model, query, t):
    if engine == "lightgbm":
        return model.predict(query, num_iteration=t, raw_score=True, num_threads=1)
    if engine == "catboost":
        return model.predict(query, ntree_end=t, prediction_type="RawFormulaVal", thread_count=1)
    if engine == "xgboost":
        return model.inplace_predict(query, iteration_range=(0, t), predict_type="margin")
    # Test staged_decision_function against ordinary decision_function with
    # a truncated forest. This is the pinned sklearn 1.8 representation.
    truncated = copy(model)
    truncated._predictors = model._predictors[:t]
    with threadpool_limits(limits=1):
        return truncated.decision_function(query)


@pytest.mark.parametrize("engine", engines.ENGINES)
def test_native_prefixes_match_every_tree(engine, data):
    pytest.importorskip(engine)
    x, y, query = data
    raw, base = engines.fit_paths(engine, x, y, query, rounds=13, return_base=True)
    assert raw.dtype == np.float64 and raw.shape == (len(query), 13)
    assert base == logit(y.mean()) and base != 0
    model = engines._fit(engine, x, y, rounds=13, seed=51, penalty=0., l2=3., history="previous")
    native = np.column_stack([_native(engine, model, query, t) for t in range(1, 14)])
    np.testing.assert_allclose(raw, native, rtol=0., atol=1e-12)
    # Evaluation data does not influence bin boundaries, intercept or fitting.
    single = engines.fit_paths(engine, x, y, query[:1], rounds=13)
    np.testing.assert_array_equal(single, raw[:1])


def test_lightgbm_constant_tree_preserves_native_margin():
    pytest.importorskip("lightgbm")
    x = np.ones((1000, 3))
    y = np.arange(1000) < 2
    raw, base = engines.fit_paths("lightgbm", x, y, x[:1], rounds=7, return_base=True)
    assert raw.shape == (1, 7)
    np.testing.assert_allclose(raw, base, atol=1e-12, rtol=0.)


def test_ordinary_l2_control_is_active(data):
    pytest.importorskip("lightgbm")
    x, y, query = data
    baseline = engines.fit_paths("lightgbm", x, y, query, rounds=8)
    reg = engines.fit_paths("lightgbm", x, y, query, rounds=8, l2=30.)
    assert not np.allclose(baseline, reg)


def test_stock_or_incompatible_abi_cannot_ignore_penalty(data, monkeypatch):
    lgb = pytest.importorskip("lightgbm")
    monkeypatch.setattr(lgb.basic._LIB, "LGBM_BoostPathsABI", lambda: 2, raising=False)
    with pytest.raises(RuntimeError, match="ABI 1"):
        engines.fit_paths("lightgbm", *data, rounds=2, penalty=.1)


@pytest.mark.parametrize(("history", "code"), [("previous", 0), ("zero", 1), ("shuffle", 2)])
def test_history_controls_passed_to_native_training(data, monkeypatch, history, code):
    lgb = pytest.importorskip("lightgbm")
    monkeypatch.setattr(lgb.basic._LIB, "LGBM_BoostPathsABI", lambda: 1, raising=False)
    params = {}

    def observe(config, *args, **kwargs):
        params.update(config)
        raise StopIteration

    monkeypatch.setattr(lgb, "train", observe)
    with pytest.raises(StopIteration):
        engines.fit_paths("lightgbm", *data, rounds=2, penalty=.125, history=history)
    assert params["trajectory_penalty"] == .125 and params["trajectory_history"] == code
    assert params["num_threads"] == 1 and params["force_col_wise"]
    assert not any(params[k] for k in ("use_missing", "zero_as_missing",
                                       "is_enable_sparse", "enable_bundle"))


def test_native_penalty_requires_patch_and_preserves_prefixes(data):
    lgb = pytest.importorskip("lightgbm")
    x, y, query = data
    if not hasattr(lgb.basic._LIB, "LGBM_BoostPathsABI"):
        with pytest.raises(RuntimeError, match="ABI 1"):
            engines.fit_paths("lightgbm", x, y, query, rounds=8, penalty=.75)
        return
    plain = engines.fit_paths("lightgbm", x, y, query, rounds=8)
    raw = engines.fit_paths("lightgbm", x, y, query, rounds=8, penalty=.75)
    assert not np.allclose(plain, raw)
    model = engines._fit("lightgbm", x, y, rounds=8, seed=51, penalty=.75,
                         l2=3., history="previous")
    native = np.column_stack([_native("lightgbm", model, query, t) for t in range(1, 9)])
    np.testing.assert_allclose(raw, native, rtol=0., atol=1e-12)


def test_invalid_configuration_and_data_fail_before_training(data):
    x, y, query = data
    for bad in (dict(rounds=0), dict(penalty=-.1), dict(l2=np.inf),
                dict(history="random"), dict(history="shuffle")):
        with pytest.raises(ValueError):
            engines.fit_paths("lightgbm", *data, **bad)
    with pytest.raises(ValueError, match="Only LightGBM"):
        engines.fit_paths("catboost", *data, penalty=.1)
    with pytest.raises(ValueError, match="both classes"):
        engines.fit_paths("lightgbm", x, np.zeros_like(y), query)
    with pytest.raises(ValueError, match="finite"):
        engines.fit_paths("lightgbm", x, y, np.full_like(query, np.nan))
    with pytest.raises(ValueError, match="finite"):
        engines.fit_paths("lightgbm", x * np.inf, y, query)
