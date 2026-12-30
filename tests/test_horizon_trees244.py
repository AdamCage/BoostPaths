"""244. Check all hybrid rows with the native prediction APIs."""

import json
from math import factorial

import numpy as np
import pytest
import xgboost as xgb

from research.horizon244.trees import explain, prepare
from research.hybrid071.baselines import _configs, _train


LIBS = ("catboost", "lightgbm", "xgboost")


def _fit(name, x, y, rounds=9, **changes):
    p = _configs(name, len(x), 244019)[0]
    if name == "catboost":
        p.update(leaf_estimation_iterations=10)
    p.update(changes)
    return _train(name, p, x, y, rounds)[0]


def _raw(name, model, z):
    if name == "catboost":
        a = model.predict(z, prediction_type="RawFormulaVal", thread_count=1)
    elif name == "lightgbm":
        a = model.predict(z, raw_score=True, num_threads=1)
    else:
        a = model.inplace_predict(z, predict_type="margin")
    return np.asarray(a, dtype=np.float64)


def _xgb_leaf_sums(model, z):
    """Alternate XGBoost oracle, no float32 ensemble accumulation.

    The native model supplies the leaf IDs. The human-readable dump supplies
    the leaf scores independently of save_raw(). The intercept cancels.
    """
    leaf = model.predict(xgb.DMatrix(z, nthread=1), pred_leaf=True)
    leaf = leaf.reshape(len(z), -1).astype(int)
    result = np.zeros(len(z), float)
    for t, text in enumerate(model.get_dump(dump_format="json")):
        queue = [json.loads(text)]
        table = {}
        while queue:
            node = queue.pop()
            if "leaf" in node:
                table[node["nodeid"]] = float(np.float32(node["leaf"]))
            else:
                queue.extend(node["children"])
        result += np.array([table[j] for j in leaf[:, t]])
    return result


def _shapley(game, d):
    phi = np.zeros((len(game), d))
    for s in range((1 << d)-1):
        k = s.bit_count()
        weight = factorial(k)*factorial(d-k-1)/factorial(d)
        for j in range(d):
            if not s & (1 << j):
                phi[:, j] += weight * (game[:, s | (1 << j)] - game[:, s])
    return phi


def _check(name, model, sample, ref, prepared=None):
    n, d = sample.shape
    masks = (np.arange(1 << d)[:, None] >> np.arange(d)) & 1
    hybrids = np.where(masks[None, :, :], sample[:, None, :], ref).reshape(-1, d)
    game = _raw(name, model, hybrids).reshape(n, -1)
    expected = _shapley(game, d)
    base, phi = (explain(name, model, sample, ref) if prepared is None
                 else prepared(sample, ref))
    assert isinstance(base, float) and phi.dtype == np.float64 and phi.shape == (n, d)
    tol = 3.e-6 if name == "xgboost" else 3.e-12
    np.testing.assert_allclose(base, game[:, 0], rtol=0., atol=tol)
    np.testing.assert_allclose(phi, expected, rtol=0., atol=tol)
    np.testing.assert_allclose(base + phi.sum(1), game[:, -1], rtol=0., atol=tol)
    if name == "xgboost":
        sums = _xgb_leaf_sums(model, hybrids).reshape(n, -1)
        np.testing.assert_allclose(phi, _shapley(sums, d), rtol=0., atol=2.e-13)
    return base, phi


@pytest.mark.parametrize("name", LIBS)
def test_native_coalitions_multiple_references_and_nonnative_layout(name):
    rng = np.random.default_rng(244011)
    x = rng.normal(size=(370, 5))
    x[:, 2] = np.round(x[:, 2])
    y = (x[:, 0]*x[:, 1]+.6*x[:, 2]-.7*x[:, 3]+x[:, 4] > .55).astype(int)
    model = _fit(name, x, y)
    if name == "catboost":
        model.set_scale_and_bias(1.46, -.37)
    prepared = prepare(name, model)
    sample = x[30:2:-3]
    before = sample.copy()
    for ref in (x[30], x[7], np.zeros(5), x[-1]):
        base, phi = _check(name, model, sample, ref, prepared)
        np.testing.assert_array_equal(phi[sample == ref], 0.)
        if np.array_equal(ref, sample[0]):
            np.testing.assert_array_equal(phi[0], 0.)
    np.testing.assert_array_equal(before, sample)
    empty, no_rows = prepared(sample[:0], x[-1])
    assert empty == base and no_rows.shape == (0, 5)


@pytest.mark.parametrize("name", LIBS)
def test_repeated_splits_same_player_and_ignored_columns(name):
    u = np.linspace(-2., 2., 321)
    x = np.column_stack((u, np.ones_like(u), np.zeros_like(u)))
    y = ((u < -1.1) | ((u > -.45) & (u < .06)) | (u > .95)).astype(int)
    model = _fit(name, x, y, 4)
    sample = x[::19]
    assert len(np.unique(_raw(name, model, sample))) > 2
    _, phi = _check(name, model, sample, x[73])
    np.testing.assert_array_equal(phi[:, 1:], 0.)
    # One player however many thresholds are crossed along its route.
    raw = _raw(name, model, np.vstack((x[73], sample)))
    np.testing.assert_allclose(phi[:, 0], raw[1:]-raw[0], rtol=0., atol=1.e-6)


@pytest.mark.parametrize("name", LIBS)
def test_equal_threshold_and_rounding_on_both_sides(name):
    x = np.repeat([.125, .375], 70).reshape(-1, 1)
    model = _fit(name, x, (x[:, 0] > .2).astype(int), 1)
    if name == "catboost":
        cut = model.get_borders()[0][0]
    elif name == "lightgbm":
        cut = model.dump_model()["tree_info"][0]["tree_structure"]["threshold"]
    else:
        cut = float(np.float32(json.loads(model.get_dump(dump_format="json")[0])["split_condition"]))
    narrow = np.float32(cut)
    rows = np.array([0., np.nextafter(narrow, np.float32(-np.inf)), np.nextafter(cut, -np.inf),
                     cut, np.nextafter(cut, np.inf), np.nextafter(narrow, np.float32(np.inf)),
                     1.]).reshape(-1, 1)
    raw = _raw(name, model, rows)
    assert raw[0] != raw[-1]
    assert raw[3] == raw[-1 if name == "xgboost" else 0]
    if name == "lightgbm":
        assert raw[2] == raw[0] and raw[4] == raw[-1]
    else:
        assert raw[2] == raw[3] == raw[4]
    _check(name, model, rows, rows[3])


@pytest.mark.parametrize("name", LIBS)
def test_wide_numeric_input_and_two_active_columns_past_64(name):
    # As in YearPredictionMSD the feature count exceeds a machine word.
    # The independent oracle enumerates only these two varying columns.
    x = np.zeros((128, 90))
    x[:, 67] = np.arange(len(x)) % 2
    x[:, 85] = (np.arange(len(x)) // 2) % 2
    y = (x[:, 67] + x[:, 85] > 1.).astype(int)
    model = _fit(name, x, y, 4)
    base, phi = explain(name, model, x[:4], x[0])
    game = _raw(name, model, x[:4])
    assert game[0] != game[3]
    np.testing.assert_array_equal(np.delete(phi, (67, 85), axis=1), 0.)
    tol = 1.e-6 if name == "xgboost" else 1.e-12
    np.testing.assert_allclose(base+phi.sum(1), game, atol=tol, rtol=0.)
    np.testing.assert_allclose(phi[3, [67, 85]], _shapley(game[None, :], 2)[0],
                               atol=tol, rtol=0.)


@pytest.mark.parametrize("name,params", [
    ("catboost", dict(depth=0)),
    ("lightgbm", dict(min_data_in_leaf=2000)),
    ("xgboost", dict(min_child_weight=1.e7, base_score=.311)),
])
def test_constant_trees_and_nonzero_start(name, params):
    rng = np.random.default_rng(244029)
    x = rng.normal(size=(90, 2))
    model = _fit(name, x, (np.arange(len(x)) % 3 == 1).astype(int), 3, **params)
    base, phi = _check(name, model, x[::12], x[1])
    assert abs(base) > .1
    np.testing.assert_array_equal(phi, 0.)


def test_prepare_snapshots_the_model_and_checks_the_contract():
    x = np.arange(240., dtype=float).reshape(120, 2)
    y = (x[:, 0] > 170.).astype(int)
    model = _fit("catboost", x, y, 2)
    prepared = prepare("catboost", model)
    original = prepared(x[:4], x[-1])
    model.set_scale_and_bias(.25, 4.)
    now = prepared(x[:4], x[-1])
    assert now[0] == original[0]
    np.testing.assert_array_equal(now[1], original[1])
    assert explain("catboost", model, x[:4], x[-1])[0] != original[0]
    with pytest.raises(ValueError):
        prepare("unknown", model)
    for sample, ref in [(x, x[:1]), (x[:, :1], x[0]), (x, [1., np.nan]),
                        (x[0], x[0]), ([[np.inf, 0.]], x[0])]:
        with pytest.raises(ValueError):
            prepared(sample, ref)
