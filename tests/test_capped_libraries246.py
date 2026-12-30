"""Numerical checks of the validation-only library controls on synthetic rows."""

import json
from math import comb

import numpy as np
import pytest

from research.canopy243 import race
from research.capped246 import libraries as lib
from research.horizon244 import trees


LIBS = ("catboost", "lightgbm", "xgboost")


@pytest.mark.parametrize("name,threads", zip(LIBS, ("thread_count", "num_threads", "nthread")))
@pytest.mark.parametrize("n", (128, 100000))
def test_numeric_stream(name, threads, n):
    assert lib.LIBS == LIBS
    expected = [race.proposal(name, n, 246011, i) for i in (1, 0, 4, 3, 2, 5, 6, 7, 8, 9, 10, 11)]
    configs = lib.proposals(name, n)
    assert json.loads(json.dumps(configs, allow_nan=False)) == expected
    assert len({json.dumps(p, sort_keys=True) for p in configs}) == 12
    assert all(p[threads] == 1 for p in configs)
    configs[0].clear()
    assert lib.proposals(name, n) == expected


def _data():
    x = np.random.default_rng(246).normal(size=(384, 4))
    y = (x[:, 0] + .25*x[:, 1] > 0).astype(int)
    return x[:256], y[:256], x[256:], y[256:]


def _check_game(name, native, sample, ref, length):
    """Compare the exported trees with all coalitions of the actual predictor."""
    forest = trees.prepare(name, native)
    assert len(forest.roots) == length
    base, phi = forest(sample, ref)
    p = len(ref)
    masks = (np.arange(1 << p)[:, None] >> np.arange(p)) & 1
    x = np.where(masks[None, :, :], sample[:, None, :], ref).reshape(-1, p)
    game = lib.wrap(name, native).decision_function(x).reshape(len(sample), -1)
    expected = np.zeros_like(phi)
    for j in range(p):
        for s in range(1 << p):
            if not s & (1 << j):
                gain = game[:, s | (1 << j)] - game[:, s]
                expected[:, j] += gain / (p*comb(p-1, s.bit_count()))
    tol = 2.e-6 if name == "xgboost" else 3.e-12
    np.testing.assert_allclose(base, game[:, 0], rtol=0., atol=tol)
    np.testing.assert_allclose(phi, expected, rtol=0., atol=tol)
    np.testing.assert_allclose(base + phi.sum(1), game[:, -1], rtol=0., atol=tol)


@pytest.mark.parametrize("name", LIBS)
@pytest.mark.parametrize("cap,reverse", [(5, False), (96, True)])
def test_native_prefix_curve_patience_repeat_and_explanation(name, cap, reverse, monkeypatch):
    x, y, xv, yv = _data()
    if reverse:
        # A reversed signal makes the first round best and forces the patience tail.
        yv = 1 - yv
    params = lib.proposals(name, len(x))[1]
    original = race.search.train
    history = []

    def observe(method, settings, features, labels, limit, valid, native_cols):
        assert method == name and settings == params and limit == cap
        assert features is x and labels is y and valid[0] is xv and valid[1] is yv
        assert not native_cols
        model, curve = original(method, settings, features, labels, limit, valid, native_cols)
        history.append(list(curve))
        return model, curve

    monkeypatch.setattr(race.search, "train", observe)
    args = name, params, x, y, xv, yv, cap
    native, curve = lib.train(*args)
    assert history == [curve]
    assert isinstance(curve, list) and all(type(v) is float for v in curve)
    length = int(np.argmin(curve)) + 1
    assert (len(curve), length) == ((51, 1) if reverse else (cap, cap))
    assert lib.count(name, native) == length
    raw = lib.wrap(name, native).decision_function(xv)
    assert raw.dtype == np.float64 and raw.shape == (len(xv),)
    loss = np.mean(np.logaddexp(0., raw) - yv*raw)
    tol = 2.e-7 if name == "xgboost" else 2.e-12
    assert loss == pytest.approx(min(curve), abs=tol)
    _check_game(name, native, xv[:6], x[0], length)

    repeated, curve2 = lib.train(*args)
    assert history == [curve, curve] and curve == curve2
    assert lib.count(name, repeated) == length
    np.testing.assert_array_equal(raw, lib.wrap(name, repeated).decision_function(xv))


@pytest.mark.parametrize("name", LIBS)
def test_interior_winner_equals_native_explicit_prefix(name):
    x, y, xv, yv = _data()
    yv[::4] = 1 - yv[::4]
    params = lib.proposals(name, len(x))[1]
    native, curve = lib.train(name, params, x, y, xv, yv, 30)
    best = int(np.argmin(curve)) + 1
    assert 1 < best < len(curve) == 30
    assert lib.count(name, native) == best
    reference, history = race.search.train(name, params, x, y, 30, (xv, yv), [])
    assert list(history) == curve
    outside = np.random.default_rng(42).normal(size=(41, x.shape[1]))
    if name == "catboost":
        expected = reference.predict(outside, prediction_type="RawFormulaVal",
                                     ntree_end=best, thread_count=1)
    elif name == "lightgbm":
        expected = reference.predict(outside, num_iteration=best, raw_score=True, num_threads=1)
    else:
        assert reference.num_boosted_rounds() == 30
        expected = reference.inplace_predict(outside, iteration_range=(0, best), predict_type="margin")
    np.testing.assert_array_equal(lib.wrap(name, native).decision_function(outside), expected)
    _check_game(name, native, outside[:4], x[0], best)


@pytest.mark.parametrize("name", LIBS)
def test_all_configurations_run_one_round(name):
    x, y, xv, yv = _data()
    for params in lib.proposals(name, len(x)):
        native, curve = lib.train(name, params, x, y, xv, yv, 1)
        assert len(curve) == lib.count(name, native) == 1
        raw = lib.wrap(name, native).decision_function(xv)
        assert np.mean(np.logaddexp(0., raw) - yv*raw) == pytest.approx(curve[0], abs=2.e-7)


def test_lightgbm_no_split_repeated_loss_keeps_one_tree():
    name = "lightgbm"
    x, y, xv, yv = _data()
    native, curve = lib.train(name, lib.proposals(name, len(x))[0], np.zeros_like(x), y, xv, yv, 80)
    assert len(curve) == 51 and len(set(curve)) == 1
    assert lib.count(name, native) == 1
    _check_game(name, native, xv[:3], x[0], 1)


def test_invalid_control_or_limits():
    with pytest.raises(ValueError):
        lib.train("unknown", {}, *_data(), 1)
    with pytest.raises(ValueError):
        lib.train("catboost", {}, *_data(), 0)
    with pytest.raises(ValueError):
        lib.proposals("unknown", 20)
    with pytest.raises(ValueError):
        lib.proposals("xgboost", -1)
