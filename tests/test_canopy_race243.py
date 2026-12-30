"""Numerical smoke tests and controlled processor clocks for study 243."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from research.canopy243 import race as run


LIBS = ("catboost", "lightgbm", "xgboost")
SEED = 243011


@pytest.mark.parametrize("name,width,values", [
    ("catboost", "depth", (6, 8)),
    ("lightgbm", "num_leaves", (31, 127)),
    ("xgboost", "max_depth", (6, 8)),
])
def test_stream(name, width, values):
    p = [run.proposal(name, 1000, SEED, i) for i in range(32)]
    base = run.search.proposal(name, 1000, SEED, 0, False)[0]
    for i, eta in enumerate((.12, .09)):
        assert p[i] == dict(base, learning_rate=eta, **{width: values[i]})
    assert p[2:] == [run.search.proposal(name, 1000, SEED, i, False)[0]
                     for i in range(31) if i != 6]
    assert len({json.dumps(params, sort_keys=True) for params in p}) == 32
    with pytest.raises(ValueError):
        run.proposal(name, 1000, SEED, 32)


@pytest.mark.parametrize("name", LIBS)
def test_tiny_real_library_stream_on_synthetic_rows(name):
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=(160, 5))
    y = (x[:, 0] + x[:, 2] * x[:, 3] > 0).astype(int)
    args = name, SEED, x, y, np.arange(120), np.arange(120, 160), 4, 1
    m, d, c = run.race(*args)
    d, c = json.loads(json.dumps([d, c], allow_nan=False))
    assert run.audit(name, SEED, 120, 4, 1, d, c) == (c["cost_ns"] >= 1)
    fresh, details, _ = run.race(*args, replay=(len(d["trials"]), d["refits"]))
    assert details == d
    outside = rng.normal(size=(25, 5))
    raw = m.decision_function(outside)
    assert raw.shape == (25,) and raw.dtype == np.float64 and np.isfinite(raw).all()
    np.testing.assert_array_equal(raw, fresh.decision_function(outside))


def _script(monkeypatch, target=26, speed=1, replay=None):
    # 8 ns per search. At 16 ns a 10 ns estimate triggers a 3 ns refit.
    # Next trial wins and replaces it. The fourth trial ties the winner.
    now, attempted, trained = 0, [], []
    x = np.arange(30.).reshape(10, 3)
    y = np.arange(10) % 2
    tr, va = np.array([3, 5, 6, 0, 1, 4, 7, 8]), np.array([9, 2])

    def fake_train(name, params, z, labels, rounds, valid, cats):
        nonlocal now
        assert name == "catboost" and not cats
        assert params["thread_count"] == 1 and params["leaf_estimation_iterations"] == 10
        if valid is not None:
            i = len(attempted)
            attempted.append(params)
            now += 8 * speed
            np.testing.assert_array_equal(z, x[tr])
            np.testing.assert_array_equal(labels, y[tr])
            np.testing.assert_array_equal(valid[0], x[va])
            np.testing.assert_array_equal(valid[1], y[va])
            assert rounds == 4
            if i == 0:
                return None, [.7, .6, .5, .3]
            return None, [.5, .5] if i == 1 else [.2, .2, .3, .4]
        winner = attempted.index(params)
        trained.append((len(attempted) - 1, winner))
        assert rounds == (4 if winner == 0 else 1)
        np.testing.assert_array_equal(z, x)
        np.testing.assert_array_equal(labels, y)
        now += (3 if winner == 0 else 1) * speed

        def raw(a, prediction_type, thread_count):
            assert prediction_type == "RawFormulaVal" and thread_count == 1
            return np.full(len(a), winner, dtype=float)
        return SimpleNamespace(predict=raw), None

    with monkeypatch.context() as patch:
        patch.setattr(run, "time", SimpleNamespace(process_time_ns=lambda: now))
        patch.setattr(run.search, "train", fake_train)
        model, d, c = run.race("catboost", SEED, x, y, tr, va, 4, target, replay)
    np.testing.assert_array_equal(model.decision_function(x), np.full(len(x), d["indices"][0]))
    return d, c, trained


def _audit(d, c, target=26):
    return run.audit("catboost", SEED, 8, 4, target, d, c)


def test_displaced_refit_tie_and_replay(monkeypatch):
    d, c, trained = _script(monkeypatch)
    assert _audit(d, c)
    assert trained == [(1, 0), (2, 2)]
    assert d["refits"] == [1, 2] and len(d["trials"]) == 4
    assert d["indices"] == [2] and d["rounds"] == [1] and d["weights"] == [1.]
    assert c["full_ns"] == 36 and c["cost_ns"] == 33
    again, timings, repeated = _script(monkeypatch, target=1, speed=20, replay=(4, [1, 2]))
    assert again == d and repeated == trained
    assert timings["cost_ns"] == 660 and timings["full_ns"] == 720


@pytest.mark.parametrize("target,count,met", [(1, 2, True), (19, 2, True), (25, 3, True),
                                               (33, 4, True), (1000, 32, False)])
def test_budget_boundaries(monkeypatch, target, count, met):
    d, c, trained = _script(monkeypatch, target)
    assert len(d["trials"]) == count and _audit(d, c, target) is met
    if not met:
        assert trained == [(31, 2)] and c["cost_ns"] == 257


@pytest.mark.parametrize("path,value", [
    (("d", "trials", 2, "params", "thread_count"), 2),
    (("d", "trials", 2, "curve", 2), .9),
    (("d", "trials", 0, "evaluated"), 5),
    (("d", "trials", 0, "loss"), .1),
    (("d", "trials", 2, "rounds"), 2),
    (("d", "indices"), [3]),
    (("d", "weights"), [.5]),
    (("d", "curves_hash"), "bad"),
    (("d", "refits"), [2]),
    (("c", "cost_ns"), 36),
    (("c", "full_ns"), 35),
    (("c", "clock", 3, "refit_ns"), 1),
    (("c", "clock", 3, "search_ns"), -1),
])
def test_reject_modified_journal(monkeypatch, path, value):
    d, c, _ = _script(monkeypatch)
    row = {"d": d, "c": c}
    for part in path[:-1]:
        row = row[part]
    row[path[-1]] = value
    with pytest.raises(ValueError):
        _audit(d, c)


def test_reject_early_and_late_stops(monkeypatch):
    d, c, _ = _script(monkeypatch)
    with pytest.raises(ValueError, match="Continued"):
        _audit(d, dict(c, target_ns=25), 25)
    short = deepcopy(d)
    short["trials"].pop()
    with pytest.raises(ValueError, match="Early"):
        _audit(short, dict(c, clock=c["clock"][:-1]))


@pytest.mark.parametrize("schedule", [
    (1, [0]), (33, [1]), (2, []), (3, [1]), (4, [1, 1]), (4, [1, 2, 3]),
])
def test_invalid_replay(monkeypatch, schedule):
    with pytest.raises(ValueError):
        _script(monkeypatch, replay=schedule)


def test_no_overlapping_split_or_nonfinite_data():
    x = np.arange(30.).reshape(10, 3)
    y = np.arange(10) % 2
    with pytest.raises(ValueError, match="partition"):
        run.race("xgboost", SEED, x, y, np.arange(8), np.array([7, 8]), 4, 1)
    x[-1, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        run.race("xgboost", SEED, x, y, np.arange(8), np.array([8, 9]), 4, 1)
