"""082. Check packed row-wise inference against the original frozen estimators."""
import csv
import json

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from boostpaths.compiled import compile_predictor
from boostpaths.contrast import ContrastBoost, Direction, Step, Tree
from boostpaths.pathcontrast import PathContrastBoost
from boostpaths.pulse import PulseBoost, PulsePath


def _data():
    rng = np.random.default_rng(82042)
    x = rng.normal(size=(144, 7))
    y = np.where(x[:, 0] + np.sign(x[:, 1] * x[:, 2]) > 0, "yes", "no")
    return x, y, rng.normal(size=(37, 7))


def _check(model, query):
    packed = compile_predictor(model)
    np.testing.assert_allclose(packed.decision_function(query), model.decision_function(query),
                               rtol=0, atol=1e-10)
    np.testing.assert_allclose(packed.predict_proba(query), model.predict_proba(query),
                               rtol=0, atol=1e-10)
    np.testing.assert_array_equal(packed.predict(query), model.predict(query))
    assert packed.nbytes_ > 0 and all(not arr.flags.writeable for arr in packed._data)


@pytest.mark.parametrize("kind", [PulsePath, PulseBoost, ContrastBoost, PathContrastBoost])
def test_fitted_paths_and_weighted_margin(kind):
    x, y, query = _data()
    model = kind(random_state=7, n_estimators=7).fit(x, y)
    _check(model, np.asfortranarray(query))
    _check(model, query[:1].astype(np.float32))
    _check(model, x[::-3])


def test_all_directions_recurrence_and_threshold_equality():
    x, y, query = _data()
    model = PulsePath(n_estimators=1).fit(x, y)
    ids = np.array([4, 1, 5, 0])
    w = np.array([-0.8, 0.3, -0.75, 1.25])
    directions = [
        Direction("linear", ids, w),
        Direction("product2", ids[:2], w[:2]),
        Direction("product3", ids[:3], w[:3]),
        Direction("product4", ids, w),
        Direction("neuron", ids, w),
        Direction("spectral", ids, np.vstack((w, w[::-1]))),
        Direction("state", ids, w, state=-0.5),
        Direction("state", ids, w, state=0.5),
    ]
    model.steps_ = []
    for depth, c in enumerate([None, *directions]):
        if c is not None:
            c.slope, c.offset = -0.41, 0.11
        tree = Tree(np.arange(depth) % x.shape[1], np.zeros(depth),
                    np.linspace(-0.2, 0.4, 1 << depth))
        model.steps_.append(Step(tree, c, 0.6, 0.0))
    query[:3] = 0.0
    query[0, ids] = w
    query[1, ids] = np.nextafter(w, np.inf)
    query[2, ids] = np.nextafter(w, -np.inf)
    query[3] = 100.0
    query[4] = -100.0
    _check(model, query)


@pytest.mark.parametrize("depth", [1, 4, 6, 8])
def test_fixed_tree_loop(depth):
    x, y, query = _data()
    model = ContrastBoost(n_estimators=3, policy="tree", depth=depth).fit(x, y)
    _check(model, query)
    _check(model.fit(np.zeros_like(x), y), query)


def test_snapshot_survives_refit_and_rejects_bad_inputs():
    x, y, query = _data()
    model = PulseBoost(n_estimators=3)
    with pytest.raises(NotFittedError):
        compile_predictor(model)
    with pytest.raises(TypeError):
        compile_predictor(object())
    model.fit(x, y)
    expected = model.decision_function(query)
    packed = compile_predictor(model)
    model.estimators_[0].steps_[0].tree.values[:] = 99
    model.weights_[:] = 0
    model.fit(x, y[::-1])
    np.testing.assert_allclose(packed.decision_function(query), expected, atol=1e-10, rtol=0)
    with pytest.raises(ValueError):
        packed.decision_function(query[:, :-1])
    with pytest.raises(ValueError):
        packed.decision_function(query * np.nan)
    model.estimators_[0].steps_[0].tree.columns[0] = 100
    with pytest.raises(ValueError, match="indices"):
        compile_predictor(model)


def test_archived_predictions_match_080():
    pytest.importorskip("xgboost")
    pytest.importorskip("lightgbm")
    from research.predict082 import run

    assert json.loads((run.ROOT / "checksums.json").read_bytes()) == run.checksums()
    with (run.ROOT / "runs.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 108
    run.summarize(rows)
    rows[0]["pred_hash"] = "0" * 64
    with pytest.raises(ValueError):
        run.summarize(rows)
