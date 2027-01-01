"""Synthetic-only tests for exact interventional games on the original fields."""

from itertools import permutations

import numpy as np
import pytest
from catboost import CatBoostClassifier

from research.carte258 import native_shap as ns
from research.energy255.native import frame
from research.guarded247 import audit


def _brute(query, refs, mapping, predict):
    """Average marginal differences over all original-field permutations."""
    p = max(mapping) + 1
    players = np.arange(p)
    games = []
    for mask in range(1 << p):
        present = ((mask >> players) & 1).astype(bool)
        hybrids = np.where(present[mapping], query[None], refs[:, None])
        raw = predict(hybrids.reshape(-1, query.shape[1]))
        games.append(raw.reshape(len(refs), len(query), -1))
    orders = list(permutations(players))
    result = np.zeros((*games[0].shape[:2], p, games[0].shape[-1]))
    for order in orders:
        code = 0
        for field in order:
            new = code | (1 << field)
            result[:, :, field] += games[new] - games[code]
            code = new
    return games[0][:, 0], result / len(orders)


def _check(out, task, train, test, groups, predict):
    bases, phi, design_hash, errors, times, ref = out
    query = test[:audit.N]
    d = audit.match.design(task, train, query, groups)
    expected = train[np.r_[d.background, d.reserve]]
    np.testing.assert_array_equal(ref, expected)
    assert design_hash == audit.data.digest(query, expected, np.asarray(groups, dtype=np.int64))
    exact_base, exact = _brute(query, ref, np.asarray(groups), predict)
    np.testing.assert_allclose(bases, exact_base, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(phi, exact, atol=1e-12, rtol=1e-12)
    assert len(errors) == len(times) == phi.shape[-1]
    assert max(errors) < 1e-11 and min(times) >= 0


def test_generic_grouping_dummy_fields_chunking_and_digest(monkeypatch):
    rng = np.random.default_rng(258)
    train = rng.integers(3, size=(95, 5)).astype(np.float32)
    test = rng.integers(3, size=(40, 5)).astype(np.float32)
    train[:, 4] = test[:, 4] = 4
    groups = [0, 1, 1, 2, 3]
    task = "new-source/258"
    calls = []

    def predict(x):
        calls.append(len(x))
        a, b, c, d, e = x.astype(float).T
        return np.column_stack((a*b, np.maximum(b - c, d), e, a*b*c*d, a+d, np.sin(c*d)))

    monkeypatch.setattr(ns, "BATCH", 48)
    first = ns.generic_games(task, train, test, groups, predict)
    assert len(calls) > 5 and max(calls) <= 48
    _check(first, task, train, test, groups, predict)
    np.testing.assert_array_equal(first[1][:, :, 3], 0.)
    monkeypatch.setattr(ns, "BATCH", 65536)
    second = ns.generic_games(task, train, test, groups, predict)
    np.testing.assert_array_equal(first[1], second[1])
    assert first[2] == second[2]


@pytest.mark.parametrize("p, cats", [(2, [0]), (3, [0, 1, 2]), (4, []), (4, [0, 2])])
def test_native_matches_direct_catboost_predictions(p, cats):
    rng = np.random.default_rng(258011)
    x = rng.normal(size=(640, p))
    for j in cats:
        x[:, j] = rng.integers(1, 12, size=len(x))
        x[600, j] = 0  # unseen rank
    train, test = x[:600], x[600:]
    groups = list(range(p))
    y = ((train[:, 0] % 2 + train[:, 1] % 2) > 1.8).astype(int)
    models = [CatBoostClassifier(iterations=12, depth=4, thread_count=1, random_seed=i,
                                 cat_features=cats, verbose=False, allow_writing_files=False,
                                 max_ctr_complexity=2).fit(frame(train, groups, cats), y)
              for i in [3, 5]]

    def direct(rows):
        table = frame(rows, groups, cats)
        return np.column_stack([m.predict(table, prediction_type="RawFormulaVal", thread_count=1)
                                for m in models])

    task = "new_native"
    out = ns.games(task, train, test, groups, cats, models)
    _check(out, task, train, test, groups, direct)
    generic = ns.generic_games(task, train, test, groups, direct)
    assert out[2] == generic[2]
    np.testing.assert_array_equal(out[0], generic[0])
    np.testing.assert_array_equal(out[1], generic[1])
    with pytest.raises(ValueError):
        ns.games(task, train, test, groups, [] if cats else [0], models)


def test_identical_rows_and_one_changed_field():
    train = np.zeros((8, 2))
    test = np.zeros((32, 2))
    test[1:, 0] = 1
    calls = []

    def predict(x):
        calls.append(len(x))
        return 2 + x

    base, phi, _, errors, _, _ = ns.generic_games("toy", train, test, [0, 1], predict)
    assert calls == [40]
    np.testing.assert_array_equal(base, 2.)
    np.testing.assert_array_equal(phi[:, 0], 0.)
    np.testing.assert_array_equal(phi[:, 1:, 0, 0], 1.)
    np.testing.assert_array_equal(phi[:, :, 1], 0.)
    assert errors == [0., 0.]


def test_top_width_and_batch_limit():
    p = 14
    train = np.zeros((8, p))
    test = np.ones((1, p))
    calls = []

    def predict(x):
        calls.append(len(x))
        return x.prod(axis=1, keepdims=True)

    _, phi, _, errors, _, _ = ns.generic_games("wide", train, test, range(p), predict)
    np.testing.assert_allclose(phi, 1/p, atol=1e-13)
    assert max(errors) < 1e-12
    assert max(calls) <= ns.BATCH
    with pytest.raises(ValueError):
        ns.generic_games("wide", np.zeros((8, 15)), np.ones((1, 15)), range(15), predict)


@pytest.mark.parametrize("bad", [lambda x: x[:, 0], lambda x: x[:-1],
                                 lambda x: np.full_like(x, np.nan)])
def test_bad_prediction_shape_and_nonfinite_logits(bad):
    with pytest.raises(ValueError):
        ns.generic_games("bad", np.ones((10, 4)), np.zeros((32, 4)), range(4), bad)
