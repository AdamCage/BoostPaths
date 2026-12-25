"""Eligibility of cached candidates, nesting and tie order in stage 033."""
import numpy as np
import pytest

pytest.importorskip("numba")
pytest.importorskip("lightgbm")
from boostpaths import random_holdout as rh


def test_select_validates_ties_cache_and_the_full_grid():
    scores = np.ones((3, 6, 24, 16))
    for i in range(3):
        scores[i, 0, 1 + 3*i, 9:] = 0
        scores[i, 0, 2 + 3*i, 0] = 0
    picks = rh.select(scores)
    np.testing.assert_array_equal(picks[:, 0], [[1, 9], [4, 9], [7, 9]])
    assert not picks[:, 1:].any()
    with pytest.raises(ValueError):
        rh.select(scores[..., :-1])
    for m, p, value, error in [(4, 3, 2., AssertionError), (3, 1, 2., AssertionError),
                                (1, 4, -1., ValueError), (0, 7, np.nan, ValueError)]:
        invalid = scores.copy()
        invalid[2, m, p, 0] = value
        with pytest.raises(error):
            rh.select(invalid)


def test_inner_training_and_validation_are_disjoint_and_row_weighted(monkeypatch):
    y = np.arange(78) % 2
    X = np.arange(len(y))[:, None]
    train, test, b = rh.spec(rh.TASKS[0], y, 2)
    assert b == 33_003_000
    blocks = rh.h.folds(y[train], 3, b)
    calls = set()

    def candidate(method, profile, A, u, seed, length):
        r, j = divmod(seed - b - 1, 10)
        assert r in range(3) and j in range(3) and length == 128
        fit, val = blocks[j]
        np.testing.assert_array_equal(A, X[train[fit]])
        np.testing.assert_array_equal(u, y[train[fit]])
        assert not np.intersect1d(A[:, 0], test).size
        key = (method, profile, r, j)
        assert key not in calls
        calls.add(key)
        return train[val]

    def prefixes(method, expected, V):
        np.testing.assert_array_equal(V[:, 0], expected)
        return np.tile(V / 11., (1, 16))

    monkeypatch.setattr(rh, "candidate", candidate)
    monkeypatch.setattr(rh.h, "prefixes", prefixes)
    scores = rh.tune(X[train], y[train], b)
    assert len(calls) == 768
    assert {seed for m, p, seed, j in calls if m == "lightgbm"} == {0, 1, 2}
    assert all(r == 0 for m, p, r, j in calls if m in ("zero", "standard"))
    expected = np.logaddexp(0., (1 - 2*y[train]) * train / 11.).mean()
    np.testing.assert_allclose(scores, expected, atol=1e-14, rtol=0.)
    assert not rh.select(scores).any()


@pytest.mark.parametrize("method", ["gaussian", "moment"])
def test_new_candidates_reproduce_zero_strength_and_prefix(method):
    rng = np.random.default_rng(998)
    X = rng.normal(size=(130, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(float)
    ref = rh.candidate("standard", 12, X[:100], y[:100], 1, 16)
    uncharged = rh.candidate(method, 12, X[:100], y[:100], 2, 16)
    np.testing.assert_array_equal(ref.margin(X[100:]), uncharged.margin(X[100:]))
    full = rh.candidate(method, 13, X[:100], y[:100], 40, 128)
    small = rh.candidate(method, 13, X[:100], y[:100], 40, 16)
    z = rh.h.prefixes(method, full, X[100:])
    np.testing.assert_allclose(z[:, 1], small.margin(X[100:]), atol=1e-14, rtol=0.)
