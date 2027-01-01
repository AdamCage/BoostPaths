"""Synthetic fixed-reference checks. No fitting or external data."""
import json

import numpy as np
import pytest

from research.relay259 import games


def _quadratic(x):
    return 3. + x.sum(axis=1) + x[:, 0]*x[:, 1]


def _exact(x, r):
    v = x - r
    v[:, :2] *= 1 + .5*(x[:, 1::-1] + r[1::-1])
    return _quadratic(r[None])[0], v


@pytest.mark.parametrize("p", [3, 10, 11, 23])
def test_common_design_reconstruction_and_reference_protocol(p):
    rng = np.random.default_rng(42)
    train = rng.integers(0, 5, size=(84, p)).astype(float)
    test = rng.integers(0, 5, size=(40, p)).astype(float)
    # Zero changes, a single change and several dummy players.
    train[:, 7:] = test[:, 7:] = 0.
    plan = games.match.design("toy", train, test[:32], range(p))
    refs = train[np.r_[plan.background, plan.reserve]]
    test[:8] = refs
    test[8] = refs[0]
    test[8, 0] += 1
    calls = []

    def exact(x, r):
        np.testing.assert_array_equal(x, test[:32])
        np.testing.assert_array_equal(r, refs[len(calls)])
        calls.append(r)
        return _exact(x, r)

    result = games.audit("toy", train, test, _quadratic, exact)
    plain = games.audit("toy", train, test[:32], _quadratic)
    assert len(calls) == 8 and result["kind"] == ("exact" if p <= 10 else "sample")
    assert all(plain[k] is None for k in ("mae", "cross", "exact_display"))
    assert all(plain[k] == result[k] for k in plain if plain[k] is not None)
    assert result["error"] < 1.e-10 and result["mae"] <= result["cross"] < 1.e-10
    assert result == json.loads(json.dumps(result, allow_nan=False))
    if p <= 10:
        assert result["exact_display"] is None
        assert result["design"] == games.digest(test[:32], refs, plan.groups)
    else:
        assert all(result[k] == v for k, v in result["exact_display"].items())


def test_sampled_triple_credit_matches_last_arrival_with_reversed_paths(monkeypatch):
    # Only three changing players. The sampled unanimity game pays the last
    # arrival. Its exact Shapley value is 1/3 for each changing player.
    p = 13
    train, test = np.zeros((11, p)), np.zeros((32, p))
    active = np.array([3, 5, 11])
    test[:, active] = 1.
    calls = []

    def predict(x):
        calls.append(len(x))
        return x[:, active].prod(axis=1)

    def exact(x, r):
        return 0., x/3

    order = games._orders("triple", p)
    assert order.shape == (8, 32, 8, p)
    np.testing.assert_array_equal(order[:, :, :4, ::-1], order[:, :, 4:])
    assert len(np.unique(order[:, :, 0].reshape(-1, p), axis=0)) == 8*32
    ranks = np.argsort(order, axis=-1)[..., active]
    winners = np.argmax(ranks, axis=-1)
    expected = np.zeros((8, 32, p))
    for i, k in enumerate(active):
        expected[:, :, k] = (winners == i).mean(axis=-1)
    result = games.audit("triple", train, test, predict, exact)
    assert max(calls) <= 6  # Six distinct interior coalitions across all paths.
    assert result["digest"] == games.digest(np.zeros(8), expected)
    assert result["design"] == games.digest(test, train[:8], np.arange(p), order)
    assert result["exact_display"]["design"] == result["design"]
    error = np.abs(expected - test/3)
    assert result["mae"] == pytest.approx(error.mean()) and result["cross"] == pytest.approx(error.max())
    assert result["error"] == 0. and result["mae"] > 0.
    monkeypatch.setattr(games, "BATCH", 31)
    assert games.audit("triple", train, test, predict, exact) == result
    assert games.audit("triple", train, test, _quadratic)["design"] == result["design"]


@pytest.mark.parametrize("p", [10, 40])
def test_batches_and_zero_or_one_active_field(monkeypatch, p):
    rng = np.random.default_rng(42)
    train, test = rng.normal(size=(8, p)), rng.normal(size=(32, p))
    calls = []

    def predict(x):
        calls.append(len(x))
        return x[:, 0] - x[:, 1]

    games.audit("many", train, test, predict)
    assert len(calls) > 5 and max(calls) <= 32768
    calls.clear()
    monkeypatch.setattr(games, "BATCH", 16)
    train.fill(0.)
    test.fill(0.)
    test[1:, 0] = 1.
    result = games.audit("one", train, test, predict)
    assert max(calls) <= 2 and result["error"] == 0.
    assert result["digest"] == games.digest(np.zeros(8), np.broadcast_to(test, (8, 32, p)))


def test_reject_invalid_predictors_and_inconsistent_exact_values():
    train, test = np.zeros((8, 3)), np.ones((32, 3))
    for invalid in (lambda x: x, lambda x: np.full(len(x), np.inf)):
        with pytest.raises(ValueError, match="finite logit"):
            games.audit("bad", train, test, invalid)
    with pytest.raises(ValueError, match="reconstruction"):
        games.audit("bad", train, test, _quadratic, lambda x, r: (3., x))
    with pytest.raises(ValueError, match="enumeration"):
        games.audit("bad", train, test, _quadratic, lambda x, r: (3., x+[1., 0., 0.]))
