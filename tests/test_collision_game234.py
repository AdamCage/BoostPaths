"""Direct permutation and analytic checks for the 234 diagnostics, without fits."""
from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest

from research.collision234 import game


COLS = np.array([4, 1, 6, 2, 0])


def _zeros(x):
    return np.zeros(len(x))


def _null(x, ref):
    return np.zeros_like(x)


def test_all_720_orders_on_an_arbitrary_game():
    rng = np.random.default_rng(234)
    scores = rng.normal(size=(4, 32, 64))
    expected = np.zeros((4, 32, 6))
    for order in permutations(range(6)):
        mask = 0
        for j in order:
            nxt = mask | 1 << j
            expected[..., j] += scores[..., nxt] - scores[..., mask]
            mask = nxt
    np.testing.assert_allclose(game._shapley(scores), expected/720, rtol=0., atol=2e-14)


def test_pooled_player_is_not_a_sum_of_individual_shapley_values():
    # The signal field 4 interacts with two different nuisance fields.
    # This unanimity game pays each of two groups 1/2 or each of three
    # individual columns 1/3, depending on which players can enter together.
    x, z = np.zeros((4, 8)), np.ones((32, 8))

    def predict(v):
        return 2. + v[:, 4]*v[:, 5]*v[:, 7]

    def native(v, reference, groups):
        if groups is None:
            phi = np.zeros_like(v)
            phi[:, [4, 5, 7]] = 1./3
        else:
            np.testing.assert_array_equal(groups, [4, 1, 3, 5, 0, 5, 2, 5])
            phi = np.zeros((len(v), 6))
            phi[:, [0, 5]] = .5
        return 2., phi

    def truth(v):
        return v[:, 4]

    def exact(v, ref):
        out = np.zeros_like(v)
        out[:, 4] = v[:, 4]-ref[4]
        return out

    model = SimpleNamespace(decision_function=predict, explain=native)
    r = game.evaluate(model, x, z, COLS, truth, exact, True)
    assert r["native_gap"] < 1e-14 and r["efficiency"] < 1e-14
    assert (r["error"], r["off"], r["zero"]) == pytest.approx((1., .5, 1.))
    assert (r["native_error"], r["native_off"]) == pytest.approx((4./3, 2./3))


def test_dummy_fifth_field_stays_separate_at_width_128():
    x, z = np.zeros((4, 128)), np.ones((32, 128))
    fn = lambda v: v[:, COLS[4]] - v[:, 127]
    r = game.evaluate(SimpleNamespace(decision_function=fn), x, z, COLS, _zeros, _null, False)
    assert r["zero"] == 0.
    assert r["error"] == pytest.approx(2.) and r["off"] == pytest.approx(1.)
    assert all(r[k] is None for k in ("native_gap", "native_off", "native_error"))


def test_reference_cancellation_precedes_norms_but_not_native_gap():
    x, z = np.zeros((4, 8)), np.zeros((32, 8))
    x[:, 4] = x[:, 7] = [-1., 1., 2., -2.]

    def truth(v):
        return 2.*v[:, 4]

    def exact(v, ref):
        result = np.zeros_like(v)
        result[:, 4] = 2.*(v[:, 4]-ref[4])
        return result

    def wrong_native(v, reference, groups):
        k = 8 if groups is None else 6
        phi = np.zeros((len(v), k))
        # A mass transfer preserves the sum, but disagrees on each reference.
        phi[:, 0 if groups is not None else 7] = -reference[7]
        return reference[7], phi

    model = SimpleNamespace(decision_function=lambda v: v[:, 7], explain=wrong_native)
    out = game.evaluate(model, x, z, COLS, truth, exact, True)
    for k in ("off", "error", "zero", "native_error", "native_off"):
        assert out[k] == pytest.approx(0., abs=1e-14)
    assert out["native_gap"] == pytest.approx(2.)


def test_exact_parity_with_dummy_and_shifted_thresholds():
    rng = np.random.default_rng(23402)
    x, z = rng.normal(size=(6, 8)), rng.normal(size=(49, 8))
    idx = COLS[:4]

    def sign(v):
        return np.where(v[..., idx] > .2, 1., -1.)

    def truth(v):
        return sign(v).prod(axis=1)

    def exact(v, ref):
        changed = sign(v) != sign(ref)
        d = (truth(v)-sign(ref).prod()) / np.maximum(changed.sum(axis=1), 1)
        out = np.zeros_like(v)
        out[:, idx] = changed*d[:, None]
        return out

    oracle = SimpleNamespace(decision_function=truth)
    r = game.evaluate(oracle, x, z, COLS, truth, exact, False)
    assert r["error"] < 1e-14 and r["off"] == 0. and r["zero"] > 0.
    x[4:] = z[32:] = np.nan
    assert game.evaluate(oracle, x, z, COLS, truth, exact, False) == r
    empty = game.evaluate(SimpleNamespace(decision_function=_zeros), x, z, COLS, truth, exact, False)
    assert r["game"] == empty["game"] and r["phi"] != empty["phi"]
    assert empty["error"] == r["zero"]
    assert len(bytes.fromhex(r["game"])) == len(bytes.fromhex(r["phi"])) == 32


def test_signed_noise_can_cancel_inside_one_group():
    x, z = np.zeros((4, 8)), np.ones((32, 8))

    def native(v, reference, groups):
        if groups is not None:
            return 0., np.zeros((len(v), 6))
        phi = np.zeros_like(v)
        phi[:, 5], phi[:, 7] = 3., -3.
        return 0., phi

    m = SimpleNamespace(decision_function=lambda v: 3.*(v[:, 5]-v[:, 7]), explain=native)
    r = game.evaluate(m, x, z, COLS, _zeros, _null, True)
    assert r["error"] == r["off"] == r["native_gap"] == 0.
    assert r["native_error"] == r["native_off"] == 6.


@pytest.mark.parametrize("cols", [[0, 1, 2, 3], [0, 1, 2, 3, 3], [0, 1, 2, 3, 8],
                                 [0, 1, 2, 3, -1], [0., 1., 2., 3., 4.]])
def test_bad_columns_are_rejected(cols):
    with pytest.raises(ValueError):
        game.evaluate(None, np.ones((4, 8)), np.ones((32, 8)), cols, _zeros, _null, False)


def test_inconsistent_truth_is_detected_before_model_call():
    with pytest.raises(ValueError, match="Analytic truth"):
        game.evaluate(None, np.zeros((4, 8)), np.ones((32, 8)), COLS,
                      lambda v: v[:, 2], _null, False)


def test_wrong_baseline_and_nonfinite_prediction_are_rejected():
    x, z = np.zeros((4, 8)), np.ones((32, 8))
    bad = SimpleNamespace(decision_function=_zeros, explain=lambda *a, **k: (1., np.zeros((32, 6))))
    with pytest.raises(ValueError, match="native"):
        game.evaluate(bad, x, z, COLS, _zeros, _null, True)
    bad.decision_function = lambda v: np.full(len(v), np.nan)
    with pytest.raises(ValueError, match="finite"):
        game.evaluate(bad, x, z, COLS, _zeros, _null, False)
