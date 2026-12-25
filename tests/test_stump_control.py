"""Synthetic unit fixtures only. No panel access or experiment runner."""
import numpy as np
import pytest
from scipy.special import expit, logit

from boostpaths.stump_control import MODES, StumpControl


def _design():
    # A finite ordinal feature, a weaker binary signal, and one constant.
    a = np.repeat(np.arange(4), 24)
    b = np.tile(np.repeat([0, 1], 12), 4)
    x = np.column_stack((a, b, np.ones_like(a)))
    y = (np.arange(len(a)) % 12 < 1 + 2*a + 3*b).astype(int)
    q = np.array([[0, 0, 1], [1.1, 0, 1], [1, 1, 1], [3, 1, 1]])
    return x, y, q, [[1., -.1, 0., 2.5, 1.], [.5], [1.]]


@pytest.mark.parametrize("mode", MODES)
def test_independent_row_enumeration(mode):
    """Compare every threshold on the path, not just the first winner."""
    x, y, q, cuts = _design()
    sim = StumpControl(x, y, q, cuts)
    path = sim.fit(mode, rounds=10, seed=19, trace=True)
    assert path.n_trees == len(path.steps) == 10
    assert path.reason == "budget"
    assert not path.fallback.any()
    np.testing.assert_array_equal(sim.feature, [0, 0, 0, 0, 1, 2])
    np.testing.assert_array_equal(sim.threshold, [2.5, 1., 0., -.1, .5, 1.])
    z = np.full(len(y), logit(y.mean()))
    qt = np.full(len(q), logit(y.mean()))
    d = np.zeros(len(y))
    rng = np.random.default_rng(19)
    for k, s in enumerate(path.steps):
        assert s.t == k+1
        np.testing.assert_allclose(path.train[:, k], z, atol=1e-12, rtol=0.)
        np.testing.assert_allclose(path.test[:, k], qt, atol=1e-12, rtol=0.)
        p = expit(z)
        g, h = p-y, p*(1.-p)
        shuffled = rng.permutation(d) if k >= 2 else d

        def step(rows):
            G = g[rows].sum()
            H = h[rows].sum()+3.
            return G**2/H, -.07*G/H

        base, vp = step(slice(None))
        expected, updates, test_updates = [], [], []
        for i, (j, cut) in enumerate(zip(sim.feature, sim.threshold, strict=True)):
            left = x[:, j] <= cut
            assert sim.n_left[i] == left.sum()
            valid = all(r.sum() >= 10 and h[r].sum() >= 1. for r in (left, ~left))
            assert s.valid[i] == valid
            gl, vl = step(left)
            gr, vr = step(~left)
            v = np.where(left, vl, vr)
            gain = gl+gr-base
            np.testing.assert_allclose(
                [s.left[i], s.right[i], s.parent, s.hessian_left[i], s.hessian_right[i], s.gain[i]],
                [vl, vr, vp, h[left].sum(), h[~left].sum(), gain], atol=1e-12, rtol=0.)
            scores = {"standard": gain}
            for rule, center in [("history", d), ("zero", np.zeros_like(d)), ("shuffle", shuffled)]:
                # Deliberately retain the constant term in sums of squares.
                change = ((v-center)**2).sum() - ((vp-center)**2).sum()
                scores[rule] = gain if k < 2 else gain - .5/.07*max(0., change)
                np.testing.assert_allclose(
                    [getattr(s, "delta_"+rule)[i], getattr(s, rule)[i]],
                    [change, scores[rule]], atol=1e-12, rtol=0.)
            expected.append(scores[mode] if valid else -np.inf)
            updates.append(v)
            test_updates.append(np.where(q[:, j] <= cut, vl, vr))
        best = int(np.argmax(expected))
        assert expected[best] > 0
        assert path.choice[k] == s.winner(mode) == best
        d = updates[best]
        z += d
        qt += test_updates[best]
    np.testing.assert_allclose(path.train[:, -1], z, atol=1e-12, rtol=0.)
    np.testing.assert_allclose(path.test[:, -1], qt, atol=1e-12, rtol=0.)
    np.testing.assert_array_equal(path.repeats[1:], path.choice[1:] == path.choice[:-1])


def test_mask_recomputes_weights_and_switches_to_best_distinct_id():
    sim = StumpControl(*_design())
    mask = np.array([True, True, False, True, False, False])
    r = sim.fit(rounds=len(mask), repeat_mask=mask, trace=True)
    assert r.n_trees == len(mask) and not r.fallback.any()
    assert not r.repeats[0]
    np.testing.assert_array_equal(r.repeats[1:], mask[1:])
    assert not np.allclose(r.train[:, 1]-r.train[:, 0], r.train[:, 2]-r.train[:, 1])
    for k in range(1, len(mask)):
        if not mask[k]:
            state = r.steps[k]
            ok = state.valid & (np.arange(len(state.gain)) != r.choice[k-1])
            assert r.choice[k] == np.argmax(np.where(ok, state.gain, -np.inf))


def test_override_single_decision_then_plain_refit_and_frozen_padding():
    sim = StumpControl(*_design())
    reference = sim.fit(rounds=9, trace=True)
    state = reference.steps[2]
    choices = np.flatnonzero(state.valid & (state.gain > 0))
    forced = next(i for i in choices if i != reference.choice[2])
    alt = sim.fit(rounds=9, overrides={3: forced}, stop_after=7, trace=True)
    assert alt.n_trees == 7 and len(alt.steps) == 7
    assert alt.reason == "stop_after" and not alt.fallback.any()
    np.testing.assert_array_equal(reference.train[:, :3], alt.train[:, :3])
    assert alt.choice[2] == forced and not np.allclose(alt.train[:, 3], reference.train[:, 3])
    for k in range(3, 7):
        assert alt.choice[k] == alt.steps[k].winner("standard")
    assert np.all(alt.choice[7:] == -1) and not alt.repeats[7:].any()
    for raw in (alt.train, alt.test):
        assert np.all(raw[:, 7:] == raw[:, 7, None])
    for mode in MODES:
        arm = sim.fit(mode, rounds=9, seed=42)
        single = sim.fit(rounds=9, seed=42, overrides={3: mode, 4: "stop"})
        np.testing.assert_array_equal(arm.test[:, :4], single.test[:, :4])
        assert single.reason == "override_stop" and single.n_trees == 3


def test_fallback_ties_and_nonpositive_gains():
    a = np.repeat([0, 1], 20)
    x = np.column_stack([a, a])
    sim = StumpControl(x, a, x, [[.1, .5], [.5]])
    # Equal gains, same train partition. Force a switch of cut, not of feature.
    r = sim.fit(rounds=3, overrides={2: "switch", 3: "repeat"})
    np.testing.assert_array_equal(r.choice, [0, 1, 1])
    sim = StumpControl(x, a, x, [[.5, 1.], []])
    r = sim.fit(rounds=4, overrides={2: "switch", 3: 0, 4: "repeat"})
    np.testing.assert_array_equal(r.choice, [1, 1, 1, 1])
    np.testing.assert_array_equal(r.fallback, [False, True, True, False])
    for grid in ([[.5], []], [[], []]):
        flat = StumpControl(x, np.arange(len(x)) % 2, x, grid).fit(rounds=4, trace=True)
        assert not flat.n_trees and np.all(flat.choice == -1)
        assert len(flat.steps) == 1 and flat.reason == "no_positive_split"
        assert not flat.repeats.any() and np.all(flat.test == 0.)


def test_minimum_size_hessian_and_intercept_only():
    x = np.arange(30)[:, None]
    y = np.arange(30) >= 15
    sim = StumpControl(x, y, x[:1], [[8., 9., 19., 20.]])
    r = sim.fit(rounds=1, trace=True)
    np.testing.assert_array_equal(r.steps[0].valid, [False, True, True, False])
    assert r.choice[0] >= 0
    rare = StumpControl(x, np.arange(30) == 1, x, [[14.]])
    assert rare.fit().n_trees == 0
    stopped = rare.fit(stop_after=0, trace=True)
    assert stopped.steps == () and stopped.reason == "stop_after"
    np.testing.assert_allclose(stopped.train, logit(1/30))
    np.testing.assert_array_equal(stopped.train, stopped.test)


def test_no_query_feedback_and_reproducibility():
    x, y, q, cuts = _design()
    empty = StumpControl(x, y, q[:0], cuts)
    sim = StumpControl(x, y, q, cuts)
    a = sim.fit("shuffle", seed=779, rounds=8, trace=True)
    b = empty.fit("shuffle", seed=779, rounds=8, trace=True)
    np.testing.assert_array_equal(a.train, b.train)
    np.testing.assert_array_equal(a.choice, b.choice)
    for u, v in zip(a.steps, b.steps, strict=True):
        np.testing.assert_array_equal(u.shuffle, v.shuffle)
    plain = sim.fit(rounds=8)
    for mode in MODES:
        path = StumpControl(x, y, q, cuts, lam=0).fit(mode, rounds=8)
        np.testing.assert_array_equal(path.train, plain.train)
        np.testing.assert_array_equal(path.test, plain.test)


@pytest.mark.parametrize("params", [
    {"rounds": 0}, {"seed": -1}, {"stop_after": 81}, {"mode": "bad"},
    {"repeat_mask": [False]*79}, {"repeat_mask": [0]*80},
    {"overrides": {0: "history"}}, {"overrides": {2: True}},
    {"overrides": {3: 99}}, {"overrides": {2: "bad"}},
])
def test_bad_interventions(params):
    with pytest.raises(ValueError):
        StumpControl(*_design()).fit(**params)


def test_input_validation():
    x, y, q, cuts = _design()
    for args in [(x, y, q[:, :1], cuts), (x, y*0, q, cuts), (x, y, q, cuts[:2]),
                 (x, y, q, [[], [], [np.inf]]), (x, y, q*np.nan, cuts)]:
        with pytest.raises(ValueError):
            StumpControl(*args)
