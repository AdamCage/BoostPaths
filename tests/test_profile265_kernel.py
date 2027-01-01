"""Dense Newton systems and explicit threshold enumeration for ProfileBoost."""
import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import expit

from boostpaths.canopy_paths.kernel import predict
from boostpaths.profile_paths import kernel


def _system(cuts, g, h, signal, b, reg, mode):
    """Solve for all supported jumps and, in profile mode, the scalar jointly."""
    D = cuts.T @ (h[:, None]*cuts) + reg*np.eye(cuts.shape[1])
    z = cuts.T @ g
    c = cuts.T @ (h*signal)
    a = 4. + (h*signal) @ signal
    if mode == 2:
        design = np.column_stack((cuts, signal))
        normal = design.T @ (h[:, None]*design) + np.diag([reg]*len(z) + [4.])
        rhs = np.r_[z, b]
        fit = np.linalg.solve(normal, rhs)
        return rhs @ fit - b*b/a, b/a - fit[-1], fit[:-1]
    rhs = z if mode == 0 else cuts.T @ (g - h*signal*(b/a))
    jumps = np.linalg.solve(D, rhs)
    return rhs @ jumps, 0., jumps


def _penalized(gain, energy, tau):
    q = np.sqrt(gain)
    if tau == 0.:
        return gain, 1.
    r = brentq(lambda v: v + tau*v/np.sqrt(energy + v*v) - q, 0., q, xtol=1.e-14)
    return 2.*q*r - r*r - 2.*tau*(np.sqrt(energy + r*r)-np.sqrt(energy)), r/q


def _grow(x, y, signal, initial, masks, mode, reg=1., rate=1., prior=0., stabilizer=0., tau=0.):
    n, p = x.shape
    depth = len(masks)
    sizes = x.max(axis=0).astype(np.int32)
    bins, m = int(sizes.max()) + 1, 2**(depth-1)
    rules = np.full((2**depth-1, 5), -1, np.int32)
    values = np.zeros(2**(depth+1)-1)
    trace = np.zeros((depth, 16))
    workspace = (np.empty((p, bins, 4)), np.empty((p, bins, 4)),
                 np.empty((2, m, 4), np.int64), np.empty((m, 3)))
    raw = initial.copy()
    energy = np.ones(p)
    delta = kernel.grow(x, sizes, y, raw, signal, rules, values, reg, 3, rate, prior,
                        stabilizer, np.arange(p), energy, tau, masks, workspace, trace, mode, 4.)
    tree = predict(x, 0., rules[None], values[None])
    np.testing.assert_allclose(raw, initial + tree + delta*signal, atol=1.e-13, rtol=0.)
    return rules, values, trace, tree, delta, energy


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_joint_direction_changes_the_winning_field(mode):
    x = np.repeat(np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.uint8), 16, axis=0)
    y = np.zeros(64)
    signal = np.full(64, -2.)
    for cell, (ones, plus, joint) in enumerate(((4, 3, 0), (8, 13, 5), (9, 0, 0), (11, 16, 11))):
        i = cell*16
        y[i:i+ones] = 1.
        signal[i:i+joint] = 2.
        signal[i+ones:i+ones+plus-joint] = 2.
    assert (y-.5) @ signal == 0.
    cuts = x - .5
    np.testing.assert_allclose(cuts.T @ (y-.5), [4., 3.])
    np.testing.assert_allclose(cuts.T @ (.25*signal), [0., 13.])
    gains = [_system(cuts[:, j:j+1], y-.5, np.full(64, .25), signal, 0., 1., mode)[0]
             for j in range(2)]
    np.testing.assert_allclose(gains, [16/5, 68/19 if mode == 2 else 9/5])
    rules, values, trace, _, delta, _ = _grow(x, y, signal, np.zeros(64), np.ones((1, 2), bool), mode)
    assert rules[0].tolist() == [int(mode == 2), 0, int(mode == 2), 0, 12]
    assert trace[0, 3] == pytest.approx(max(gains))
    assert values[2]-values[1] == pytest.approx(68/57 if mode == 2 else 4/5)
    assert delta == pytest.approx(-13/57 if mode == 2 else 0.)
    np.testing.assert_array_equal(trace[0, 12:16], np.full(4, float(mode == 2)))


def test_all_parent_subsets_and_thresholds_against_dense_systems():
    rng = np.random.default_rng(26503)
    n, minimum, reg, tau = 199, 3, 1.7, .31
    sizes = np.array([4, 6, 0, 3, 5, 4], np.int32)
    fields = np.array([0, 0, 1, 1, 2, 3], np.int64)
    energy = np.array([.3, .7, 1.9, 5.])
    mask = np.array([True, False, True, True])
    x = rng.integers(sizes+1, size=(n, len(sizes))).astype(np.uint8)
    parents = np.split(rng.permutation(n), [2, 24, 67, 117])
    x[parents[2], 0] = 0
    x[parents[3], 4] = 2
    x[x[:, 1] == 3, 1] = 2
    g, h = rng.normal(size=n), rng.uniform(.002, .26, n)
    signal = x[:, 0] + rng.normal(size=n)
    a = 4. + (h*signal) @ signal
    b = 7.1
    sums = np.zeros((len(sizes), int(sizes.max())+1, 4))
    for rows in parents:
        hist = np.zeros_like(sums)
        for i in rows:
            hist[np.arange(len(sizes)), x[i]] += (1., g[i], h[i], h[i]*signal[i])
        kernel.accumulate(hist, sizes, len(rows), g[rows].sum(), h[rows].sum(),
                          h[rows] @ signal[rows], reg, minimum, b/a, sums)
    assert not sums[2].any() and sums[1, 2].any()
    np.testing.assert_array_equal(sums[1, 2], sums[1, 3])
    best = [(-1, -1, 0., 0., 0., 0.)]*3
    for j in range(len(sizes)):
        for t in range(sizes[j]):
            columns = []
            for rows in parents:
                right = x[rows, j] > t
                if min(right.sum(), (~right).sum()) >= minimum:
                    col = np.zeros(n)
                    col[rows] = right - np.average(right, weights=h[rows])
                    columns.append(col)
            if not columns:
                assert not sums[j, t].any()
                continue
            cuts = np.column_stack(columns)
            d = reg + (cuts**2).T @ h
            z, c = cuts.T @ g, cuts.T @ (h*signal)
            ell = cuts.T @ (g - h*signal*(b/a))
            oracle = [ell @ (ell/d), c @ (ell/d), c @ (c/d), z @ (z/d)]
            np.testing.assert_allclose(sums[j, t], oracle, atol=2.e-12, rtol=2.e-12)
            for mode in range(3):
                gain, move, _ = _system(cuts, g, h, signal, b, reg, mode)
                np.testing.assert_allclose(kernel.solve(*sums[j, t], a, mode), [gain, move],
                                           atol=2.e-12, rtol=2.e-12)
                score, scale = _penalized(gain, energy[fields[j]], tau)
                if mask[fields[j]] and score > best[mode][3]:
                    best[mode] = (j, t, gain, score, scale, move)
    for mode in range(3):
        result = kernel.select(sums, sizes, fields, energy, tau, mask, a, mode)
        assert result[:2] == best[mode][:2]
        np.testing.assert_allclose(result[2:], best[mode][2:], atol=2.e-12, rtol=2.e-12)
    with pytest.raises(ArithmeticError, match="Schur"):
        kernel.solve(1., 0., a, 1., a, 2)


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_scalar_step_after_deferred_splits_with_stabilizer(mode):
    rng = np.random.default_rng(26504)
    x = np.repeat(np.array([[0, 0, 0], [0, 0, 1], [1, 0, 0], [1, 1, 0]], np.uint8), 20, axis=0)
    y = np.concatenate([np.arange(20) < p for p in (1, 11, 8, 18)]).astype(float)
    initial = rng.normal(0., .4, len(y))
    signal = x[:, 0] + x[:, 2] + rng.normal(.45, .8, len(y))
    reg, rate, prior, stabilizer, tau = 2.3, .17, -.3, .06, .27
    rules, _, trace, tree, delta, energy = _grow(
        x, y, signal, initial, np.eye(3, dtype=bool), mode, reg, rate, prior, stabilizer, tau)
    assert rules[:3, 0].tolist() == [0, 2, 1]
    assert trace[:, 11].tolist() == [0., 0., 1.]
    p = expit(initial)
    g, h = y-p-stabilizer*(initial-prior), p*(1.-p)+stabilizer
    a = 4. + signal @ (h*signal)
    current = np.full(len(y), g.sum()/(h.sum()+reg))
    for j, sub in enumerate((np.ones(len(y), bool), x[:, 0] == 1, x[:, 0] == 0)):
        cut = np.zeros(len(y))
        cut[sub] = x[sub, j] - np.average(x[sub, j], weights=h[sub])
        b = signal @ (g-h*current)
        gain, _, jumps = _system(cut[:, None], g, h, signal, b, reg, mode)
        score, scale = _penalized(gain, 1., tau)
        current += scale*jumps[0]*cut
        np.testing.assert_allclose(trace[j, 3:8], [gain, score, scale, 1., scale**2*gain],
                                   atol=1.e-12)
        assert trace[j, 10] == pytest.approx(b/a)
        assert energy[j] == pytest.approx(1.+scale**2*gain)
    np.testing.assert_allclose(tree, rate*current, atol=1.e-13)
    assert delta == pytest.approx(rate*(signal @ (g-h*current))/a)


def test_no_admissible_cut_still_updates_root_and_signal():
    y = np.array([0., 0., 0., 1., 1., 1., 1.])
    signal = np.arange(len(y), dtype=float)
    x = np.zeros((len(y), 1), np.uint8)
    rules, _, _, tree, delta, energy = _grow(x, y, signal, np.zeros_like(y), np.ones((2, 1), bool), 2)
    root = (y-.5).sum() / (1. + .25*len(y))
    assert (rules == -1).all() and energy[0] == 1.
    np.testing.assert_allclose(tree, root)
    assert delta == pytest.approx(signal @ (y-.5-.25*root) / (4. + .25*(signal @ signal)))


def test_two_parents_share_one_scalar_instead_of_two_local_refits():
    rng = np.random.default_rng(26505)
    x = np.repeat(np.array([[0, 0], [0, 1], [1, 0], [1, 1]], np.uint8), 20, axis=0)
    y = np.concatenate([np.arange(20) < p for p in (1, 10, 9, 20)]).astype(float)
    signal = 2.*x[:, 1] + rng.normal(size=len(y))
    rules, values, trace, tree, delta, _ = _grow(x, y, signal, np.zeros_like(y), np.eye(2, dtype=bool), 2)
    assert rules[:, 0].tolist() == [0, 1, 1] and trace[1, 0] == 2.
    g, h = y-.5, np.full(len(y), .25)
    first = x[:, 0]-.5
    _, _, jump = _system(first[:, None], g, h, signal, signal @ g, 1., 2)
    partial = jump[0]*first
    cuts = np.column_stack([(x[:, 0] == side)*(x[:, 1]-.5) for side in range(2)])
    design = np.column_stack((cuts, signal))
    normal = design.T @ (h[:, None]*design) + np.diag([1., 1., 4.])
    joint = np.linalg.solve(normal, design.T @ (g-h*partial))
    np.testing.assert_allclose(values[[4, 6]]-values[[3, 5]], joint[:2], atol=1.e-13)
    np.testing.assert_allclose(tree, partial+cuts @ joint[:2], atol=1.e-13)
    assert delta == pytest.approx(joint[2])
