"""Independent checks for prefix pooling, compact search, and exact attributions."""
import itertools
from math import factorial

import numpy as np
import pytest
from scipy.special import expit, softmax
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from boostpaths.compact import CompactBoost, CompactPath
from boostpaths.compact_kernel import forward, pool_depth
from boostpaths.compiled import compile_predictor
from boostpaths.contrast import ContrastBoost, Direction
from boostpaths.shapley import explain_shapley


@pytest.mark.parametrize("depth", [0, 1, 4, 8])
def test_one_table_represents_all_prefixes(depth):
    rng = np.random.default_rng(413)
    bins = rng.integers(0, 7, (5, 144), dtype=np.uint8)
    a, b = np.split(rng.permutation(144), [90])
    cols = rng.integers(5, size=depth)
    cuts = rng.integers(6, size=depth)
    f = rng.normal(size=144)
    prob = expit(f)
    h = prob*(1-prob)
    q = np.tanh(f/2)/(2*f)
    residual = rng.integers(2, size=len(f))-prob
    l2, mu, cost = 1.5, .45, .2
    table, weights, scores = pool_depth(bins, cols, cuts, a, residual[a], h[a],
                                         b, residual[b], q[b], l2, mu, cost)
    expected, losses = [], []
    labels = residual[b]+prob[b]
    for j in range(depth+1):
        ids = np.zeros(144, dtype=int)
        for level in range(j):
            ids += (bins[cols[level]] > cuts[level])*(1 << level)
        g = np.bincount(ids[a], residual[a], 1 << j)
        m = np.bincount(ids[a], h[a], 1 << j)
        full = np.clip(g/(m + l2), -4, 4)
        padded = np.tile(full, 1 << (depth-j))
        expected.append(padded)
        u = mu*full[ids[b]]
        losses.append(residual[b] @ u-.5*q[b] @ (u*u)-cost*j)
    np.testing.assert_allclose(scores, losses, atol=1e-12)
    np.testing.assert_allclose(weights, softmax(losses), atol=1e-12)
    np.testing.assert_allclose(table, weights @ np.array(expected), atol=1e-12)
    # Jensen plus the empirical quadratic bound covers the pooled logit.
    delta = mu*table[ids[b]]
    observed = (np.logaddexp(0, f[b])-np.logaddexp(0, f[b]+delta)+labels*delta).sum()
    assert observed >= weights @ (scores + cost*np.arange(depth+1)) - 1e-10
    for _ in range(10):
        other = rng.dirichlet(np.ones(depth+1))
        assert weights @ (scores-np.log(weights)) >= other @ (scores-np.log(other))-1e-10


def test_forward_is_a_refitted_greedy_ridge_path():
    for seed in range(6):
        rng = np.random.default_rng(seed)
        z = rng.normal(size=(28, 12))
        gram = z.T@z + 2.5*np.eye(12)
        score = rng.normal(size=12)
        selected = forward(gram, score, 4)
        ordered = []
        for i in selected:
            def objective(j):
                ind = ordered+[j]
                return score[ind] @ np.linalg.solve(gram[np.ix_(ind, ind)], score[ind])
            ordered.append(max((j for j in range(12) if j not in ordered), key=objective))
            assert ordered[-1] == i


def _data():
    rng = np.random.default_rng(615)
    x = rng.normal(size=(630, 7))
    y = (x[:, 0]*x[:, 1]+x[:, 2]+x[:, 3]-x[:, 5] > rng.normal(size=len(x))*.8).astype(int)
    return x, y


def test_independent_permutation_game_with_grouped_nonlinearities():
    x, y = _data()
    m = CompactBoost(n_estimators=27, random_state=9).fit(x, y)
    path = m.estimators_[1]
    cols = np.array([4, 0, 2, 6])
    w = np.array([.65, .25, -2., 1.5])
    for step, c in zip(path.steps_, [Direction("neuron", cols, w),
                                    Direction("spectral", cols, np.array([w, w[::-1]])),
                                    Direction("product4", cols, w*.1),
                                    Direction("linear", cols, w)]):
        step.challenger = c
    groups = np.array([1, 2, 3, 0, 1, 3, 2])
    ref = x[101]
    rows = np.vstack((ref, x[:4]))
    base, phi = m.explain(rows, reference=ref, groups=groups)
    brute = np.zeros_like(phi)
    for order in itertools.permutations(range(4)):
        current = np.tile(ref, (len(rows), 1))
        before = m.decision_function(current)
        for j in order:
            current[:, groups == j] = rows[:, groups == j]
            after = m.decision_function(current)
            brute[:, j] += after-before
            before = after
    np.testing.assert_allclose(base, m.decision_function(ref[None])[0], atol=1e-11)
    np.testing.assert_allclose(phi, brute/factorial(4), atol=1e-11)
    np.testing.assert_allclose(phi[0], 0, atol=1e-11)
    np.testing.assert_allclose(base+phi.sum(axis=1), m.decision_function(rows), atol=1e-11)


@pytest.mark.parametrize("mode", ["both", "none", "hybrid"])
@pytest.mark.parametrize("dense", [False, True])
def test_compact_replay_and_reference_game(mode, dense):
    x, y = _data()
    m = CompactBoost(n_estimators=40, pool=mode, dense=dense, extra=0., random_state=33)
    with pytest.raises(NotFittedError):
        m.explain(x)
    m.fit(x, y, validation_indices=np.arange(100))
    for j, path in enumerate(m.estimators_):
        rebuilt = clone(path).set_params(n_estimators=40).fit(x[100:], y[100:])
        losses = [(np.logaddexp(0, u)-u*y[:100]).mean()
                  for u in rebuilt.staged_decision_function(x[:100])]
        np.testing.assert_allclose(losses, m.validation_curves_[j])
        for step in path.steps_:
            assert abs(sum(step.depth_weights)-1) < 1e-10
            if step.challenger:
                c = step.challenger
                assert j == 1 and not c.state
                assert len(c.columns) <= 4 or (dense and c.kind == "linear")
        if not path.pool and j == 0:
            control = ContrastBoost(n_estimators=path.n_estimators_, policy="tree", random_state=33)
            np.testing.assert_array_equal(control.fit(x, y).decision_function(x), path.decision_function(x))
    origin, effects = m.explain(x[:3], reference=x[99])
    truth = explain_shapley(m, x[:3], background=x[[99]], decompose=False)
    np.testing.assert_allclose(effects, truth.values, atol=1e-11)
    np.testing.assert_allclose(origin, truth.base, atol=1e-11)
    fast = compile_predictor(m)
    np.testing.assert_allclose(fast.decision_function(x), m.decision_function(x), atol=1e-10)


def test_api_on_invalid_arguments_and_constant_rows():
    x, y = np.ones((30, 2)), np.arange(30)%2
    for config in ({"width": 5}, {"pool": "wrong"}, {"scale": 0.}, {"hybrid": "true"},
                   {"dense": 0}, {"cost": -1}):
        with pytest.raises(ValueError):
            CompactBoost(n_estimators=2, **config).fit(x, y)
    m = CompactBoost(n_estimators=3).fit(x, y)
    np.testing.assert_array_equal(m.explain(x)[1], 0)
    for g in ([0], [1, 3], [0., 1.], [1, -2]):
        with pytest.raises(ValueError):
            m.explain(x, groups=g)
    with pytest.raises(ValueError):
        m.explain(x, reference=np.array([1., np.nan]))
    _, phi = CompactPath(n_estimators=2).fit(x, y).explain(x)
    np.testing.assert_array_equal(phi, 0)


@pytest.mark.parametrize("order", [2, 3, 4])
@pytest.mark.parametrize("cycles", [0, 1, 2])
def test_threshold_updates_agree_with_full_product_recomputation(order, cycles):
    from boostpaths.compact_kernel import move_cuts

    rng = np.random.default_rng(order)
    bins = rng.integers(0, 14, (7, 432), dtype=np.uint8)
    bins[bins == 3] = 4
    rows = rng.permutation(432)[:333]
    cols = np.array([3, 6, 2, 1])[:order]
    z = bins[cols][:, rows]
    initial = np.full(order, 6)
    target = np.prod(np.where(z > np.array([2, 9, 5, 7])[:order, None], 1, -1), axis=0)
    r = .3 + target + rng.normal(size=len(rows))
    h = rng.uniform(.05, .25, len(rows))
    l2 = 4.65

    def score(cuts):
        sign = np.where(z > cuts[:, None], 1, -1).prod(axis=0)
        centered = sign - h @ sign/h.sum()
        return (r @ centered)**2 / (h @ (centered**2) + l2)

    cuts = initial.copy()
    best = score(cuts)
    for _ in range(cycles):
        for j in range(order):
            for k in range(13):
                if k not in z[j] or not .1 <= np.mean(z[j] <= k) <= .9:
                    continue
                candidate = cuts.copy()
                candidate[j] = k
                new = score(candidate)
                if new > best + 1e-10:
                    cuts, best = candidate, new
    actual, start, end = move_cuts(bins, np.full(7, 13), rows, cols, initial, r, h, l2, cycles)
    np.testing.assert_array_equal(actual, cuts)
    np.testing.assert_allclose([start, end], [score(initial), best], rtol=1e-12)
    np.testing.assert_array_equal(initial, 6)
    assert end >= start
    if cycles:
        assert end > start


@pytest.mark.parametrize("extra", [0., 1., 3.])
def test_leaf_refit_fixed_structure_repeated_column_and_empty_leaves(extra):
    from boostpaths.compact_kernel import refit_leaves

    rng = np.random.default_rng(42)
    bins = rng.integers(0, 12, size=(5, 241), dtype=np.uint8)
    cols, ids = np.array([1, 3, 1]), np.array([5, 4, 8])
    a, b = np.split(rng.permutation(241), [139])
    leaf = (bins[cols] > ids[:, None]).T @ np.array([1, 2, 4])
    weights = np.ones(241)
    weights[b] = extra
    r = rng.normal(size=241)
    h = rng.uniform(.02, .25, size=241)
    r[leaf == 0] = 3.
    g = np.bincount(leaf, weights*r, minlength=8)
    denom = np.bincount(leaf, weights*h, minlength=8) + 2.5*weights.sum()/len(a)
    estimate = refit_leaves(bins, cols, ids, a, r[a], h[a], b, r[b], h[b], 2.5, extra)
    np.testing.assert_allclose(estimate, np.clip(g/denom, -4., 4.), atol=1e-12)
    assert estimate[0] == 4. and estimate[4] == 0.


def test_development_winner_matches_public_defaults():
    from research.compact085.pilot import THRESHOLD

    x, y = _data()
    settings = dict(pool="none", dense=False, width=4, cost=.25, radius=.35,
                    **THRESHOLD["move_decay"])
    default = CompactBoost(random_state=7, n_estimators=23)
    winner = CompactBoost(**settings, random_state=7, n_estimators=23)
    assert default.get_params() == winner.get_params()
    np.testing.assert_array_equal(default.fit(x, y).decision_function(x),
                                  winner.fit(x, y).decision_function(x))
