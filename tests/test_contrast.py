"""Independent checks for the 071 classifier and the local decomposition."""
from itertools import combinations, permutations
import pickle

import numpy as np
import pytest
from scipy.special import expit
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError

from boostpaths.contrast import ContrastBoost, Direction, Step, Tree, contrast
from boostpaths.contrast_kernel import (
    add_tree_shap, best_products, bin_columns, eval_tree, grow,
)


def sample(seed=3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(192, 7))
    return x, (x[:, 0] + x[:, 1] + x[:, 2] * x[:, 3] > 0).astype(int)


def test_logistic_majorizer_and_empirical_comparison():
    rng = np.random.default_rng(42)
    f = rng.normal(size=50) * 4
    f[0] = 0
    y = rng.integers(2, size=len(f))
    steps = rng.normal(size=(9, len(f))) * 2
    steps[0] = 0
    steps[1] = -2 * f
    steps[2] = 3 * (y - expit(f))
    share, bound, penalty = contrast(y, f, np.zeros_like(f), steps, 0.5)
    assert share[0] == 0 and np.all(share <= 1) and np.all(share >= 0)
    assert bound.max() > 0
    loss = lambda z: (np.logaddexp(0, z) - y * z).sum(axis=-1)
    realized = loss(f) - loss(f + share[:, None] * steps)
    assert np.all(realized >= bound + penalty * share - 1e-12)
    # The tangent to log cosh in squared logit is exact at both +f and -f.
    np.testing.assert_allclose(loss(f) - loss(-f),
                               steps[1] @ (y - expit(f)) - 2 * penalty[1]**2)
    for s in np.linspace(0, 1, 21):
        trial = s * (steps @ (y - expit(f)) - penalty) - 2 * (s * penalty)**2
        assert np.all(bound >= trial - 1e-12)


def test_histogram_against_independent_dense_search():
    x, y = sample()
    x[:, 1] = np.round(x[:, 1])
    x[:, 4] = 1
    bins, thresholds = bin_columns(x, 12)
    sizes = np.array(list(map(len, thresholds)))
    rows = np.arange(0, len(x), 2)
    p = expit(x[rows, -1])
    r, h = y[rows] - p, p * (1 - p)
    cols, ids, leaves = grow(bins, sizes, np.arange(x.shape[1]), rows, r, h, 4, 2.0)
    index = np.zeros(len(rows), dtype=int)
    for level, (col, k) in enumerate(zip(cols, ids, strict=True)):
        candidates = []
        for j, cuts in enumerate(thresholds):
            for m, t in enumerate(cuts):
                leaf = index + (x[rows, j] > t) * (1 << level)
                if len(np.unique(leaf)) <= len(np.unique(index)):
                    continue
                sums, mass = np.bincount(leaf, r), np.bincount(leaf, h)
                candidates.append(((sums**2 / (mass + 2)).sum(), j, m, leaf))
        _, j, m, index = max(candidates, key=lambda a: a[0])
        assert (col, k) == (j, m)
    expected = np.bincount(index, r, minlength=16) / (np.bincount(index, h, minlength=16) + 2)
    np.testing.assert_allclose(leaves, expected)


def test_search_products_matches_full_enumeration():
    x, y = sample()
    signs = np.ascontiguousarray(np.where(x > 0, 1, -1).T, dtype=np.int8)
    r = y - 0.45
    h = expit(x[:, 6]) * expit(-x[:, 6])
    groups = np.array([list(g) + [-1] * (4 - k)
                       for k in (2, 3, 4) for g in combinations(range(7), k)])
    top = best_products(signs, groups, r, h, 2.0)
    for k, chosen in enumerate(top, 2):
        def gain(g):
            v = np.prod(signs[list(g)], axis=0).astype(float)
            v -= np.average(v, weights=h)
            return (v @ r)**2 / ((v * v) @ h + 2.0)
        expected = max(combinations(range(7), k), key=gain)
        assert tuple(groups[chosen][:k]) == expected


def test_tree_shap_with_repeated_and_unchanged_features():
    rng = np.random.default_rng(143)
    x, ref = rng.normal(size=(12, 4)), rng.normal(size=4)
    cols = np.array([0, 1, 0, 2, 3, 1])
    cuts, leaves = rng.normal(size=6), rng.normal(size=64)
    out, naive = np.zeros_like(x), np.zeros_like(x)
    base = add_tree_shap(out, x, ref, cols, cuts, leaves)
    for ordering in permutations(range(4)):
        z = np.tile(ref, (len(x), 1))
        previous = eval_tree(z, cols, cuts, leaves)
        np.testing.assert_allclose(previous, base)
        for j in ordering:
            z[:, j] = x[:, j]
            now = eval_tree(z, cols, cuts, leaves)
            naive[:, j] += (now - previous) / 24
            previous = now
    np.testing.assert_allclose(out, naive, atol=1e-14)


@pytest.mark.parametrize("policy", ["split", "tree", "train"])
def test_determinism_validation_prefix_and_reconstruction(policy):
    x, y = sample()
    m = ContrastBoost(n_estimators=25, depth=4, policy=policy, random_state=8)
    assert is_classifier(m)
    with pytest.raises(NotFittedError):
        m.decision_function(x)
    m.fit(x[:150], y[:150], eval_set=(x[150:], y[150:]), patience=6)
    refit = clone(m).set_params(n_estimators=m.n_estimators_).fit(x[:150], y[:150])
    assert m.n_estimators_ == 1 + np.argmin(m.validation_loss_)
    expected = refit.decision_function(x)
    np.testing.assert_allclose(m.decision_function(x), expected)
    np.testing.assert_allclose(list(m.staged_decision_function(x))[-1], expected)
    np.testing.assert_allclose(m.predict_proba(x)[:, 1], expit(expected))
    np.testing.assert_allclose(m.predict_proba(x[:1]), m.predict_proba(x)[:1])
    assert np.array_equal(pickle.loads(pickle.dumps(m)).predict(x), m.predict(x))
    for ref in [x[4], m.center_]:
        base, effects = m.explain(x, reference=ref)
        np.testing.assert_allclose(base, m.decision_function(ref[None])[0], atol=1e-12)
        np.testing.assert_allclose(base + effects.sum(axis=1), expected, atol=1e-12)


def test_every_family_together_including_history_and_spectral():
    x, y = sample()
    m = ContrastBoost(n_estimators=2).fit(x, y)
    rng = np.random.default_rng(2)
    j = np.array([1, 4, 5])
    tree = Tree(j, np.full(3, 0.25), rng.normal(size=8))
    for kind in ("linear", "product3", "spectral", "neuron", "state"):
        w = rng.normal(size=(2, 3) if kind == "spectral" else 3)
        c = Direction(kind, j, w, state=-0.5 if kind == "state" else 0, slope=0.73, offset=0.4)
        m.steps_.append(Step(tree, c, 0.75, 0.0))
        base, effects = m.explain(x, reference=x[0])
        np.testing.assert_allclose(effects[0], 0, atol=1e-12)
        np.testing.assert_allclose(base + effects.sum(axis=1), m.decision_function(x), atol=1e-12)


def test_three_way_parity_recovered_with_noise_features():
    rng = np.random.default_rng(37)
    x = rng.integers(2, size=(768, 6)).astype(float)
    cols = (0, 2, 5)
    y = (x[:, cols].sum(axis=1) % 2).astype(int)
    m = ContrastBoost(n_estimators=12).fit(x, y)
    assert any(s.challenger and s.challenger.kind == "product3"
               and tuple(s.challenger.columns) == cols for s in m.steps_)
    assert np.array_equal(m.predict(x), y)


def test_degenerate_columns_and_invalid_inputs():
    x, y = sample()
    m = ContrastBoost(n_estimators=3).fit(x * 0, np.where(y, "yes", "no"))
    a, d = m.explain(x)
    assert np.isfinite(a) and not d.any()
    np.testing.assert_allclose(m.predict_proba(x).sum(axis=1), 1)
    for options in [dict(depth=9), dict(l2=0), dict(max_order=5), dict(policy="other")]:
        with pytest.raises(ValueError):
            ContrastBoost(**options).fit(x, y)
    for args in [(x, y * 0), (x, np.arange(len(y)) % 3), (x * np.nan, y)]:
        with pytest.raises(ValueError):
            clone(m).fit(*args)
    with pytest.raises(ValueError):
        m.explain(x, reference=[0])
