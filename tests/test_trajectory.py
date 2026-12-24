import numpy as np
import pytest

pytest.importorskip("numba")
from boostpaths.trajectory import MODES, fit, leaf, length_leaf


def stats(g, h, d, high):
    return np.array([g.sum(), h.sum(), len(d), d.clip(min=0).sum(), d.clip(max=0).sum(),
                     d@d, high.sum(), d@high, d**2@high], float)


def objective(v, g, h, d, high, mode, lam, eta, l2, l1, previous=None):
    value = g.sum()*v + (h.sum()+l2)*v**2/(2*eta) + l1*abs(v)
    if mode == "length":
        return value + lam*(abs(v)+abs(previous)-abs(previous+v)).sum()
    if mode == "direction":
        return value + lam*np.maximum(0., -v*d).sum()
    if mode in ("adaptive", "shrink", "business", "curvature"):
        weight = np.ones(len(d))
        if mode == "business":
            weight = 1/np.sqrt(1+np.where(high, high.sum(), len(d)-high.sum()))
        elif mode != "curvature":
            weight /= np.sqrt(len(d)+1)
        if mode == "shrink":
            d = np.zeros_like(d)
        return value + .5*lam*(weight*(d-v)**2).sum()
    return value


@pytest.mark.parametrize("mode", MODES)
def test_leaf_exact_objective_and_global_minimum(mode):
    rng = np.random.default_rng(45)
    for _ in range(10):
        g, h, d, margin = (rng.normal(size=16), rng.uniform(.01, .25, 16),
                           rng.normal(0, .3, 16), rng.normal(0, .5, 16))
        flags = rng.random(16) < .35
        st = stats(g, h, d, flags)
        config = (.16, .6, 1.5, .15)
        if mode == "length":
            v, cost = length_leaf(st, margin, *config)
        else:
            v, cost = leaf(st, MODES.index(mode), *config)
        def fn(u):
            return objective(u, g, h, d, flags, mode, *config, margin)
        assert cost == pytest.approx(fn(v), abs=1e-10)
        assert cost <= min(fn(u) for u in np.r_[np.linspace(-2, 2, 81), -margin, v-1e-5, v+1e-5])+1e-10


def test_pasted_example_and_formula():
    x = np.array([0, .80, -.30, 1.40, .50, 1.00])
    assert abs(np.diff(x)).sum()-abs(x[-1]-x[0]) == pytest.approx(4.)
    d = np.array([-.10, .20, .04])
    s = stats(np.array([.25, .25, -.75]), np.ones(3)*.1875, d, np.array([1, 0, 0]))
    v, _ = leaf(s, 3, 2., 1., 3., 0.)
    assert v == pytest.approx((.25+2*d.sum())/(.5625+3+2*3))


@pytest.mark.parametrize("mode", MODES)
def test_zero_penalty_and_first_iteration(mode):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(90, 3))
    y = (X[:, 0] > X[:, 1]).astype(int)
    high = X[:, 2] > 1
    base = fit(X, y, rounds=6)
    same = fit(X, y, mode=mode, rounds=6, lam=0., high=high)
    observed = fit(X, y, mode=mode, rounds=6, lam=.9, high=high)
    np.testing.assert_array_equal(base.trace(X)[1], same.trace(X)[1])
    np.testing.assert_array_equal(base.trace(X)[1][:, 0], observed.trace(X)[1][:, 0])
    np.testing.assert_allclose(observed.trace(X)[1].sum(1), observed.margin(X))


@pytest.mark.parametrize("mode", ["adaptive", "business", "curvature", "direction", "shrink"])
def test_split_matches_brute_force_second_tree(mode):
    # Independent row sums, direct objective, all candidate splits plus the unsplit option.
    rng = np.random.default_rng(41)
    X = rng.normal(size=(72, 4))
    y = (X[:, 0] - X[:, 1] + rng.normal(size=72) > 0).astype(float)
    high = X[:, 2] > .8
    params = (2.5, .5, 1., .05)
    model = fit(X, y, mode=mode, high=high, lam=2.5, eta=.5, l2=1., l1=.05,
                rounds=2, depth=1, min_rows=7, n_bins=8)
    d = model.trace(X)[1][:, 0]
    p = 1/(1+np.exp(-d))
    g, h = p-y, p*(1-p)
    def cost(mask):
        inputs = g[mask], h[mask], d[mask], high[mask]
        v = leaf(stats(*inputs), MODES.index(mode), *params)[0]
        return objective(v, *inputs, mode, *params)
    candidates = [(cost(np.ones(len(y), bool)), -1, -1)]
    for j, borders in enumerate(model.thresholds):
        for k, border in enumerate(borders):
            left = X[:, j] <= border
            if min(left.sum(), (~left).sum()) >= 7:
                candidates.append((cost(left)+cost(~left), j, k))
    assert min(candidates)[1:] == (model.features[1, 0], model.borders[1, 0])


def test_business_equals_adaptive_when_one_group():
    X = np.arange(100)[:, None]
    y = (X[:, 0] % 7 < 2)
    a = fit(X, y, mode="adaptive", lam=5, rounds=10)
    b = fit(X, y, mode="business", lam=5, rounds=10, high=np.zeros(len(y)))
    np.testing.assert_allclose(a.margin(X), b.margin(X))
    with pytest.raises(ValueError):
        fit(X, y, mode="business", lam=1)
