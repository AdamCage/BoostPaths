"""Estimator-level checks and a direct Shapley oracle for each local model."""
from math import comb
import pickle
import numpy as np
import pytest
from sklearn.base import clone

from boostpaths.contrast_paths import SubspacePathBoost
from boostpaths.contrast_paths.integral import MODES, solve
from boostpaths.fast_routes import CompiledAligned
from boostpaths.lattice_paths import LatticePathBoost


def sample():
    rng = np.random.default_rng(23243)
    x = rng.normal(size=(415, 7))
    x[:, [1, 3, 5]] = np.eye(3)[rng.integers(3, size=len(x))]
    x[:, -1] = 4.
    y = np.where(x[:, 0]*x[:, 2]+x[:, 4]*x[:, 1]+rng.normal(0., .3, len(x)) > 0., "yes", "no")
    return x[:410], y[:410], x[410:], np.array([3, 0, 1, 0, 2, 0, 4])


@pytest.mark.parametrize("mode", MODES)
def test_trained_ensemble_and_exact_group_game(mode):
    train, y, x, groups = sample()
    base = SubspacePathBoost(n_estimators=9, random_state=23213, mode=mode)
    model = clone(base).fit(train, y, validation_indices=np.arange(340, 410), groups=groups)
    assert model.get_params() == base.get_params()
    assert model.lattice_["inner"]["proposals"] == model.lattice_["full"]["proposals"] == 0
    assert model.lattice_["full"]["pairs"] > 0.
    raw = model.decision_function(x)
    d, ref = 5, train[11]
    game = np.array([model.decision_function(np.where(mask & (1 << groups), x, ref))
                     for mask in range(1 << d)])
    exact = np.zeros((len(x), d))
    for j in range(d):
        for mask in range(1 << d):
            if not (mask & (1 << j)):
                exact[:, j] += (game[mask | (1 << j)] - game[mask]) / (d * comb(d-1, mask.bit_count()))
    for est in (model, pickle.loads(pickle.dumps(model)), CompiledAligned().capture(model)):
        np.testing.assert_array_equal(est.decision_function(x), raw)
        np.testing.assert_array_equal(est.predict_proba(x), model.predict_proba(x))
        bias, phi = est.explain(x, reference=ref, groups=groups)
        np.testing.assert_allclose(phi, exact, rtol=0., atol=1e-12)
        np.testing.assert_allclose(bias, game[0], rtol=0., atol=1e-12)
        np.testing.assert_allclose(bias + phi.sum(axis=1), raw, rtol=0., atol=1e-12)
        np.testing.assert_allclose(phi[:, -1], 0., atol=1e-14)
    if mode == "pure":
        old = LatticePathBoost(**base.get_params()).fit(
            train, y, validation_indices=np.arange(340, 410), groups=groups)
        assert old.lattice_ == model.lattice_
        np.testing.assert_array_equal(old.weights_, model.weights_)
        np.testing.assert_array_equal(old.decision_function(x), raw)


@pytest.mark.parametrize("mode", MODES)
def test_evidence_gradient_and_descent_with_empty_cells(mode):
    rng = np.random.default_rng(232991)
    g, h = rng.normal(size=64), rng.uniform(.3, 6., 64)
    g[::11] = h[::11] = 0.
    tau, lam = .7, 1.1
    def at(v):
        return solve(v, h, 6, mode, power=tau, ridge=lam)
    m, stats = at(g)
    v = m - tau*g.sum()/(lam+tau*h.sum())
    assert abs(h@v) < 1e-11
    assert g@v+1e-11 >= (v*h)@v
    assert tau*(g@v-.5*(v*h)@v)+1e-11 >= stats[3]
    for _ in range(8):
        u = rng.normal(size=64) * (h > 0)
        eps = 2.e-5
        approx = (at(g+eps*u)[1][3]-at(g-eps*u)[1][3])/(2*eps)
        assert approx == pytest.approx(tau*u@v, abs=1e-8, rel=1e-8)


def test_defaults_and_invalid_arguments():
    train, y, _, _ = sample()
    assert SubspacePathBoost().mode == "pure"
    for mode in ("joint", "order", None, 4):
        with pytest.raises(ValueError):
            SubspacePathBoost(mode=mode, n_estimators=3).fit(train, y)
    with pytest.raises(ValueError):
        SubspacePathBoost().fit(train, np.ones(len(train)))


def test_examples_equal_training_transitions():
    from math import log
    from research.contrast232.report import CASES, balanced
    from boostpaths.contrast_paths.integral import _four
    for _, axes in CASES.values():
        gradients, values = balanced(axes)
        g, h = np.array(gradients), np.full(4, 6.)
        for i, mode in enumerate(MODES[1:], 1):
            actual = _four(g, h, 0, 1, 2, 3, 3., .5, i)
            evidence, v = values[mode]
            np.testing.assert_allclose(actual, (log(evidence), *v), atol=1e-14)
        # Reconstruct the unnormalized pure component from the local mixture.
        bp, vp = values["pure"]
        bf, vf = values["full"]
        bm, vm = values["blend"]
        np.testing.assert_allclose(2*bm*np.asarray(vm)-bf*np.asarray(vf), bp*np.asarray(vp), atol=1e-14)
