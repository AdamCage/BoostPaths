"""Independent finite epigraph and numerical checks for Crest calibration."""
from collections import Counter
from itertools import product

import numpy as np
import pytest
from scipy.optimize import LinearConstraint, minimize

from boostpaths.crest_paths.calibrate import RankLoss, _positive_cost, optimize


def _vertices():
    origin = np.array([.25]*4 + [0.]*4)
    eye = np.eye(8)
    return np.array([origin] + [origin+.1*(eye[j]-eye[i]) for i, j in product(range(4), range(4, 8))])


def _enumerate(phi):
    """All (transfer, incumbent, outsider, outsider sign) inequalities."""
    _, n, p, q = phi.shape
    k = min(3, p-1)
    rows, tail = [], []
    for i in range(n):
        mean = phi[:4, i].mean(axis=0)
        score = mean[:, -1]
        order = sorted(range(p), key=lambda h: (-abs(score[h]), h))
        scale = max(.25, np.linalg.norm(score))
        tail.extend(mean[order[k:]] / scale)
        cuts = []
        for vertex in _vertices():
            mixed = sum(vertex[j]*phi[j, i] for j in range(8)) / scale
            for a, b, sign in product(order[:k], order[k:], (-1., 1.)):
                cuts.append(sign*mixed[b] - (-1. if score[a] < 0 else 1.)*mixed[a])
        rows.append(cuts)
    return .15/np.sqrt(k), np.asarray(rows), np.asarray(tail).reshape(-1, q)


@pytest.mark.parametrize("p", [2, 3, 5])
def test_vertices_ties_signed_ranking_and_convexity(p):
    rng = np.random.default_rng(260+p)
    phi = rng.normal(size=(8, 4, p, 3))
    phi[:4, 0, :, -1] = [-1., 1., 1., 1., 0.][:p]
    phi[:4, 1, :, -1] = 0.  # Positive tie sign and the scale floor.
    rank = RankLoss(phi)
    target, rows, tail = _enumerate(phi)
    assert len(set(map(tuple, rank.panel))) == 17
    assert set(map(tuple, rank.panel)) == set(map(tuple, _vertices()))
    np.testing.assert_array_equal(rank.top[0], np.arange(min(3, p-1)))
    np.testing.assert_array_equal(rank.sign[1], 1.)
    np.testing.assert_allclose(rank.gram, tail.T @ tail / 4)

    def loss(w):
        violation, cut = rank.separate(w)
        np.testing.assert_allclose(violation, target+(rows @ w).max(axis=1), atol=1.e-13)
        np.testing.assert_allclose(violation, target+cut @ w, atol=1.e-13)
        assert np.all(np.min(np.linalg.norm(rows-cut[:, None], axis=2), axis=1) < 1.e-13)
        return w @ rank.gram @ w + 6*np.mean(np.maximum(violation, 0.)**2)

    for a, b in [(np.zeros(3), np.array([0., 0., 1.])), *rng.random((5, 2, 3))]:
        assert loss(.6*a+.4*b) <= .6*loss(a)+.4*loss(b)+1.e-12


def _epigraph(z, y, mu, groups, phi=None, scale_only=False):
    """SLSQP with explicit constraints, one nonnegative slack per query and finite differences."""
    size = len(y)**2 / sum(v**2 for v in Counter(groups).values())
    q, n = z.shape[1], 0 if phi is None else phi.shape[1]
    bounds = [(None, None)] + [(0., 0.) if scale_only else (0., None)]*(q-1) + [(0., None)]*(n+1)
    start = np.zeros(1+q+n)
    start[q] = 1.
    constraints = []
    if n:
        target, rows, tail = _enumerate(phi)
        m = rows.shape[1]
        # slack[i] - contrast[i,j] @ w >= target for every j.
        matrix = np.column_stack((np.zeros(n*m), -rows.reshape(n*m, q), np.repeat(np.eye(n), m, axis=0)))
        constraints.append(LinearConstraint(matrix, target, np.inf))

    def complete(x):
        if not n:
            return x
        return np.r_[x, np.maximum(0., target+(rows @ x[1:]).max(axis=1))]

    def objective(x):
        b, w = x[0], x[1:q+1]
        f = mu+b+z @ w
        value = size * np.mean(np.logaddexp(0., f)-y*f)
        value += 32*(b*b+(w[-1]-1)**2) + 10*np.sum(w[:-1]**2) + 16*(w.sum()-1)**2
        if n:
            value += .75*np.sqrt(size)/n * (np.sum((tail @ w)**2)+6*np.sum(x[1+q:]**2))
        return value

    start = complete(start[:1+q])
    optimum = minimize(objective, start, method="SLSQP", constraints=constraints, bounds=bounds,
                       options=dict(ftol=1.e-11, maxiter=500))
    assert optimum.success, optimum.message
    x = optimum.x[:1+q]
    assert abs(optimum.fun-objective(complete(x))) < 1.e-8
    return size, objective(start), x, lambda point: objective(complete(point))


@pytest.mark.parametrize("mode", ["scale", "free", "rank", "tie"])
def test_certified_interval_contains_independent_epigraph_optimum(mode):
    rng = np.random.default_rng(260011)
    z = rng.normal(size=(36, 2 if mode == "tie" else 3))
    y = (z[:, 0]-z[:, 1]+rng.normal(size=len(z)) > .2).astype(int)
    groups = np.repeat([3, 9, 27, 35, 40, 42, 52, 89], [2, 3, 1, 4, 6, 8, 5, 7])
    mu = .37
    phi = rng.normal(size=(8, 4, 5, 3)) if mode == "rank" else None
    if mode == "tie":
        # Two competing transfers at query 0 produce unscaled contrasts
        # 5*w0 + .5*w1 and -5*w0 + .7*w1. Query 1 has a negative violation.
        phi = np.zeros((8, 2, 2, 2))
        phi[:, :, 0, 1] = 1.
        phi[:, 0, 1, 1] = .9
        phi[4, 0, 1] = 50., 6.9
        phi[5, 0, 1] = -50., 8.9
    scale = mode == "scale"
    size, initial, optimum, objective = _epigraph(z, y, mu, groups, phi, scale)
    b, w, report = optimize(z, y, mu, groups, None if phi is None else RankLoss(phi), scale_only=scale)
    actual = np.r_[b, w]
    assert (w >= 0.).all() and report["effective"] == size
    assert abs(report["start"]-initial) < 1.e-11
    assert abs(report["value"]-objective(actual)) < 1.e-11
    assert report["lower"]-1.e-8 <= objective(optimum) <= report["value"]+1.e-8
    assert report["value"] <= report["start"] and 0. <= report["gap"] < 1.e-5
    assert report["gap"] == pytest.approx(report["value"]-report["lower"], abs=1.e-10)
    # Minimum quadratic curvature 20 controls distance from the global solution.
    assert 10*np.sum((optimum-actual)**2) <= report["gap"]+1.e-7
    if scale:
        shift, weight, reduced = optimize(z[:, -1:], y, mu, groups)
        np.testing.assert_array_equal(w[:-1], 0.)
        np.testing.assert_allclose([b, w[-1], report["value"]], [shift, weight[0], reduced["value"]])
    if mode == "tie":
        assert abs(optimum[1]-.02*optimum[2]) < 1.e-9
        violation, _ = RankLoss(phi).separate(w)
        assert violation[0] > 0. > violation[1] and report["loops"] > 1


def test_active_nonnegativity_bound_and_unbounded_intercept():
    x = np.array([0., .1, 0., 1.])
    grad = np.array([1., 3., 1., -2.])
    diag = np.array([2., 4., 1., 5.])
    assert _positive_cost(x, grad, diag) == pytest.approx(.25 + .3 - .02 + .4)
    y = np.arange(64) % 2
    z = np.column_stack((2*y-1, 15*(1-2*y)))
    b, w, report = optimize(z, y, .4, np.arange(len(y)), scale_only=True)
    np.testing.assert_array_equal(w, 0.)
    assert b < 0. and report["gap"] < 1.e-8
    with pytest.raises(ValueError, match="scale"):
        optimize(z, y, .4, np.arange(len(y)), RankLoss(np.zeros((8, 2, 3, 2))), scale_only=True)
