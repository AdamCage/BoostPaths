"""Direct checks of the coupled profile, histogram search and deferred traversal."""
from itertools import product

import numpy as np
import pytest
from scipy.optimize import minimize

from boostpaths.canopy_paths.kernel import predict
from boostpaths.energy_paths.kernel import profile
from boostpaths.weave_paths.kernel import accumulate, contrast, grow, select


def sums(z, v, reg):
    d = v+reg
    return np.array([z @ (z/d), z.sum(), d.sum(), v.sum(), (v/d).sum()])


@pytest.mark.parametrize("kappa", [0., .45, 1., 8.])
def test_exact_nested_prox(kappa):
    rng = np.random.default_rng(8149)
    for count, history in product((1, 2, 8), (0., .25, 28.)):
        v = rng.uniform(.3, 5., count)
        z = rng.normal(1., 1.7, count)
        d = v+2.
        a = z/np.sqrt(d)
        direction = np.sqrt(d/d.sum())
        project = np.eye(count)-np.outer(direction, direction)
        tau = .36
        nu = np.trace(project @ np.diag(v/d) @ project)
        gain, mu, f, r, df = contrast(*sums(z, v, 2.), kappa)
        np.testing.assert_allclose([r, df], [np.linalg.norm(project @ a)**2, nu], atol=1.e-12)
        score, scale = profile(gain, history, tau)
        x = scale*(mu+f*(z/d-mu))*np.sqrt(d)

        def objective(u):
            return (2.*u @ a-u @ u-2.*kappa*np.sqrt(nu)*np.linalg.norm(project @ u)
                    -2.*tau*(np.sqrt(history+u @ u)-np.sqrt(history)))

        np.testing.assert_allclose(objective(x), score, atol=1.e-10)
        np.testing.assert_allclose(x @ x, scale*scale*gain, atol=1.e-10)
        # Compare with an independent optimizer and check a global quadratic lower bound on regret.
        oracle = minimize(lambda u: -objective(u), a, method="BFGS")
        assert -oracle.fun <= score+1.e-8
        for u in rng.normal(size=(8, count)):
            assert score-objective(u) >= np.sum((u-x)**2)-1.e-10


def test_histogram_all_supported_parents_and_plateaus():
    rng = np.random.default_rng(7)
    n, p, bins, minimum = 315, 7, 9, 3
    x = rng.integers(bins, size=(n, p))
    x[:45, 1] = 4
    x[x == 6] = 5
    gradient = rng.normal(size=n)
    weight = rng.uniform(.1, .34, n)
    sizes = np.full(p, bins-1)
    groups = np.arange(n) % 8
    trial = np.zeros((p, bins, 5))
    reg = 2.
    for i in np.unique(groups):
        here = groups == i
        hist = np.zeros((p, bins, 3))
        for j in np.flatnonzero(here):
            hist[np.arange(p), x[j]] += (1., gradient[j], weight[j])
        accumulate(hist, sizes, int(here.sum()), gradient[here].sum(), weight[here].sum(),
                   reg, minimum, trial)
    mask = np.array([1, 0, 0, 1, 1, 1, 1], dtype=bool)
    history = np.arange(1., p+1)
    best = (0.,)
    for j, t in product(range(p), range(bins-1)):
        z, v = [], []
        for i in np.unique(groups):
            sub = groups == i
            flag = (x[sub, j] > t).astype(float)
            if min(flag.sum(), len(flag)-flag.sum()) >= minimum:
                flag -= np.average(flag, weights=weight[sub])
                z.append(flag @ gradient[sub])
                v.append(flag**2 @ weight[sub])
        direct = sums(np.array(z), np.array(v), reg)
        np.testing.assert_allclose(trial[j, t], direct, atol=1.e-12)
        value = contrast(*direct, .45)[0]
        if mask[j]:
            score = profile(value, history[j], .3)[0]
            if score > best[0]:
                best = score, j, t
    j, t, _, score, _ = select(trial, sizes, np.arange(p), history, .3, mask, .45)
    assert (j, t) == best[1:]
    assert abs(score-best[0]) < 1.e-12


def run_level(x, y, masks, kappa, defer):
    n, p = x.shape
    d = len(masks)
    raw = np.zeros(n)
    rules = np.full(((1 << d)-1, 5), -1, np.int32)
    values = np.zeros((1 << (d+1))-1)
    workspace = (np.empty((p, 2, 3)), np.empty((p, 2, 5)),
                 np.empty((2, n, 4), np.int64), np.empty((n, 2)))
    trace = np.zeros((d, 14))
    grow(x, np.ones(p, np.int32), y, raw, rules, values, 1., 2, .5, 0., 0.,
         np.arange(p), np.zeros(p), 0., masks, workspace, trace, kappa, defer)
    np.testing.assert_allclose(raw, predict(x, 0., rules[None], values[None]), atol=1.e-14)
    return rules, values, trace


def test_pass_on_one_branch_and_resume_later():
    x = np.repeat(np.array([[0, 0, 0], [0, 0, 1], [1, 0, 0], [1, 1, 0]], dtype=np.uint8), 6, axis=0)
    y = np.array([0]*6+[1]*2+[0]*4+[1]*4+[0]*2+[1]*6, dtype=float)
    a, _, trace = run_level(x, y, np.eye(3, dtype=bool), .45, True)
    b, _, _ = run_level(x, y, np.eye(3, dtype=bool), .45, False)
    assert a[:3, 0].tolist() == [0, 2, 1]
    assert b[:3, 0].tolist() == [0, -1, 1]
    assert trace[1, 12] == trace[2, 13] == 1
    assert (a[3:, 0] == -1).all()


def test_zero_local_gradient_can_receive_borrowed_jump():
    x = np.repeat(np.array(list(product(range(2), repeat=2)), dtype=np.uint8), 4, axis=0)
    y = np.array([0]*8+[0]*4+[1]*4, dtype=float)
    rules, values, trace = run_level(x, y, np.eye(2, dtype=bool), 10., True)
    assert rules[:, 0].tolist() == [0, 1, 1] and trace[1, 9] == 0.
    assert values[4] > values[3]
    assert values[6]-values[5] == pytest.approx(values[4]-values[3])
    independent, _, _ = run_level(x, y, np.eye(2, dtype=bool), 0., True)
    assert independent[1, 0] == -1
