"""Independent finite mixture oracle for the unscaled raw step, before shrinkage or clipping."""
from itertools import product
from math import log, prod

import numpy as np
import pytest

from boostpaths.scale_paths.kernel import estimate, mixture


def _basis(mass):
    """Orthonormal coordinates on the occupied plane, zero elsewhere."""
    occupied = np.flatnonzero(mass > 0)
    u = np.zeros((len(mass), max(0, len(occupied) - 1)))
    if u.shape[1]:
        u[occupied] = np.linalg.svd(mass[None, occupied], full_matrices=True)[2][1:].T
    return u


def _solve(design, g, h, power, precision):
    """Complete the square in prior-whitened coordinates, no sibling factorization."""
    a = design / np.sqrt(precision)
    system = np.eye(a.shape[1]) + power * (a.T * h) @ a
    score = power * a.T @ g
    mean = np.linalg.solve(system, score)
    sign, logdet = np.linalg.slogdet(system)
    assert sign == 1
    return mean / np.sqrt(precision), .5 * (score @ mean - logdet)


def _average(logs, vectors):
    top = max(logs)
    weights = np.exp(np.asarray(logs) - top)
    return np.average(vectors, weights=weights, axis=0), top + log(weights.sum())


@pytest.mark.parametrize("hs,gs", [
    ([.2, 4.5], [.15, -1.2]),
    ([0., 1.1, 0., 3., 20., .03], [0., .2, 0., 4., -1.4, .9]),
    ([4.] * 4, [1., -2., -2., 1.]),
    ([.0001, .05, .01, 1.], [80., -40., -20., 1.]),  # exp(log evidence) would overflow
    ([1., 9., 7.], [0., 0., 0.]),
])
def test_local_three_integrals(hs, gs):
    h, g = np.array(hs), np.array(gs)
    power, ridge = .61, .4
    u = _basis(h)
    scale = np.linalg.eigvalsh(power * (u.T * h) @ u).mean()
    logs, vectors = [], []
    for multiplier in (0., .25, 2.):
        beta, z = _solve(u, g, h, power, ridge + multiplier * scale)
        vectors.append(u @ beta)
        logs.append(z - log(3.))
    expected, log_z = _average(logs, vectors)
    v, z, active = mixture(g, h, ridge, power)
    assert active
    np.testing.assert_allclose(v, expected, rtol=2e-12, atol=2e-12)
    assert z == pytest.approx(log_z, abs=2e-12, rel=2e-12)
    assert abs(h @ v) < 1e-11
    np.testing.assert_array_equal(v[h == 0], 0.)
    # Adding a common intercept score leaves all contrasts and evidence unchanged.
    w, other_z, _ = mixture(g + 3.2*h, h, ridge, power)
    np.testing.assert_allclose(w, v, rtol=2e-12, atol=2e-12)
    assert other_z == pytest.approx(z, abs=2e-12, rel=2e-12)


def _brute(ids, fan, g, h, ridge, power, prior, mixed, nested):
    """Enumerate the complete prior on gate and scale assignments, including hidden gates."""
    leaves = np.array(list(product(*(range(k) for k in fan))), dtype=int)
    nodes = [p for depth in range(len(fan))
             for p in product(*(range(k) for k in fan[:depth]))]
    blocks, scales = {}, {}
    for p in nodes:
        depth = len(p)
        through = np.all(leaves[:, :depth] == np.array(p), axis=1)
        child = leaves[:, depth, None] == np.arange(fan[depth])
        indicators = (through[:, None] & child).astype(float)
        u = _basis(h @ indicators[ids])
        if u.shape[1]:
            blocks[p] = indicators @ u
            x = blocks[p][ids]
            scales[p] = power * np.sum(h[:, None] * x**2) / u.shape[1]

    multipliers = (0., .25, 2.) if mixed else (0.,)
    logs, vectors = [], []
    for assignment in product((None,) + multipliers, repeat=len(blocks)):
        gates = dict(zip(blocks, assignment))
        mass = prod((1. - prior) if c is None else prior / len(multipliers)
                    for c in assignment)
        # A transparent address follows its ancestors. Unreachable gate choices
        # still integrate to one under the independent generative prior.
        visible = [all(gates.get(p[:i], 0.) is not None
                       for i in (range(len(p) + 1) if nested else [len(p)]))
                   for p in nodes]
        enabled = [p for p, keep in zip(nodes, visible) if keep and p in blocks]
        step = np.full(len(leaves), power*g.sum() / (ridge + power*h.sum()))
        z = 0.
        if enabled:
            x = np.column_stack([blocks[p] for p in enabled])
            precision = np.concatenate([
                np.full(blocks[p].shape[1], ridge + gates[p]*scales[p]) for p in enabled
            ])
            beta, z = _solve(x[ids], g, h, power, precision)
            step += x @ beta
        vectors.append(np.r_[step, visible])
        logs.append(log(mass) + z)
    combined, z = _average(logs, vectors)
    return (combined[:len(leaves)], combined[len(leaves):],
            np.array([p in blocks for p in nodes]), z)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("fan,used", [
    ((3, 2), [0, 1, 2, 3, 4, 5]),
    ((2, 2, 2), [0, 1, 2, 6, 7]),
    ((2, 3, 2), [6, 7, 8, 9]),
])
def test_joint_enumeration(fan, used, mixed, nested):
    rng = np.random.default_rng(211)
    ids = np.repeat(used, rng.integers(1, 7, size=len(used)))
    rng.shuffle(ids)
    g = rng.uniform(-.9, .9, size=len(ids))
    h = rng.uniform(.002, .25, size=len(ids))
    args = (g, h, .35, .63, .37, mixed, nested)
    expected, keep, mask, evidence = _brute(ids, fan, *args)
    step, retain, active, z = estimate(ids, np.array(fan), *args)
    np.testing.assert_array_equal(active, mask)
    np.testing.assert_allclose(step, expected, atol=3e-13, rtol=3e-13)
    np.testing.assert_allclose(retain, keep, atol=3e-13, rtol=3e-13)
    assert z == pytest.approx(evidence, abs=3e-13, rel=3e-13)
    assert h @ step[ids] == pytest.approx(h.sum()*.63*g.sum()/(.35+.63*h.sum()), abs=2e-13)
    assert g @ step[ids] >= h @ (step[ids]**2) - 1e-12


@pytest.mark.parametrize("fan,last", [((), 0), ((2, 3, 2), 8)])
@pytest.mark.parametrize("nested", [False, True])
def test_only_intercept(fan, last, nested):
    ids = np.full(5, last, dtype=np.int64)
    g = np.arange(5.) - 1.
    h = np.full(len(ids), .2)
    step, retain, active, z = estimate(ids, np.array(fan, dtype=np.int64), g, h,
                                       1.3, .7, .5, True, nested)
    assert z == 0.
    assert not active.any()
    np.testing.assert_array_equal(retain, np.ones_like(retain))
    np.testing.assert_allclose(step, np.full(prod(fan), .7*g.sum() / (1.3 + .7*h.sum())))


def test_flat_score_still_pays_for_dimensions():
    h = np.array([1., 3., 2., 6.])
    v, z, active = mixture(2.*h, h, 1., .5)
    assert active and z < 0.
    np.testing.assert_allclose(v, 0., atol=1e-14)
    for h in (np.zeros(4), np.array([0., .2, 0., 0.])):
        v, z, active = mixture(2.*h, h, 1., .5)
        assert not active and z == 0.
        np.testing.assert_array_equal(v, np.zeros(4))
