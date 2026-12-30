"""Independent observation-space integration of the prefix and all local prunings."""
from itertools import product
from math import log, prod

import numpy as np
import pytest

from boostpaths.prefix_paths.kernel import common, estimate
from boostpaths.scale_paths.kernel import estimate as previous


RIDGE, POWER, OPEN = .63, .74, .41


def _gaussian(cov, ids, g, h):
    """Prior covariance on all addresses, including unobserved ones, with unit-noise data."""
    root = np.sqrt(POWER*h)
    y = root*(g/h)
    system = np.eye(len(y)) + root[:, None]*cov[np.ix_(ids, ids)]*root[None, :]
    sign, logdet = np.linalg.slogdet(system)
    assert sign == 1
    innovation = np.linalg.solve(system, y)
    return cov[:, ids] @ (root*innovation), .5*(y @ (y-innovation) - logdet)


def _problem(fan, used):
    rng = np.random.default_rng(214)
    ids = np.repeat(used, rng.integers(1, 4, size=len(used)))
    rng.shuffle(ids)
    g = rng.normal(.1, .52, size=len(ids))
    h = rng.uniform(.03, .33, size=len(ids))
    return ids, np.asarray(fan, dtype=np.int64), g, h


def _design(fan, ids, h):
    """Construct designs for every leaf tuple without flattening any layer offsets."""
    leaves = np.array(list(product(*(range(k) for k in fan))), dtype=int)
    nodes, local, pooled = [], {}, {}
    for j, width in enumerate(fan):
        shared = np.zeros((len(leaves), width))
        active = False
        for parent in product(*(range(k) for k in fan[:j])):
            nodes.append(parent)
            inside = np.all(leaves[:, :j] == np.asarray(parent), axis=1)
            rows = inside[ids]
            if not rows.any():
                continue
            indicators = np.eye(width)[leaves[:, j]]
            mean = np.average(indicators[ids[rows]], axis=0, weights=h[rows])
            shared[inside] = indicators[inside] - mean
            occupied = np.flatnonzero(mean)
            if len(occupied) < 2:
                continue
            active = True
            basis = np.linalg.svd(mean[None, occupied], full_matrices=True)[2][1:].T
            design = inside[:, None]*indicators[:, occupied] @ basis
            scale = POWER * np.average(np.sum(design[ids]**2 * h[:, None], axis=0))
            local[parent] = (design @ design.T, scale)
        if active:
            pooled[j] = shared @ shared.T / RIDGE
    return nodes, local, pooled


def _enumerate(args, mixed, cut):
    ids, fan, g, h = args
    depth, size = len(fan), prod(fan)
    nodes, local, pooled = _design(fan, ids, h)
    mask = np.array([p in local for p in nodes], dtype=bool)
    cuts = range(depth+1) if cut == -1 else [depth if cut == -2 else cut]
    slab = (0., .25, 2.) if mixed else (0.,)
    logs, results = [], []
    for switch in cuts:
        prefix = [j for j in pooled if j < switch]
        suffix = [p for p in local if len(p) >= switch]
        for enabled in product((False, True), repeat=len(prefix)):
            gates = dict(zip(prefix, enabled))
            prob = prod(OPEN if v else 1.-OPEN for v in enabled)
            cov = np.zeros((size, size))
            for j, on in gates.items():
                if on:
                    cov += pooled[j]
            # Latent assignments below a closed local ancestor integrate to one.
            # A skipped shared level never suppresses a deeper gate.
            for choices in product((None,) + slab, repeat=len(suffix)):
                state = dict(zip(suffix, choices))
                mass = prob * prod((1.-OPEN) if c is None else OPEN/len(slab) for c in choices)
                joint = cov.copy()
                keep = []
                for p in nodes:
                    if len(p) < switch:
                        keep.append(gates.get(len(p), False))
                        continue
                    alive = all(state.get(p[:i], 0.) is not None
                                for i in range(switch, len(p)+1))
                    keep.append(alive)
                    if alive and p in state:
                        block, scale = local[p]
                        joint += block / (RIDGE + scale*state[p])
                step, z = _gaussian(joint, ids, g, h)
                logs.append(z+log(mass/len(cuts)))
                results.append(np.r_[step, keep, np.arange(depth+1) == switch])
    weights = np.exp(np.asarray(logs)-max(logs))
    out = np.average(results, axis=0, weights=weights)
    base = POWER*g.sum()/(RIDGE+POWER*h.sum())
    return (out[:size]+base, out[size:size+len(nodes)], mask,
            max(logs)+log(weights.sum()), out[size+len(nodes):])


def _estimate(args, mixed, cut):
    return estimate(*args, RIDGE, POWER, OPEN, mixed, cut)


def _close(a, b):
    np.testing.assert_allclose(a, b, atol=3e-12, rtol=3e-12)


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("fan,used", [
    ((2, 3), [0, 1, 2, 3, 4, 5]),
    ((2, 2, 2), [0, 1, 2, 4, 5]),
    ((2, 2, 3), [0, 1, 2, 3, 4]),  # transparent root and a fully empty branch
    ((3, 2, 2), [0, 1, 4, 5, 8, 9]),  # no information at the middle level
])
def test_direct_dense_likelihood_of_every_switch(mixed, fan, used):
    args = _problem(fan, used)
    ids, _, g, h = args
    for cut in (-1, -2, *range(len(fan)+1)):
        got = _estimate(args, mixed, cut)
        expected = _enumerate(args, mixed, cut)
        for actual, target in zip(got, expected, strict=True):
            _close(actual, target)
        step, _, _, _, weights = got
        _close(weights.sum(), 1.)
        assert np.min(weights) >= 0.
        _close(h @ step[ids], h.sum()*POWER*g.sum()/(RIDGE+POWER*h.sum()))
        assert g @ step[ids] >= h @ (step[ids]**2) - 1e-12
    old = previous(*args, RIDGE, POWER, OPEN, mixed, True)
    for actual, target in zip(_estimate(args, mixed, 0)[:4], old, strict=True):
        _close(actual, target)


def test_disconnected_code_graph_and_unseen_addresses():
    # Two components with observations, one unused label, one single-child
    # parent and one empty parent. Code differences can transfer across parents.
    mass = np.array([[.2, .4, 0., 0., 0., 0.],
                     [0., .8, .9, 0., 0., 0.],
                     [0., 0., 0., .6, .3, 0.],
                     [0., 0., 0., 1., 0., 0.],
                     [0., 0., 0., 0., 0., 0.]])
    rng = np.random.default_rng(17)
    grad = rng.normal(size=mass.shape)*(mass > 0)
    width = mass.shape[1]
    ids = np.flatnonzero(mass)
    g, h = grad.ravel()[ids], mass.ravel()[ids]
    _, _, designs = _design(mass.shape, ids, h)
    assert np.linalg.matrix_rank(designs[1][np.ix_(ids, ids)]) == 3
    expected, evidence = _gaussian(designs[1], ids, g, h)
    delta, z, active = common(grad.ravel(), mass.ravel(), width, RIDGE, POWER)
    assert active
    _close(z, evidence)
    _close(delta, expected)
    v = delta.reshape(mass.shape)
    _close(np.sum(v*mass, axis=1), 0.)
    _close(v[-1], 0.)
    _close(v[3, 3], 0.)
    assert abs(v[3, 4]) > 1e-5
    _close(v[3, 4], v[2, 4]-v[2, 3])
    # Adding arbitrary parent intercept scores is invisible to the common design.
    shifted = grad + mass*rng.normal(size=(len(mass), 1))
    w, other_z, _ = common(shifted.ravel(), mass.ravel(), width, RIDGE, POWER)
    _close(w, delta)
    _close(z, other_z)


@pytest.mark.parametrize("cut", [-1, -2, 0, 1, 2])
def test_consistent_relabeling_of_every_level(cut):
    args = _problem((2, 3, 2), [0, 1, 3, 4, 6, 8, 9])
    ids, fan, g, h = args
    perms = [np.array([1, 0]), np.array([1, 2, 0]), np.array([1, 0])]

    def rename(depth):
        address = np.unravel_index(np.arange(prod(fan[:depth])), tuple(fan[:depth]))
        return np.ravel_multi_index(tuple(p[col] for p, col in zip(perms, address)),
                                    tuple(fan[:depth]))

    leaves = rename(len(fan))
    nodes = np.r_[0, 1+rename(1), 1+fan[0]+rename(2)]
    a, q, m, z, w = _estimate(args, True, cut)
    b, r, n, other, weights = _estimate((leaves[ids], fan, g, h), True, cut)
    _close(a, b[leaves])
    _close(q, r[nodes])
    np.testing.assert_array_equal(m, n[nodes])
    _close(z, other)
    _close(w, weights)


@pytest.mark.parametrize("balanced", [True, False])
def test_single_parent_difference_is_one_rank(balanced):
    h = np.ones(4) if balanced else np.array([1., 2., 7., .3])
    g = np.array([-.8, 1.1, .75, .24])
    args = np.arange(4), np.array([4]), g, h
    local, _, _, log_local, _ = _estimate(args, False, 0)
    shared, _, _, log_shared, _ = _estimate(args, False, -2)
    if balanced:
        _close(local, shared)
        _close(log_local, log_shared)
    else:
        assert np.linalg.norm(shared-local) > 1e-4
    q = np.eye(4) - np.outer(h, h)/(h@h)
    sigma = np.diag(1./(POWER*h)) + q/RIDGE
    w = np.linalg.norm(h)*q.sum(axis=1)/(h.sum()*np.sqrt(RIDGE))
    t = w @ np.linalg.solve(sigma, w)
    expected = .5*((w @ np.linalg.solve(sigma, g/h))**2/(1.+t)-np.log1p(t))
    # Remove the common spike mass before comparing the two active slab integrals.
    _close(np.log((np.exp(log_shared)-1.+OPEN)/(np.exp(log_local)-1.+OPEN)), expected)


@pytest.mark.parametrize("fan", [(), (2, 3)])
def test_flat_no_contrasts_and_invalid_cut(fan):
    args = _problem(fan, [0])
    _, _, g, h = args
    step, _, mask, evidence, weights = _estimate(args, True, -1)
    _close(step, POWER*g.sum()/(RIDGE+POWER*h.sum()))
    assert not mask.any()
    _close(evidence, 0.)
    _close(weights, np.full(len(fan)+1, 1./(len(fan)+1)))
    for cut in (-3, len(fan)+1):
        with pytest.raises(ValueError, match="prefix"):
            _estimate(args, True, cut)
