"""Exhaustive hierarchies with local prior choices and dense Gaussian integration."""
from collections import defaultdict
from itertools import combinations, product
from math import exp, log, prod, sqrt

import numpy as np
import pytest

from boostpaths.contrast_paths.integral import solve
from boostpaths.lattice_paths.integral import solve as lattice


MODES = ("pure", "bridge", "main", "full", "blend")


def _nullspace(constraints):
    a = np.atleast_2d(constraints)
    return np.linalg.svd(a, full_matrices=True)[2][len(a):].T


def _local_bases(h, mode):
    """Orthonormal bases in child coordinates with selectors expanded explicitly."""
    if len(h) == 2:
        return [_nullspace(h)]
    if mode == "bridge":
        return [np.empty((4, 0))]
    if mode == "main":
        # A row (column) direction is constant across the other bit.
        e = np.eye(4)
        return [_nullspace([h, e[0]-e[1], e[2]-e[3]]),
                _nullspace([h, e[0]-e[2], e[1]-e[3]])]
    nuisance = np.array([[1., 1., 1., 1.], [0., 0., 1., 1.], [0., 1., 0., 1.]])
    pure = _nullspace(nuisance * h)
    full = _nullspace(h)
    return {"pure": [pure], "full": [full], "blend": [pure, full]}[mode]


def _enumerate(bits, h, where, free, mode, prior):
    """Yield every whole tree. Each descendant chooses its own local model."""
    families = []
    for order in (1, 2):
        family = []
        for selected in combinations(free, order):
            labels = bits[where][:, selected]
            children = [where[(labels == pattern).all(axis=1)]
                        for pattern in product((0, 1), repeat=order)]
            counts = np.array([h[subset].sum() for subset in children])
            if np.all(counts > 0):
                family.append((selected, children, counts))
        if family:
            families.append(family)
    if not families:
        yield 1., ()
        return
    yield 1. - prior, ()
    for family in families:
        for selected, children, counts in family:
            left = tuple(j for j in free if j not in selected)
            choices = _local_bases(counts, mode)
            weight = prior / (len(families) * len(family) * len(choices))
            for basis in choices:
                # Normalize the prior trace in child coordinates before
                # extending each direction to all covered terminal addresses.
                rank = basis.shape[1]
                local = basis @ basis.T / max(rank, 1)
                np.testing.assert_allclose(local @ counts, 0., rtol=0., atol=1e-12)
                np.testing.assert_allclose(local.trace(), float(rank > 0), atol=1e-12)
                membership = np.zeros((len(bits), len(children)))
                for j, subset in enumerate(children):
                    membership[subset, j] = 1.
                node = (tuple(where), len(selected), membership @ local @ membership.T)
                descendants = [_enumerate(bits, h, c, left, mode, prior) for c in children]
                for forest in product(*descendants):
                    p = weight * prod(q for q, _ in forest)
                    yield p, (node,) + tuple(n for _, tree in forest for n in tree)


def _dense(g, h, depth, mode, *, ridge, power, prior):
    bits = np.array(list(product((0, 1), repeat=depth)))
    trees = list(_enumerate(bits, h, np.arange(len(g)), tuple(range(depth)), mode, prior))
    np.testing.assert_allclose(sum(q for q, _ in trees), 1., rtol=0., atol=1e-13)
    if depth == 3 and np.all(h > 0):
        assert len(trees) == (460 if mode in ("main", "blend") else 349)

    logits, log_weights = [], []
    for probability, tree in trees:
        # In address space the prior covariance C is generally singular.
        # Complete the square using I + power C diag(h), without inverting C
        # or factoring the marginal likelihood over nodes.
        cov = np.zeros((len(h), len(h)))
        for _, _, block in tree:
            cov += block / ridge
        system = np.eye(len(h)) + power * cov * h
        sign, logdet = np.linalg.slogdet(system)
        assert sign == 1
        mean = np.linalg.solve(system, power * (cov @ g))
        logits.append(mean)
        log_weights.append(log(probability) + .5 * (power * (g @ mean) - logdet))
    evidence = np.logaddexp.reduce(log_weights)
    posterior = np.exp(np.asarray(log_weights) - evidence)
    visits = defaultdict(float)
    pairs = root = root_pair = 0.
    for p, (_, tree) in zip(posterior, trees, strict=True):
        if tree:
            root += p
            if tree[0][1] == 2:
                root_pair += p
        for address, order, _ in tree:
            visits[address] += p
            if order == 2:
                pairs += p
    intercept = power * g.sum() / (ridge + power * h.sum())
    stats = [len(visits), sum(visits.values()), sum(v < .5 for v in visits.values()),
             evidence, pairs, root, root_pair]
    return intercept + posterior @ logits, np.array(stats)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("mass", [
    [2.],
    [1., 4.],
    [.4, .9, 3.2, 1.7],
    [1., 0., 2., 4.],
    [2., .1, 5., .3, 1.5, 6., 3., 1.],
    [1., 0., 2., 0., 0., 4., 0., 5.],
    [0., 0., 0., 0., 4.5, 1., 2., 8.],
    [0., 2., 0., 0., 0., 0., 0., 0.],
    [0.] * 8,
])
def test_exhaustive_dense_gaussian(mode, mass):
    depth = len(mass).bit_length() - 1
    h = np.array(mass)
    g = np.array([2.4, -3.2, .4, 4.1, -1.7, -2.6, 2.2, .5])[:len(h)]
    g[h == 0.] = 0.
    opts = dict(ridge=1.23, power=.76, prior=.58)
    expected, summary = _dense(g, h, depth, mode, **opts)
    step, stats = solve(g, h, depth, mode, **opts)
    np.testing.assert_allclose(step, expected, rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(stats, summary, rtol=2e-12, atol=2e-12)
    mu = opts["power"] * g.sum() / (opts["ridge"] + opts["power"] * h.sum())
    np.testing.assert_allclose(h @ (step - mu), 0., rtol=0., atol=2e-12)


@pytest.mark.parametrize("mode", MODES)
def test_pair_evidence_and_effect_isolated_by_bridge(mode):
    # At depth two only the root can have four children. Its unnormalized
    # contribution to the posterior can be isolated by subtracting bridge.
    ridge, power, prior, mass = 1.4, .8, .72, 2.1
    opts = dict(ridge=ridge, power=power, prior=prior)
    basis = .5 * np.array([[1., 1., -1., -1.], [1., -1., 1., -1.], [1., -1., -1., 1.]])
    scores = np.array([1.3, -2.5, 3.2])
    g, h = scores @ basis, np.full(4, mass)

    def normal(j, precision):
        den = precision + power * mass
        mean = power * scores[j] / den
        bf = sqrt(precision / den) * exp(.5 * power * scores[j] * mean)
        return bf, mean * basis[j]

    row, col, pure = [normal(j, ridge) for j in range(3)]
    full_axes = [normal(j, 3. * ridge) for j in range(3)]
    full = prod(b for b, _ in full_axes), sum(v for _, v in full_axes)
    choices = {"pure": [pure], "bridge": [(1., np.zeros(4))], "main": [row, col],
               "full": [full], "blend": [pure, full]}[mode]
    expected_bf = sum(b for b, _ in choices) / len(choices)
    expected_moment = sum(b * v for b, v in choices) / len(choices)
    step, stats = solve(g, h, 2, mode, **opts)
    base, control = solve(g, h, 2, "bridge", **opts)
    z, z0 = exp(stats[3]), exp(control[3])
    np.testing.assert_allclose(z * stats[6], prior * expected_bf / 2., rtol=1e-12)
    np.testing.assert_allclose(z - z0, prior * (expected_bf - 1.) / 2., atol=1e-12)
    np.testing.assert_allclose(z * step - z0 * base, prior * expected_moment / 2.,
                               atol=1e-12, rtol=1e-12)


def test_bridge_preserves_four_independent_subtrees():
    # Under a three-bit parity, any pair at the root leaves four copies
    # of the same two-cell experiment with opposite gradients.
    h, g, ridge, power, prior = 2., 2.4, 1.7, .8, .63
    sign = np.prod(list(product((-1., 1.), repeat=3)), axis=1)
    _, stats = solve(g * sign, np.full(8, h), 3, "bridge",
                     ridge=ridge, power=power, prior=prior)
    den = ridge + power * h
    binary_bf = sqrt(ridge / den) * exp((power*g)**2 / den)
    child = 1. - prior + prior * binary_bf
    assert exp(stats[3]) * stats[6] == pytest.approx(prior * child**4 / 2., rel=1e-12)


def test_blend_selects_locally_in_each_subtree():
    # The only nonlinear term in depth-three evidence at equal masses and
    # zero scores is proportional to squared depth-two evidence under a
    # binary root. Independent choices give the square of the mean there.
    h, ridge, power, prior = 4., .5, .75, .9
    def evidence(mode):
        _, stats = solve(np.zeros(8), np.full(8, h), 3, mode,
                         ridge=ridge, power=power, prior=prior)
        return exp(stats[3])

    pure_pair = (1. + power*h / ridge)**(-.5)
    full_pair = (1. + power*h / (3.*ridge))**(-1.5)
    root_single = (1. + power*4.*h / ridge)**(-.5)
    difference = prior**3 * root_single * (pure_pair - full_pair)**2 / 32.
    global_mixture = .5 * (evidence("pure") + evidence("full"))
    assert global_mixture - evidence("blend") == pytest.approx(difference, rel=1e-10)


@pytest.mark.parametrize("mode", MODES)
def test_bit_symmetries_and_free_intercept(mode):
    rng = np.random.default_rng(232023)
    h = rng.uniform(.25, 3., 64)
    h[::5] = 0.
    g = np.sqrt(h) * rng.normal(size=len(h))
    step, stats = solve(g, h, 6, mode)
    bits = np.array(list(product((0, 1), repeat=6)))
    transformed = bits[:, [3, 4, 0, 5, 1, 2]] ^ [1, 0, 1, 1, 0, 0]
    order = transformed @ (1 << np.arange(6)[::-1])
    permuted, summary = solve(g[order], h[order], 6, mode)
    np.testing.assert_allclose(permuted, step[order], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(summary, stats, rtol=1e-12, atol=1e-12)
    shifted, summary = solve(g + 1.7 * h, h, 6, mode)
    shift = 1.7 * .5 * h.sum() / (3. + .5 * h.sum())
    np.testing.assert_allclose(shifted, step + shift, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(summary, stats, rtol=1e-12, atol=1e-12)
    if mode == "pure":
        old, old_stats = lattice(g, h, 6, 2)
        np.testing.assert_allclose(step, old, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(stats, old_stats, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("kwargs", [
    {"mode": "bad"}, {"mode": 2}, {"mode": "main", "power": 0.},
    {"mode": "bridge", "ridge": -1.}, {"mode": "full", "prior": 1.},
])
def test_invalid_mode_or_parameters(kwargs):
    with pytest.raises(ValueError):
        solve(np.ones(4), np.ones(4), 2, **kwargs)
