"""Exhaustive small-tree oracle for the lattice integral, independent of its DP."""
from collections import defaultdict
from itertools import combinations, product
from math import log, prod

import numpy as np
import pytest

from boostpaths.lattice_paths.integral import solve


def _structures(bits, mass, rows, free, mode, prior):
    """Enumerate every complete hierarchy, including its stopping decisions."""
    families = []
    for order in ((1, 2) if mode == 2 else (1,)):
        options = []
        for chosen in combinations(free, order):
            patterns = np.array(list(product((0, 1), repeat=order)))
            local = bits[rows][:, chosen]
            children = [rows[(local == pattern).all(axis=1)] for pattern in patterns]
            counts = np.array([mass[child].sum() for child in children])
            if np.all(counts > 0):
                options.append((chosen, patterns, children, counts))
                if mode == 0:
                    break
        if options:
            families.append(options)
    if not families:
        yield 1., ()
        return
    yield 1. - prior, ()
    for family in families:
        probability = prior / (len(families) * len(family))
        for chosen, patterns, children, counts in family:
            # Derive the direction from the nullspace in child coordinates.
            # Binary splits remove the intercept. Pairs also remove both
            # conditional main effects. SVD normalizes the one remaining axis.
            nuisance = np.ones((len(children), 1))
            if len(chosen) == 2:
                nuisance = np.column_stack((nuisance, patterns))
            constraints = nuisance.T * counts
            direction = np.linalg.svd(constraints, full_matrices=True)[2][-1]
            np.testing.assert_allclose(constraints @ direction, 0., rtol=0., atol=1e-12)
            vector = np.zeros(len(bits))
            for child, value in zip(children, direction, strict=True):
                vector[child] = value
            split = (tuple(rows), len(chosen), vector)
            rest = tuple(j for j in free if j not in chosen)
            descendants = [_structures(bits, mass, child, rest, mode, prior) for child in children]
            for subtrees in product(*descendants):
                weight = probability * prod(p for p, _ in subtrees)
                tree = (split,) + tuple(item for _, sub in subtrees for item in sub)
                yield weight, tree


def _dense(grad, mass, depth, mode, *, ridge, power, prior):
    # Lexicographic enumeration puts the first test at the most significant bit.
    bits = np.array(list(product((0, 1), repeat=depth)))
    rows = np.arange(len(bits))
    trees = list(_structures(bits, mass, rows, tuple(range(depth)), mode, prior))
    np.testing.assert_allclose(sum(p for p, _ in trees), 1., rtol=0., atol=1e-13)
    if depth == 3 and np.all(mass > 0):
        assert len(trees) == (26, 244, 349)[mode]

    logits, log_weights = [], []
    for p, tree in trees:
        if not tree:
            logits.append(np.zeros(len(bits)))
            log_weights.append(log(p))
            continue
        design = np.column_stack([column for _, _, column in tree])
        gram = design.T @ (mass[:, None] * design)
        np.testing.assert_allclose(mass @ design, 0., rtol=0., atol=2e-12)
        np.testing.assert_allclose(gram, np.diag(np.diag(gram)), rtol=0., atol=2e-12)
        # Integrate the entire tree jointly, without using the diagonal identity.
        precision = ridge * np.eye(len(tree)) + power * gram
        score = power * (design.T @ grad)
        mean = np.linalg.solve(precision, score)
        sign, log_ratio = np.linalg.slogdet(precision / ridge)
        assert sign == 1
        logits.append(design @ mean)
        log_weights.append(log(p) + .5 * (score @ mean - log_ratio))

    evidence = np.logaddexp.reduce(log_weights)
    posterior = np.exp(np.array(log_weights) - evidence)
    visits = defaultdict(float)
    pairs = root = root_pair = 0.
    for probability, (_, tree) in zip(posterior, trees, strict=True):
        if tree:
            root += probability
            if tree[0][1] == 2:
                root_pair += probability
        for address, order, _ in tree:
            visits[address] += probability
            if order == 2:
                pairs += probability
    # The shared scalar contributes to the prediction only.
    intercept = power * grad.sum() / (ridge + power * mass.sum())
    stats = [len(visits), sum(visits.values()), sum(v < .5 for v in visits.values()),
             evidence, pairs, root, root_pair]
    return intercept + posterior @ logits, np.array(stats)


@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("depth,masses", [
    (0, [2.7]),
    (1, [1.1, 3.4]),
    (2, [1.7, .2, 4., 7.]),
    (2, [.8, 0., 4.5, 6.]),  # Three children cannot support an interaction.
    (3, [8., 2.4, .25, 3., 1., 6., .3, 5.2]),
    (3, [0., 4., 0., 3., 6., 0., 2., 0.]),
    (3, [0., 0., 0., 0., .4, 2., 1., 5.]),  # Skip the first test in mode 0.
    (3, [1., 2., 0., 0., 1., 0., 0., 3.]),
    (3, [0., 0., 0., 0., 0., 0., 2.7, 0.]),
    (3, [0.] * 8),
])
def test_full_enumeration(depth, masses, mode):
    mass = np.array(masses)
    grad = np.array([1.2, -3.1, .6, 4., -.8, -1.7, 2.5, 1.1])[:len(mass)].copy()
    grad[mass == 0.] = 0.
    for options in (dict(ridge=3., power=.5, prior=.65),
                    dict(ridge=.73, power=1., prior=.31)):
        expected, summary = _dense(grad, mass, depth, mode, **options)
        actual, stats = solve(grad, mass, depth, mode, **options)
        np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(stats, summary, rtol=2e-12, atol=2e-12)
        mu = options["power"] * grad.sum() / (options["ridge"] + options["power"] * mass.sum())
        np.testing.assert_allclose(mass @ (actual - mu), 0., rtol=0., atol=1e-12)


def test_family_mass_is_split_equally_between_two_singles_and_one_pair():
    # Equal masses and zero score leave only the determinant factors. Each
    # binary root has two children of mass 2h, each capable of a further split.
    h, ridge, power, prior = 5., 1.7, .8, .72
    step, stats = solve(np.zeros(4), np.full(4, h), 2, 2,
                        ridge=ridge, power=power, prior=prior)
    one = (1. + power * h / ridge) ** -.5
    two = (1. + power * 2. * h / ridge) ** -.5
    child = 1. - prior + prior * one
    singles = .5 * prior * two * child**2
    pair = .5 * prior * one
    normalizer = 1. - prior + singles + pair
    np.testing.assert_array_equal(step, np.zeros(4))
    np.testing.assert_allclose(stats[[3, 4, 5, 6]],
                               [log(normalizer), pair / normalizer,
                                (singles + pair) / normalizer, pair / normalizer],
                               atol=1e-14, rtol=0.)


@pytest.mark.parametrize("mode", [1, 2])
def test_free_bit_permutations_and_intercept_shift(mode):
    # Include nonuniform zero support beyond the small exhaustive examples.
    rng = np.random.default_rng(231041)
    depth = 6
    mass = rng.uniform(.25, 3., 1 << depth)
    mass[::4] = 0.
    grad = np.sqrt(mass) * rng.normal(size=len(mass))
    step, stats = solve(grad, mass, depth, mode)
    bits = np.array(list(product((0, 1), repeat=depth)))
    order = bits[:, [4, 2, 1, 5, 3, 0]] @ (1 << np.arange(depth)[::-1])
    permuted, summary = solve(grad[order], mass[order], depth, mode)
    np.testing.assert_allclose(permuted, step[order], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(summary, stats, rtol=1e-12, atol=1e-12)

    # A shift parallel to the mass changes only the common coefficient.
    shifted, summary = solve(grad + 2.5*mass, mass, depth, mode)
    delta = 2.5 * .5 * mass.sum() / (3. + .5 * mass.sum())
    np.testing.assert_allclose(shifted, step + delta, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(summary, stats, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("grad,mass,depth,mode,kwargs", [
    ([0., 1.], [1., 0.], 1, 2, {}),
    ([0., 1.], [-1., 1.], 1, 2, {}),
    ([np.nan], [1.], 0, 0, {}),
    ([0.], [np.inf], 0, 0, {}),
    ([0.], [1.], 1, 1, {}),
    ([0.]*128, [1.]*128, 7, 1, {}),
    ([0.], [1.], 0, 3, {}),
    ([0.], [1.], 0, 2, {"ridge": 0.}),
    ([0.], [1.], 0, 2, {"prior": 1.}),
    ([0.], [1.], 0, 2, {"power": 1.1}),
])
def test_invalid_statistics_and_parameters(grad, mass, depth, mode, kwargs):
    with pytest.raises(ValueError):
        solve(grad, mass, depth, mode, **kwargs)
